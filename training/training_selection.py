"""Preserve strong seat policies through screening and independently confirm updates.

This orchestrator is frozen with new runs. Legacy runs keep their own trainer.
Finite matches provide evidence, never a guarantee of monotone true win rates.
"""

import math
import random

from .training import (SCREENING_METHOD, TRAINING_OPPONENT, TRAINING_PROTOCOL, Gene, TrainingConfig, _check_stop,
                       _requests, deal_seeds, export_model, model, mutate, summarize)
from .training_common import identity, write_json
from .training_matches import TrainingStopped


def unique_models(candidates):
    models = {}
    for candidate in candidates:
        models.setdefault(candidate["id"], candidate)
    return list(models.values())


def evaluate_pool(manifest, candidates, opponents, seeds, batch):
    requests, spans = [], []
    for candidate in unique_models(candidates):
        rows = _requests(manifest, candidate, opponents, seeds)
        for index, row in enumerate(rows):
            row["opponent_id"] = opponents[(index // 2) % len(opponents)][0]["id"]
        spans.append((candidate["id"], len(requests), len(requests) + len(rows)))
        requests.extend(rows)
    results = batch.evaluate(requests)
    if len(results) != len(requests):
        raise ValueError("Incomplete training batch")
    games = [{**game, "opponent_id": request["opponent_id"]} for game, request in zip(results, requests)]
    return {mid: {"summary": summarize(games[start:end], manifest["config"]["confidence"]),
                  "games": games[start:end]} for mid, start, end in spans}


def _seat_games(evaluation, seat):
    rows = [game for game in evaluation["games"] if game["candidate_seat"] == seat]
    if not rows or any(game["status"] != "finished" for game in rows):
        return None
    indexed = {(game["seed"], game["opponent_id"]): game for game in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate paired observations cannot count as independent games")
    return indexed


def _points(game, seat):
    return 1.0 if game["winners"] == [seat] else 0.5 if len(game["winners"]) == 2 else 0.0


def no_regression(challenger, incumbent, seat, *, per_opponent=True):
    """Protect strict wins AND match points on the identical observed deals."""
    new, old = _seat_games(challenger, seat), _seat_games(incumbent, seat)
    if new is None or old is None or new.keys() != old.keys():
        return False
    groups = {None, *(key[1] for key in new)} if per_opponent else {None}
    for opponent in groups:
        keys = [key for key in new if opponent is None or key[1] == opponent]
        if sum(new[key]["winners"] == [seat] for key in keys) < sum(old[key]["winners"] == [seat] for key in keys):
            return False
        if sum(_points(new[key], seat) for key in keys) < sum(_points(old[key], seat) for key in keys):
            return False
    return True


def paired_win_test(challenger, incumbent, seat, alpha):
    """One-sided exact paired test with strict wins as the sole endpoint.

    Draws are non-wins. Match points remain a no-regression guard rather than
    a second tested endpoint. The caller controls the seat-level alpha.
    """
    new, old = _seat_games(challenger, seat), _seat_games(incumbent, seat)
    if new is None or old is None or new.keys() != old.keys():
        return {"passed": False, "reason": "incomplete_or_unmatched_pairs", "p_value": None}
    new_wins = {key for key, game in new.items() if game["winners"] == [seat]}
    old_wins = {key for key, game in old.items() if game["winners"] == [seat]}
    better, worse = len(new_wins - old_wins), len(old_wins - new_wins)
    discordant = better + worse
    p_value = sum(math.comb(discordant, k) for k in range(better, discordant + 1)) / (2 ** discordant)
    observed_safe = no_regression(challenger, incumbent, seat)
    passed = observed_safe and better > worse and p_value <= alpha
    return {"passed": passed, "reason": "confirmed" if passed else "insufficient_evidence_or_regression",
            "pairs": len(new), "better": better, "worse": worse, "equal": len(new) - better - worse,
            "endpoint": "win", "endpoint_tests": {"win": {"better": better, "worse": worse, "p_value": p_value}},
            "endpoint_correction": "none",
            "p_value": p_value, "alpha": alpha,
            "old_win_rate": len(old_wins) / len(old),
            "new_win_rate": len(new_wins) / len(new),
            "old_score_rate": sum(_points(g, seat) for g in old.values()) / len(old),
            "new_score_rate": sum(_points(g, seat) for g in new.values()) / len(new)}


def propose_seats(incumbent, candidates, anchor):
    """Choose each seat using finalist results alone; confirm against champion later."""
    sources = [incumbent, incumbent]
    for seat in (0, 1):
        eligible = [c for c in unique_models(candidates)
                    if _seat_games(anchor[c["id"]], seat) is not None]
        def key(candidate):
            summary = anchor[candidate["id"]]["summary"]["seats"][seat]
            return (summary["win_rate"], summary["score_rate"], summary["mean_margin"], candidate["id"])
        sources[seat] = max(eligible, key=key, default=incumbent)
    return sources


def compose_seats(sources, known):
    combined = model([sources[0]["params"][0], sources[1]["params"][1]],
                     {"kind": "seat_composition", "seat_sources": [source["id"] for source in sources]})
    return next((c for c in known if c["id"] == combined["id"]), combined)


def select_screen_survivors(candidates, evaluated, count):
    """Carry each seat's best distinct policies into bounded, recombined models.

    No game results are invented for a composition. The following stage uses
    the actual policies against the generation's frozen opponent, so matching
    past games can be reused by the existing match cache.
    """
    if type(count) is not int or count < 1:
        raise ValueError("Screen survivor count must be a positive integer")
    candidates = unique_models(candidates)
    rankings = []
    for seat in (0, 1):
        eligible = [candidate for candidate in candidates
                    if _seat_games(evaluated[candidate["id"]], seat) is not None]

        def key(candidate):
            summary = evaluated[candidate["id"]]["summary"]["seats"][seat]
            return (summary["win_rate"], summary["score_rate"], summary["mean_margin"], candidate["id"])

        ordered = sorted(eligible, key=key, reverse=True)
        distinct, seen_policies = [], set()
        for candidate in ordered:
            policy_id = identity(candidate["params"][seat])
            if policy_id not in seen_policies:
                distinct.append(candidate)
                seen_policies.add(policy_id)
        rankings.append(distinct)

    selection = {"method": SCREENING_METHOD, "limit": count,
                 "seat_rankings": [[c["id"] for c in ranking] for ranking in rankings],
                 "combinations": []}
    if not all(rankings):
        return [], selection

    survivors, seen_models, seen_pairs = [], set(), set()
    known_ids = {candidate["id"] for candidate in candidates}
    top = [ranking[:count] for ranking in rankings]

    def pairs(pool, offset):
        for index in range(max(map(len, pool))):
            yield [pool[0][index % len(pool[0])], pool[1][(index + offset) % len(pool[1])]]

    # Preserve equal-rank pairs even if they reconstruct the champion. The
    # champion has no protected screening/finalist slot; parameter identity
    # must not force a weaker pairing.
    preferred = list(pairs(top, 0))
    alternatives = (sources for offset in range(len(rankings[1])) for sources in pairs(rankings, offset))
    for pool in (preferred, alternatives):
        for sources in pool:
            source_ids = tuple(source["id"] for source in sources)
            if source_ids in seen_pairs:
                continue
            seen_pairs.add(source_ids)
            child = compose_seats(sources, candidates)
            if child["id"] in seen_models:
                continue
            survivors.append(child)
            seen_models.add(child["id"])
            selection["combinations"].append({"id": child["id"], "seat_sources": list(source_ids),
                                               "new_model": child["id"] not in known_ids})
            if len(survivors) == count:
                return survivors, selection
    return survivors, selection


def train_evolution(run, manifest, state, *, generations, jobs, workers, batch_factory, notify):
    """Caller owns the run lock; each saved generation is independently resumable."""
    config = TrainingConfig.from_dict(manifest["config"])
    target = config.generations if generations is None else generations
    if type(target) is not int or target < state["generation"]:
        raise ValueError("Target generations cannot be smaller than completed generations")
    if state["test_model_id"] is not None and target > state["generation"]:
        raise ValueError("The final test has been opened; start a new run to train further")
    space = tuple(Gene(**entry) for entry in manifest["space"])
    batch = batch_factory(run, manifest["source_id"], jobs=config.jobs if jobs is None else jobs,
                          workers=config.workers if workers is None else workers)
    (run / "STOP").unlink(missing_ok=True)
    export_model(run, manifest, state)
    state.update(status="training", error=None)
    write_json(run / "checkpoint.json", state)
    try:
        for generation in range(state["generation"] + 1, target + 1):
            _check_stop(run)
            incumbent = state["champion"]
            pending = state["pending"]
            if pending is not None and pending["generation"] == generation:
                if pending.get("opponent_id") != incumbent["id"]:
                    raise ValueError("Saved generation opponent differs from its champion; restore the original checkpoint")
                population = pending["population"]
            else:
                population = []
                seen = {incumbent["id"]}
                rng = random.Random(int(identity([config.seed, "mutations", generation]), 16))
                modes = ("shared", "first", "second", "independent")
                for index in range(config.population):
                    for _ in range(64):
                        child = mutate(incumbent, space, rng, state["sigma"], config.mutations,
                                       modes[(index + generation - 1) % len(modes)])
                        if child["id"] not in seen:
                            population.append(child)
                            seen.add(child["id"])
                            break
                    else:
                        raise ValueError("Mutation space could not produce a distinct population")
                state["pending"] = {"generation": generation, "population": population, "opponent_id": incumbent["id"]}
                write_json(run / "checkpoint.json", state)
            directory = run / "generations" / f"{generation:04}"
            opponents = [(incumbent, manifest["candidate_level"])]
            write_json(directory / "population.json", {"generation": generation, "population": population,
                                                       "opponent_id": incumbent["id"]})
            notify({"event": "generation_started", "generation": generation, "sigma": state["sigma"],
                    "training_mode": "self_play", "training_protocol": TRAINING_PROTOCOL,
                    "screening_method": SCREENING_METHOD,
                    "training_opponent": TRAINING_OPPONENT, "opponent_ids": [incumbent["id"]],
                    "screen_candidates": len(population), "player_levels": [manifest["candidate_level"]] * 2})
            seeds = deal_seeds(config.seed, "screen", config.screen_pairs[-1], generation)
            survivors = population
            for stage, pairs in enumerate(config.screen_pairs):
                if not survivors:
                    break
                _check_stop(run)
                evaluated = evaluate_pool(manifest, survivors, opponents, seeds[:pairs], batch)
                keep = (config.finalists if stage == len(config.screen_pairs) - 1
                        else max(config.finalists, math.ceil(len(survivors) / 2)))
                survivors, selection = select_screen_survivors(survivors, evaluated, keep)
                write_json(directory / f"screen-{pairs}.json", {"pairs": pairs, "models": evaluated,
                                                               "selection": selection, "survivors": survivors,
                                                               "opponent_ids": [incumbent["id"]]})
                notify({"event": "screen_completed", "generation": generation, "pairs": pairs,
                        "survivors": len(survivors), "screening_method": SCREENING_METHOD,
                        "seat_candidates": [len(ranking) for ranking in selection["seat_rankings"]],
                        "new_combinations": sum(item["new_model"] for item in selection["combinations"])})
            finalists = survivors
            contestants = unique_models(finalists)
            _check_stop(run)
            anchor_pairs = config.anchor_pairs
            anchor_seeds = deal_seeds(config.seed, "anchor", anchor_pairs, generation)
            anchor = evaluate_pool(manifest, contestants, opponents, anchor_seeds, batch)
            sources = propose_seats(incumbent, contestants, anchor)
            proposal = compose_seats(sources, contestants)
            changed = [seat for seat in (0, 1) if proposal["params"][seat] != incumbent["params"][seat]]
            confirmation, decisions = {}, [{"passed": False, "reason": "unchanged"} for _ in (0, 1)]
            winner = incumbent
            accepted_sources = [incumbent, incumbent]
            if changed:
                state["pending"]["proposal"] = {"model": proposal, "seat_sources": [c["id"] for c in sources]}
                write_json(run / "checkpoint.json", state)
                _check_stop(run)
                notify({"event": "confirmation_started", "generation": generation,
                        "pairs": config.promotion_pairs, "changed_seats": changed,
                        "opponent_ids": [incumbent["id"]]})
                promotion_seeds = deal_seeds(config.seed, "promotion", config.promotion_pairs, generation)
                confirmation = evaluate_pool(manifest, [incumbent, proposal], opponents, promotion_seeds, batch)
                alpha = config.promotion_alpha
                for seat in changed:
                    decisions[seat] = paired_win_test(confirmation[proposal["id"]], confirmation[incumbent["id"]], seat, alpha)
                    if decisions[seat]["passed"]:
                        accepted_sources[seat] = sources[seat]
                winner = compose_seats(accepted_sources, [incumbent, *contestants])
                if winner["id"] not in confirmation:
                    confirmation.update(evaluate_pool(manifest, [winner], opponents, promotion_seeds, batch))
                assert all(no_regression(confirmation[winner["id"]], confirmation[incumbent["id"]], seat)
                           for seat in changed if decisions[seat]["passed"])
            promoted = winner["id"] != incumbent["id"]
            updated_seats = [seat for seat in (0, 1) if winner["params"][seat] != incumbent["params"][seat]]
            sigma_before = state["sigma"]
            sigma_after = max(config.sigma_min, min(config.sigma_max,
                              sigma_before * (1.05 if promoted else 0.9)))
            basis = "confirmed_" + ("both" if len(updated_seats) == 2 else "first" if updated_seats == [0] else "second") if promoted else None
            report = {"generation": generation, "champion_before": incumbent["id"], "champion_after": winner["id"],
                      "promoted": promoted, "promotion_basis": basis, "updated_seats": updated_seats,
                      "seat_sources": [c["id"] for c in accepted_sources],
                      "proposal_seat_sources": [c["id"] for c in sources], "seat_decisions": decisions,
                      "anchor": anchor, "confirmation": confirmation, "training_mode": "self_play",
                      "training_protocol": TRAINING_PROTOCOL, "screening_method": SCREENING_METHOD,
                      "training_opponent": TRAINING_OPPONENT, "opponent": incumbent,
                      "candidate_level": manifest["candidate_level"],
                      "anchor_pairs": anchor_pairs,
                      "promotion_alpha": config.promotion_alpha,
                      "opponent_level": manifest["candidate_level"], "opponent_ids": [c["id"] for c, _ in opponents],
                      "finalist_ids": [c["id"] for c in finalists],
                      "finalists": finalists,
                      "sigma_update_basis": "champion_promotion",
                      "sigma_before": sigma_before, "sigma_after": sigma_after}
            write_json(directory / "result.json", report)
            state.update(champion=winner, generation=generation, pending=None)
            state["sigma"] = sigma_after
            state["history"].append({key: report[key] for key in (
                "generation", "champion_after", "promoted", "promotion_basis", "updated_seats",
                "sigma_update_basis", "sigma_before", "sigma_after")})
            write_json(run / "checkpoint.json", state)
            export_model(run, manifest, state)
            notify({"event": "generation_completed", **state["history"][-1],
                    "incumbent_summary": confirmation.get(incumbent["id"], {}).get("summary"),
                    "summary": confirmation.get(winner["id"], {}).get("summary"),
                    "seat_decisions": decisions})
        state["status"] = "complete"
    except (TrainingStopped, KeyboardInterrupt):
        (run / "STOP").touch(exist_ok=True)
        state["status"] = "stopped"
    except Exception as exc:
        state.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(run / "checkpoint.json", state)
        export_model(run, manifest, state)
    return state
