"""Independent seat populations with paired SPSA proposals and real-game tests.

Optimizer centers are proposals only. The existing independent, fresh-seed win
tests are the only path to a new champion. A generation's opponent stays fixed.
"""

from copy import deepcopy
import math
import random

from gemulator.ai import SearchStopped
from .training import (HYBRID_SCREENING_METHOD, TRAINING_HYBRID_PROTOCOL, TRAINING_OPPONENT,
                       Gene, TrainingConfig, _check_stop, _requests, deal_seeds, export_model,
                       get_gene, model, mutate, summarize)
from .training_behavior import analyze_behavior, probes_from_games, trajectories_report
from .training_common import identity, read_json, write_json
from .training_hybrid_report import write_behavior_markdown
from .training_matches import TrainingStopped
from .training_selection import (compose_seats, evaluate_pool, no_regression, paired_win_test,
                                 propose_seats, unique_models)
from .training_spsa import advance_state, pair_result, propose_pair, update_candidate


def _rng(config, generation, purpose, seat):
    return random.Random(int(identity([config.seed, "hybrid", generation, purpose, seat]), 16))


def _seat_model(parent, policy, seat, origin):
    policies = deepcopy(parent["params"])
    policies[seat] = policy
    return model(policies, origin)


def _append_random(pool, parent, seat, count, space, rng, sigma, mutations):
    seen = {parent["id"], *(candidate["id"] for candidate in pool)}
    while len(pool) < count:
        for _ in range(128):
            candidate = mutate(parent, space, rng, sigma, mutations, "first" if seat == 0 else "second")
            if candidate["id"] not in seen:
                pool.append(candidate)
                seen.add(candidate["id"])
                break
        else:
            raise ValueError(f"Seat {seat} search space cannot produce the requested distinct population")


def prepare_population(config, incumbent, space, sigma, optimizer_state, generation):
    """Store all perturbations and random candidates before any probe is played."""
    count = config.population // 2
    continuous = any(type(get_gene(incumbent["params"][0], gene.path)) is float for gene in space)
    slots = min(count - 1, int(count * config.spsa_fraction)) if continuous else 0
    if slots < 3:
        slots = 0
    pools, pairs, guided_slots = [[], []], [[], []], [0, 0]
    for seat in (0, 1):
        rng = _rng(config, generation, "population", seat)
        if slots:
            pair = propose_pair(incumbent["params"][seat], space, rng, seat=seat,
                                step=optimizer_state["seats"][seat]["step"], perturbation=config.spsa_perturbation)
            arms = [_seat_model(incumbent, pair[name], seat,
                                {"kind": "spsa_probe", "seat": seat, "pair_id": pair["id"], "arm": name})
                    for name in ("plus", "minus")]
            if len({incumbent["id"], *(arm["id"] for arm in arms)}) == 3:
                pools[seat].extend(arms)
                pairs[seat].append({"pair": pair, "plus": arms[0], "minus": arms[1]})
                guided_slots[seat] = slots - 2
        _append_random(pools[seat], incumbent, seat, count - guided_slots[seat], space, rng, sigma, config.mutations)
    return {"generation": generation, "opponent_id": incumbent["id"], "seat_population": pools,
            "spsa_pairs": pairs, "guided_slots": guided_slots}


def evaluate_seats(manifest, pools, opponents, seeds, batch):
    """Evaluate only the seat being optimized, retaining the actual-match cache."""
    requests, spans = [], []
    for seat, candidates in enumerate(pools):
        for candidate in unique_models(candidates):
            rows = [row for row in _requests(manifest, candidate, opponents, seeds) if row["candidate_seat"] == seat]
            for index, row in enumerate(rows):
                row["opponent_id"] = opponents[index % len(opponents)][0]["id"]
            spans.append((candidate["id"], len(requests), len(requests) + len(rows)))
            requests.extend(rows)
    results = batch.evaluate(requests) if requests else []
    if len(results) != len(requests):
        raise ValueError("Incomplete seat-specific training batch")
    games = [{**row, "opponent_id": request["opponent_id"]} for row, request in zip(results, requests)]
    return {mid: {"summary": summarize(games[start:end], manifest["config"]["confidence"]),
                  "games": games[start:end]} for mid, start, end in spans}


def finish_population(manifest, state, config, space, opponents, batch, notify):
    pending, incumbent = state["pending"], state["champion"]
    if "spsa_results" in pending:
        return
    generation = pending["generation"]
    probe_pools = [[arm for entry in entries for arm in (entry["plus"], entry["minus"])]
                   for entries in pending["spsa_pairs"]]
    seeds = deal_seeds(config.seed, "spsa", config.spsa_probe_pairs, generation)
    if any(probe_pools):
        notify({"event": "spsa_started", "generation": generation, "seed_pairs": len(seeds),
                "candidates_per_seat": list(map(len, probe_pools))})
    evaluated = evaluate_seats(manifest, probe_pools, opponents, seeds, batch)
    optimizer_after, results = deepcopy(state["spsa"]), [[], []]
    pools = deepcopy(pending["seat_population"])
    for seat in (0, 1):
        seen = {incumbent["id"], *(candidate["id"] for candidate in pools[seat])}
        for entry in pending["spsa_pairs"][seat]:
            pair = entry["pair"]
            result = pair_result(pair, evaluated[entry["plus"]["id"]]["games"], evaluated[entry["minus"]["id"]]["games"])
            optimizer_after = advance_state(optimizer_after, pair, result)
            proposals = []
            slots = pending["guided_slots"][seat]
            for index in range(slots):
                # Probe work is reused for a bounded line search when more
                # than one SPSA-guided slot is requested. No extra probe games.
                multiplier = 1.0 if slots == 1 else 2 ** (index - (slots - 1) / 2)
                update = update_candidate(pair, result, learning_rate=config.spsa_learning_rate * multiplier)
                candidate = _seat_model(incumbent, update["policy"], seat,
                                        {"kind": "spsa_guided", "seat": seat, "pair_id": pair["id"],
                                         "learning_rate": update["learning_rate"]})
                admitted = update["updated"] and candidate["id"] not in seen
                if admitted:
                    pools[seat].append(candidate)
                    seen.add(candidate["id"])
                proposals.append({"id": candidate["id"], "admitted": admitted,
                                  "learning_rate": update["learning_rate"], "gradient": update["gradient"]})
            results[seat].append({"pair_id": pair["id"], "result": result, "proposals": proposals})
        _append_random(pools[seat], incumbent, seat, config.population // 2, space,
                       _rng(config, generation, "guided-fallback", seat), state["sigma"], config.mutations)
    # The optimizer advances only when this generation is committed. Pending
    # stores the complete next state so interrupted screening cannot apply it twice.
    pending.update(seat_population=pools, spsa_results=results, optimizer_after=optimizer_after)


def rank_seat(candidates, evaluations, seat, novelty=None):
    novelty = novelty or {}
    valid = []
    for candidate in unique_models(candidates):
        summary = evaluations[candidate["id"]]["summary"]["seats"][seat]
        if summary["finished"] and not summary["unfinished"]:
            valid.append(candidate)

    def key(candidate):
        summary = evaluations[candidate["id"]]["summary"]["seats"][seat]
        return (summary["win_rate"], summary["score_rate"], summary["mean_margin"],
                novelty.get(candidate["id"], 0.0), candidate["id"])

    return sorted(valid, key=key, reverse=True)


def behavior_report(run, manifest, pools, evaluated, config, generation):
    cancelled = (run / "STOP").exists
    mids = [game["match_id"] for result in evaluated.values() for game in result["games"]]
    probes = probes_from_games(run / "games", mids, per_seat=config.behavior_samples, cancelled=cancelled)
    reports = [analyze_behavior(pool, probes[seat], seat=seat, seed=int(identity([config.seed, "behavior", generation]), 16),
                                level=manifest["candidate_level"], cancelled=cancelled)
               for seat, pool in enumerate(pools)]
    return {"generation": generation, "input_id": behavior_input_id(manifest, pools, evaluated, config, generation),
            "fixed_positions": reports,
            "trajectories": trajectories_report(run / "games", evaluated, cancelled=cancelled)}


def behavior_input_id(manifest, pools, evaluated, config, generation):
    return identity({"source_id": manifest["source_id"], "generation": generation, "seed": config.seed,
                     "level": manifest["candidate_level"], "samples": config.behavior_samples,
                     "seat_policies": [[{"id": candidate["id"], "policy": candidate["params"][seat]}
                                        for candidate in pool] for seat, pool in enumerate(pools)],
                     "matches": sorted((row["match_id"], row["seed"], row["opponent_id"], row["candidate_seat"])
                                       for result in evaluated.values() for row in result["games"])})


def validate_behavior(report, manifest, pools, evaluated, config, generation):
    expected = behavior_input_id(manifest, pools, evaluated, config, generation)
    if report.get("generation") != generation or report.get("input_id") != expected:
        raise ValueError("Saved behavior report does not match this generation's candidate policies and games")
    seats = report.get("fixed_positions", [])
    if len(seats) != 2:
        raise ValueError("Saved behavior report must contain both seats")
    for seat, (entry, pool) in enumerate(zip(seats, pools)):
        expected_policies = [(candidate["id"], identity(candidate["params"][seat])) for candidate in pool]
        actual = [(candidate["id"], candidate["policy_id"]) for candidate in entry.get("candidates", [])]
        if entry.get("seat") != seat or entry.get("level") != manifest["candidate_level"] or actual != expected_policies:
            raise ValueError("Saved behavior report contains mismatched seat policies")


def train_hybrid(run, manifest, state, *, generations, jobs, workers, batch_factory, notify):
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
            if state["pending"] is None:
                state["pending"] = prepare_population(config, incumbent, space, state["sigma"], state["spsa"], generation)
                write_json(run / "checkpoint.json", state)
            pending = state["pending"]
            if pending["generation"] != generation or pending.get("opponent_id") != incumbent["id"]:
                raise ValueError("Saved hybrid generation differs from its champion or generation")
            opponents = [(incumbent, manifest["candidate_level"])]
            directory = run / "generations" / f"{generation:04}"
            notify({"event": "generation_started", "generation": generation, "sigma": state["sigma"],
                    "optimizer": config.optimizer, "training_protocol": TRAINING_HYBRID_PROTOCOL,
                    "opponent_ids": [incumbent["id"]], "population": config.population,
                    "candidates_per_seat": config.population // 2})
            finish_population(manifest, state, config, space, opponents, batch, notify)
            write_json(run / "checkpoint.json", state)
            write_json(directory / "population.json", {"generation": generation, "opponent_id": incumbent["id"],
                       "seat_population": pending["seat_population"], "spsa_pairs": pending["spsa_pairs"]})
            write_json(directory / "spsa.json", {"generation": generation, "seats": pending["spsa_results"],
                       "optimizer_before": state["spsa"], "optimizer_after": pending["optimizer_after"],
                       "seed_pairs": config.spsa_probe_pairs})
            seeds = deal_seeds(config.seed, "screen", config.screen_pairs[-1], generation)
            survivors = pending["seat_population"]
            behavior, novelty = None, [{}, {}]
            for stage, pairs in enumerate(config.screen_pairs):
                if not all(survivors):
                    break
                _check_stop(run)
                evaluated = evaluate_seats(manifest, survivors, opponents, seeds[:pairs], batch)
                if stage == 0 and config.behavior_samples:
                    behavior_path = directory / "behavior.json"
                    if behavior_path.exists():
                        behavior = read_json(behavior_path)
                    else:
                        notify({"event": "behavior_started", "generation": generation,
                                "samples_per_seat": config.behavior_samples})
                        behavior = behavior_report(run, manifest, survivors, evaluated, config, generation)
                        write_json(behavior_path, behavior)
                    validate_behavior(behavior, manifest, survivors, evaluated, config, generation)
                    write_behavior_markdown(directory / "behavior.md", behavior, pending["spsa_results"])
                    novelty = [{candidate["id"]: candidate["novelty"] for candidate in report["candidates"]}
                               for report in behavior["fixed_positions"]]
                rankings = [rank_seat(pool, evaluated, seat, novelty[seat]) for seat, pool in enumerate(survivors)]
                next_pools = []
                for ranking, pool in zip(rankings, survivors):
                    keep = config.finalists if stage == len(config.screen_pairs) - 1 else max(config.finalists, math.ceil(len(pool) / 2))
                    next_pools.append(ranking[:keep])
                write_json(directory / f"screen-{pairs}.json", {"pairs": pairs, "models": evaluated,
                           "selection": {"method": HYBRID_SCREENING_METHOD,
                                         "seat_rankings": [[candidate["id"] for candidate in ranking] for ranking in rankings],
                                         "seat_survivors": [[candidate["id"] for candidate in pool] for pool in next_pools]},
                           "opponent_ids": [incumbent["id"]]})
                survivors = next_pools
                notify({"event": "screen_completed", "generation": generation, "pairs": pairs,
                        "survivors_per_seat": list(map(len, survivors)), "screening_method": HYBRID_SCREENING_METHOD})
            finalists = []
            if all(survivors):
                for index in range(max(map(len, survivors))):
                    finalists.append(compose_seats([pool[index % len(pool)] for pool in survivors],
                                                  [candidate for pool in survivors for candidate in pool]))
            finalists = unique_models(finalists)
            _check_stop(run)
            anchor = evaluate_pool(manifest, finalists, opponents, deal_seeds(config.seed, "anchor", config.anchor_pairs, generation), batch)
            sources = propose_seats(incumbent, finalists, anchor)
            proposal = compose_seats(sources, finalists)
            changed = [seat for seat in (0, 1) if proposal["params"][seat] != incumbent["params"][seat]]
            confirmation, decisions = {}, [{"passed": False, "reason": "unchanged"} for _ in (0, 1)]
            winner, accepted_sources = incumbent, [incumbent, incumbent]
            if changed:
                pending["proposal"] = {"model": proposal, "seat_sources": [source["id"] for source in sources]}
                write_json(run / "checkpoint.json", state)
                _check_stop(run)
                notify({"event": "confirmation_started", "generation": generation, "pairs": config.promotion_pairs,
                        "changed_seats": changed, "opponent_ids": [incumbent["id"]]})
                promotion_seeds = deal_seeds(config.seed, "promotion", config.promotion_pairs, generation)
                confirmation = evaluate_pool(manifest, [incumbent, proposal], opponents, promotion_seeds, batch)
                for seat in changed:
                    decisions[seat] = paired_win_test(confirmation[proposal["id"]], confirmation[incumbent["id"]], seat, config.promotion_alpha)
                    if decisions[seat]["passed"]:
                        accepted_sources[seat] = sources[seat]
                winner = compose_seats(accepted_sources, [incumbent, *finalists])
                if winner["id"] not in confirmation:
                    confirmation.update(evaluate_pool(manifest, [winner], opponents, promotion_seeds, batch))
                assert all(no_regression(confirmation[winner["id"]], confirmation[incumbent["id"]], seat)
                           for seat in changed if decisions[seat]["passed"])
            promoted = winner["id"] != incumbent["id"]
            updated_seats = [seat for seat in (0, 1) if winner["params"][seat] != incumbent["params"][seat]]
            sigma_before = state["sigma"]
            sigma_after = max(config.sigma_min, min(config.sigma_max, sigma_before * (1.05 if promoted else .9)))
            report = {"generation": generation, "champion_before": incumbent["id"], "champion_after": winner["id"],
                      "promoted": promoted, "updated_seats": updated_seats,
                      "promotion_basis": "confirmed_" + ("both" if len(updated_seats) == 2 else "first" if updated_seats == [0] else "second") if promoted else None,
                      "seat_sources": [source["id"] for source in accepted_sources],
                      "proposal_seat_sources": [source["id"] for source in sources], "seat_decisions": decisions,
                      "anchor": anchor, "confirmation": confirmation, "training_mode": "self_play",
                      "training_protocol": TRAINING_HYBRID_PROTOCOL, "screening_method": HYBRID_SCREENING_METHOD,
                      "training_opponent": TRAINING_OPPONENT, "opponent": incumbent,
                      "candidate_level": manifest["candidate_level"], "opponent_level": manifest["candidate_level"],
                      "opponent_ids": [incumbent["id"]], "finalist_ids": [candidate["id"] for candidate in finalists],
                      "finalists": finalists, "anchor_pairs": config.anchor_pairs, "promotion_alpha": config.promotion_alpha,
                      "optimizer": config.optimizer, "spsa": pending["spsa_results"],
                      "optimizer_after": pending["optimizer_after"],
                      "behavior_summary": None if behavior is None else [{"seat": report["seat"], "probe_count": report["probe_count"],
                                           "distinct_policies": report["distinct_policies"],
                                           "distinct_signatures": report["distinct_signatures"]} for report in behavior["fixed_positions"]],
                      "sigma_update_basis": "champion_promotion", "sigma_before": sigma_before, "sigma_after": sigma_after}
            write_json(directory / "result.json", report)
            state.update(champion=winner, generation=generation, spsa=pending["optimizer_after"],
                         sigma=sigma_after, pending=None)
            state["history"].append({key: report[key] for key in (
                "generation", "champion_after", "promoted", "promotion_basis", "updated_seats",
                "sigma_update_basis", "sigma_before", "sigma_after")})
            write_json(run / "checkpoint.json", state)
            export_model(run, manifest, state)
            notify({"event": "generation_completed", "generation": generation, "promoted": promoted,
                    "updated_seats": updated_seats, "sigma_before": sigma_before, "sigma_after": sigma_after,
                    "sigma_update_basis": "champion_promotion", "spsa": state["spsa"],
                    "summary": confirmation.get(winner["id"], {}).get("summary")})
        state["status"] = "complete"
    except (TrainingStopped, KeyboardInterrupt):
        (run / "STOP").touch(exist_ok=True)
        state["status"] = "stopped"
    except SearchStopped:
        if not (run / "STOP").exists():
            state.update(status="error", error="Behavior analysis stopped unexpectedly")
            raise
        state["status"] = "stopped"
    except Exception as exc:
        state.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(run / "checkpoint.json", state)
    return state
