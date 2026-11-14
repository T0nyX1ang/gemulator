"""Fixed-position and trajectory diagnostics for seat-specific policies.

Matching a few choices is evidence of sample similarity only. It never
permits reusing another policy's search scores or treating policies as equivalent.
"""

from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path

from gemulator import ai, engine
from gemulator.ai.params import normalize_params
from gemulator.catalog import CARDS, TOKEN_COLORS
from .training_common import canonical, identity, read_json
from .training_matches import apply_turn


def public_probe(game, *, source=None):
    """Keep the actor's legal knowledge, hiding the opponent's hand and decks."""
    actor = game["current_player"]
    if game["phase"] != "action":
        return None
    view = engine.snapshot(game, actor)
    view.update(id="behavior-probe", revision=0, log=[])
    for player_view in view["players"]:
        player_view["name"] = str(player_view["id"])
    tokens = sum(view["players"][actor]["tokens"].values())
    cards = sum(player_view["card_count"] for player_view in view["players"])
    stage = "opening" if cards < 4 else "endgame" if max(p["score"] for p in view["players"]) >= 10 else "midgame"
    tags = [stage, *(["full_hand"] if tokens >= 8 else [])]
    return {"id": identity(view), "source": source, "seat": actor, "turn": game["turn"],
            "tags": tags, "view": view}


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise ai.SearchStopped()


def _replay_game(directory, match_id, cancelled=None, *, collect_probes=True):
    if not isinstance(match_id, str) or len(match_id) != 64 or any(c not in "0123456789abcdef" for c in match_id):
        raise ValueError("Invalid behavior match identity")
    result_path = directory / (match_id + ".json")
    request_path = directory / (match_id + ".request.json")
    journal_path = directory / (match_id + ".turns.jsonl")
    if not all(path.exists() for path in (result_path, request_path, journal_path)):
        return None
    result, spec = read_json(result_path), read_json(request_path)
    if result.get("status") != "finished":
        return None
    if result.get("match_id") != match_id or spec.get("id") != match_id:
        raise ValueError("Behavior journal identity mismatch")
    records = {}
    with journal_path.open(encoding="utf-8") as stream:
        for line in stream:
            _check_cancel(cancelled)
            row = json.loads(line)
            turn = row["turn"]
            if turn in records and records[turn]["action"] != row["action"]:
                raise ValueError("Conflicting behavior journal retry")
            records[turn] = row
    if set(records) != set(range(1, result["turns"] + 1)):
        raise ValueError("Incomplete behavior journal")
    game = engine.new_game(seed=spec["seed"])
    probes, trace = [], []
    for turn in sorted(records):
        _check_cancel(cancelled)
        if collect_probes:
            probe = public_probe(game, source=match_id)
            if probe is not None:
                probes.append(probe)
        actor = game["current_player"]
        if records[turn].get("actor", actor) != actor:
            raise ValueError("Behavior journal actor mismatch")
        trace.append({"actor": actor, "action": _action(records[turn]["action"], engine.snapshot(game, actor))})
        game, _ = apply_turn(game, records[turn]["action"])
    if game["phase"] != "finished" or game["winners"] != result["winners"]:
        raise ValueError("Behavior journal does not reproduce its result")
    return {"probes": probes, "trace": trace, "seed": spec["seed"]}


def probes_from_games(directory, match_ids, *, per_seat=4, max_games=4, cancelled=None):
    """Replay a bounded set of completed journals; never read hidden progress.

    Input order does not change the bank. Journals are replayed through the real
    rules, and duplicate crash/retry rows must describe the same action. Decks
    are needed only for replay: they never enter a returned actor-view probe.
    """
    if type(per_seat) is not int or per_seat < 0 or type(max_games) is not int or max_games < 1:
        raise ValueError("Invalid behavior probe counts")
    if not per_seat:
        return {0: [], 1: []}
    directory = Path(directory)
    collected = {0: [], 1: []}
    completed = 0
    for match_id in sorted(set(match_ids)):
        _check_cancel(cancelled)
        replay = _replay_game(directory, match_id, cancelled)
        if replay is None:
            continue
        for probe in replay["probes"]:
            collected[probe["seat"]].append(probe)
        completed += 1
        if completed >= max_games:
            break
    return {seat: select_probes(probes, per_seat) for seat, probes in collected.items()}


def select_probes(probes, count):
    """Cover broad phases and hand pressure, then fill deterministic gaps."""
    if type(count) is not int or count < 0:
        raise ValueError("Behavior probe count must be nonnegative")
    unique = {probe["id"]: probe for probe in probes}
    ordered = sorted(unique.values(), key=lambda p: (p["turn"], p["id"]))
    chosen = []
    for tag in ("opening", "midgame", "full_hand", "endgame"):
        options = [probe for probe in ordered if tag in probe.get("tags", []) and probe not in chosen]
        if options and len(chosen) < count:
            chosen.append(options[len(options) // 2] if tag == "midgame" else options[0])
    while len(chosen) < min(count, len(ordered)):
        options = [probe for probe in ordered if probe not in chosen]
        probe = max(options, key=lambda p: (min(abs(p["turn"] - old["turn"]) for old in chosen) if chosen else 0,
                                            p["id"]))
        chosen.append(probe)
    return sorted(chosen, key=lambda p: (p["turn"], p["id"]))


def _public_view(probe, seat):
    view = deepcopy(probe["view"])
    if view["current_player"] != seat or view["viewer"] != seat or view["phase"] != "action":
        raise ValueError("Behavior probe must belong to the requested acting seat")
    for player in view["players"]:
        if player["id"] == seat and any(card.get("hidden") for card in player["reserved"]):
            raise ValueError("An actor-view probe must identify their own reservations")
        if player["id"] != seat:
            player["reserved"] = [{"hidden": True, "level": card["level"]} for card in player["reserved"]]
    view.update(id="behavior-probe", revision=0, log=[])
    return view


def _action(move, view):
    """Canonicalize actual payment and merged returns without losing choices."""
    action = deepcopy(move)
    followups = action.pop("followups", [])
    if action["action"] in ("take", "reserve") and followups and followups[0]["action"] == "return_tokens":
        action["return_tokens"] = followups.pop(0)["tokens"]
    action.pop("player_id", None)
    if action["action"] == "buy" and "payment" not in action:
        player = view["players"][view["current_player"]]
        action["payment"] = engine.default_payment({"tokens": player["tokens"], "cards": [card["id"] for card in player["cards"]]}, action["card_id"])
    for key in ("tokens", "payment", "return_tokens"):
        if key in action:
            action[key] = {color: amount for color, amount in action[key].items() if amount}
            if not action[key] and key == "return_tokens":
                del action[key]
    if followups:
        action["followups"] = [{key: value for key, value in command.items() if key != "player_id"} for command in followups]
    return action


def _intent(action):
    return {key: value for key, value in action.items() if key not in ("payment", "return_tokens", "followups")}


def _features(action, view):
    """Readable target and resource effects, independent of policy weights."""
    features = {"kind": action["action"]}
    delta = dict.fromkeys(TOKEN_COLORS, 0)
    if action["action"] == "take":
        delta.update(action["tokens"])
    elif action["action"] == "buy":
        delta.update({color: -amount for color, amount in action["payment"].items()})
    elif action["action"] == "reserve":
        delta["gold"] = int(view["bank"]["gold"] > 0)
    for color, amount in action.get("return_tokens", {}).items():
        delta[color] -= amount
    features["net_tokens"] = {color: amount for color, amount in delta.items() if amount}
    if "card_id" in action:
        card = CARDS[action["card_id"]]
        features["target"] = {key: deepcopy(card[key]) for key in ("id", "level", "bonus", "points", "cost")}
    elif action["action"] == "reserve":
        features["target"] = {"blind": True, "level": action["level"]}
    return features


def analyze_behavior(candidates, probes, *, seat, seed=0, level="standard", chooser=None, cancelled=None):
    """Analyze each policy independently on identical fixed actor-view probes.

    All policies see the same public view and sampling seed per probe. Reports
    compare exact actions, intent (ignoring payment/returns/nobles), and action
    kind. Numerical scores are policy-specific and must not be ranked together.
    This diagnostic does not assign fitness or discard matching candidates.
    """
    if type(seat) is not int or seat not in (0, 1) or type(seed) is not int:
        raise ValueError("Invalid behavior seat or seed")
    chooser = ai.choose_action if chooser is None else chooser
    if len({candidate["id"] for candidate in candidates}) != len(candidates):
        raise ValueError("Duplicate behavior candidates")
    if len({probe["id"] for probe in probes}) != len(probes):
        raise ValueError("Duplicate behavior probes")
    views = [_public_view(probe, seat) for probe in probes]
    sampling_seeds = [int(identity(["behavior", seed, probe["id"]])[:16], 16) for probe in probes]
    rows = []
    for candidate in candidates:
        params = normalize_params(candidate["params"][seat])
        settings = ai.level_settings(level, params)
        if (settings["seconds"] is not None or settings["beam"] is not None or settings["roots"] is not None
                or params.max_nodes is not None):
            raise ValueError("Behavior diagnostics require full-width search without budgets")
        actions = []
        for probe, view, sampling_seed in zip(probes, views, sampling_seeds):
            _check_cancel(cancelled)
            decision = chooser(deepcopy(view), level, params=params, seed=sampling_seed, cancelled=cancelled)
            action = _action(decision.action, view)
            actions.append({"probe_id": probe["id"], "action": action, "intent": _intent(action),
                            "kind": action["action"], "features": _features(action, view),
                            "depth": decision.stats.get("depth", settings["depth"]),
                            "worlds": decision.stats.get("samples", settings["worlds"])})
        rows.append({"id": candidate["id"], "policy_id": params.fingerprint, "depth": settings["depth"], "worlds": settings["worlds"],
                     "signature": identity([row["action"] for row in actions]), "actions": actions})
    groups = {}
    for row in rows:
        groups.setdefault(row["signature"], []).append(row["id"])
    for row in rows:
        row["novelty"] = (sum(sum(a["action"] != b["action"] for a, b in zip(row["actions"], other["actions"]))
                              for other in rows if other is not row) / ((len(rows) - 1) * len(probes))
                          if len(rows) > 1 and probes else 0.0)
    comparisons = []
    for first, second in combinations(rows, 2):
        shared = [a["probe_id"] for a, b in zip(first["actions"], second["actions"]) if a["action"] == b["action"]]
        comparisons.append({"candidates": [first["id"], second["id"]], "same_action": len(shared),
                            "same_intent": sum(a["intent"] == b["intent"] for a, b in zip(first["actions"], second["actions"])),
                            "same_kind": sum(a["kind"] == b["kind"] for a, b in zip(first["actions"], second["actions"])),
                            "same_net_tokens": sum(a["features"]["net_tokens"] == b["features"]["net_tokens"] for a, b in zip(first["actions"], second["actions"])),
                            "same_target_color": sum(a["features"].get("target", {}).get("bonus") is not None
                                                     and a["features"]["target"]["bonus"] == b["features"].get("target", {}).get("bonus")
                                                     for a, b in zip(first["actions"], second["actions"])),
                            "shared_probes": shared, "different_probes": [probe["id"] for probe in probes if probe["id"] not in shared],
                            "same_action_rate": len(shared) / len(probes) if probes else None})
    situations = []
    for index, probe in enumerate(probes):
        actions = {}
        for row in rows:
            action = row["actions"][index]["action"]
            actions.setdefault(canonical(action), {"action": action, "features": row["actions"][index]["features"], "candidates": []})["candidates"].append(row["id"])
        situations.append({key: deepcopy(probe[key]) for key in ("id", "source", "turn", "tags") if key in probe} | {
            "action_groups": list(actions.values()), "distinct_actions": len(actions)})
    return {"version": 1, "seat": seat, "level": level, "probe_count": len(probes),
            "information_scope": "actor_legal_knowledge_without_opponent_private_hand_or_deck_order",
            "usage": "diagnostic_only_not_global_equivalence_no_search_score_reuse",
            "candidate_count": len(rows), "distinct_policies": len({row["policy_id"] for row in rows}),
            "distinct_signatures": len(groups), "candidates": rows,
            "signature_groups": [{"signature": signature, "candidates": ids} for signature, ids in groups.items()],
            "probes": situations, "comparisons": comparisons}


def trajectories_report(directory, evaluations, *, cancelled=None):
    """Compare complete compound-action histories on paired initial deals.

    ``evaluations`` is the evaluate_pool result keyed by candidate model id.
    Comparisons use only rows with identical seed, opponent id and candidate
    seat. After the first different action, later turn numbers no longer imply
    equal positions, so no later action disagreement is called a policy error.
    Missing journals (including synthetic test arenas) are reported explicitly.
    """
    directory = Path(directory)
    cache, contexts = {}, {}
    for candidate_id, evaluation in evaluations.items():
        for game in evaluation["games"]:
            _check_cancel(cancelled)
            if game.get("status") != "finished":
                continue
            mid = game["match_id"]
            if mid not in cache:
                cache[mid] = _replay_game(directory, mid, cancelled, collect_probes=False)
            context_key = (game["seed"], game["opponent_id"], game["candidate_seat"])
            entries = contexts.setdefault(context_key, {})
            if candidate_id in entries:
                raise ValueError("Duplicate candidate observations in a behavior context")
            replay = cache[mid]
            if replay is not None and replay["seed"] != game["seed"]:
                raise ValueError("Behavior trajectory seed mismatch")
            entries[candidate_id] = {"candidate_id": candidate_id, "match_id": mid, "replay": replay}
    result, compared_pairs, same_pairs = [], 0, 0
    for (seed, opponent, seat), entries in sorted(contexts.items()):
        _check_cancel(cancelled)
        available = [entry for entry in entries.values() if entry["replay"] is not None]
        groups, candidates = {}, []
        for entry in available:
            trace = entry["replay"]["trace"]
            signature = identity(trace)
            groups.setdefault(signature, []).append(entry["candidate_id"])
            counts = {}
            for row in trace:
                if row["actor"] == seat:
                    kind = row["action"]["action"]
                    counts[kind] = counts.get(kind, 0) + 1
            candidates.append({"candidate_id": entry["candidate_id"], "match_id": entry["match_id"],
                               "turns": len(trace), "signature": signature, "action_counts": counts})
        comparisons = []
        for first, second in combinations(available, 2):
            _check_cancel(cancelled)
            a, b = first["replay"]["trace"], second["replay"]["trace"]
            prefix = 0
            while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
                prefix += 1
            same = prefix == len(a) == len(b)
            first_difference = None if same else {"turn": prefix + 1,
                                                  "first": a[prefix] if prefix < len(a) else None,
                                                  "second": b[prefix] if prefix < len(b) else None}
            comparisons.append({"candidates": [first["candidate_id"], second["candidate_id"]],
                                "same_trajectory": same, "shared_prefix_turns": prefix,
                                "first_difference": first_difference})
            compared_pairs += 1
            same_pairs += int(same)
        result.append({"seed": seed, "opponent_id": opponent, "seat": seat,
                       "candidate_count": len(entries), "available_candidates": candidates,
                       "unavailable_candidates": [entry["candidate_id"] for entry in entries.values() if entry["replay"] is None],
                       "trajectory_groups": [{"signature": signature, "candidates": ids} for signature, ids in groups.items()],
                       "comparisons": comparisons})
    return {"version": 1, "usage": "diagnostic_only_shared_history_until_first_difference",
            "unique_actual_matches": len(cache), "available_matches": sum(value is not None for value in cache.values()),
            "compared_pairs": compared_pairs, "same_trajectory_pairs": same_pairs,
            "same_trajectory_rate": same_pairs / compared_pairs if compared_pairs else None, "contexts": result}
