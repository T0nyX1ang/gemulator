"""Dependency-free SPSA proposals; only final training tests may crown a policy.

The caller evaluates both perturbations on exactly the same deals and opponent
policies. Each seat has an independent, JSON-serializable iteration counter.
Integer coefficients stay fixed here and are explored by discrete mutations.
"""

from collections.abc import Mapping
from copy import deepcopy
import math

from gemulator.ai.params import DEFAULT_AI_PARAMS, normalize_params
from .training_common import identity


_FIXED = {"levels", "sampling_seed", "max_nodes", "terminal_value", "terminal_threshold",
          "terminal_point_value", "tactical_min_points"}
_POSITIVE_INTEGERS = {"discount_count_cap", "color_redundancy_start", "demand_cost_cap", "token_soft_cap"}


def _number(value, name, *, positive=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and (not positive or value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number")
    return value


def _seat(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("SPSA seat must be 0 or 1")
    return value


def _get(policy, path):
    parts = path.split(".")
    if len(parts) == 1:
        return policy[parts[0]]
    if len(parts) == 2 and parts[1].isdigit() and str(int(parts[1])) == parts[1]:
        return policy[parts[0]][int(parts[1])]
    raise ValueError("Invalid SPSA coefficient path")


def _set(policy, path, value):
    parts = path.split(".")
    if len(parts) == 1:
        policy[parts[0]] = value
    else:
        policy[parts[0]][int(parts[1])] = value


def _space_rows(space):
    defaults, rows, seen = DEFAULT_AI_PARAMS.to_dict(), [], set()
    for gene in space:
        try:
            path, low, high = ((gene["path"], gene["minimum"], gene["maximum"])
                               if isinstance(gene, Mapping)
                               else (gene.path, gene.minimum, gene.maximum))
            if not isinstance(path, str) or path in seen or path.split(".")[0] in _FIXED or path.startswith("_"):
                raise ValueError("Duplicate, protected, or invalid SPSA coefficient")
            default = _get(defaults, path)
            if type(default) not in (int, float):
                raise ValueError("SPSA coefficients must be numeric")
            _number(low, "minimum")
            _number(high, "maximum")
            if not 0 <= low < high:
                raise ValueError("SPSA bounds must be nonnegative and increasing")
            if type(default) is int:
                if int(low) != low or int(high) != high or (path in _POSITIVE_INTEGERS and low < 1):
                    raise ValueError("Integer coefficients need integer bounds, positive where required")
            rows.append({"path": path, "minimum": low, "maximum": high, "integer": type(default) is int})
            seen.add(path)
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("Invalid SPSA search space") from exc
    if not rows:
        raise ValueError("SPSA search space cannot be empty")
    return rows


def initial_state():
    """Return counters to store directly in a normal training checkpoint."""
    return {"version": 1, "seats": [
        {"step": 0, "updates": 0, "last_pair_id": None},
        {"step": 0, "updates": 0, "last_pair_id": None},
    ]}


def propose_pair(parent_policy, space, rng, *, seat, step=0, perturbation=0.08):
    """Create bounded simultaneous +/- probes, changing only float genes.

    ``perturbation`` is a fraction of each coefficient's configured range.
    Store the returned pair before starting games; restoring its JSON does not
    require replaying RNG calls, even after an interrupted generation.
    """
    _seat(seat)
    if type(step) is not int or step < 0:
        raise ValueError("SPSA step must be a nonnegative integer")
    _number(perturbation, "perturbation", positive=True)
    if perturbation > 1:
        raise ValueError("SPSA perturbation cannot exceed the full parameter range")
    center = normalize_params(parent_policy).to_dict()
    rows = _space_rows(space)
    plus, minus = deepcopy(center), deepcopy(center)
    scales, integer_paths = [], []
    radius = perturbation / (step + 1) ** 0.101
    for row in rows:
        path, low, high = row["path"], row["minimum"], row["maximum"]
        value = _get(center, path)
        if not low <= value <= high:
            raise ValueError(f"SPSA parent is outside search bounds: {path}")
        if row["integer"]:
            integer_paths.append(path)
            continue
        direction = rng.choice((-1, 1))
        p = max(low, min(high, value + direction * radius * (high - low)))
        m = max(low, min(high, value - direction * radius * (high - low)))
        _set(plus, path, p)
        _set(minus, path, m)
        scales.append({**row, "direction": direction, "span": (p - m) / (high - low)})
    pair = {"seat": seat, "step": step, "perturbation": perturbation, "radius": radius,
            "center": center, "plus": normalize_params(plus).to_dict(),
            "minus": normalize_params(minus).to_dict(), "scales": scales, "integer_paths": integer_paths}
    return {"id": identity(pair), **pair}


def _records(games, seat):
    indexed = {}
    for game in games:
        if game.get("candidate_seat") != seat or type(game.get("candidate_seat")) is not int:
            raise ValueError("SPSA outcomes must all belong to the requested seat")
        seed, opponent = game.get("seed"), game.get("opponent_id")
        if opponent is None:
            policies = game.get("policy_ids")
            if isinstance(policies, (list, tuple)) and len(policies) == 2:
                opponent = policies[1 - seat]
        if type(seed) is not int or not isinstance(opponent, str) or not opponent:
            raise ValueError("SPSA outcomes need an explicit deal seed and opponent policy identity")
        # Source IDs and optional opponent levels keep differently budgeted or
        # differently implemented arenas from becoming a spurious paired test.
        key = (seed, opponent, game.get("source_id"), game.get("opponent_level"))
        if key in indexed:
            raise ValueError("Duplicate SPSA outcome for one seed and opponent")
        status = game.get("status")
        if status not in ("finished", "unfinished"):
            raise ValueError("SPSA outcomes need a finished or unfinished status")
        winners = game.get("winners")
        if status == "finished" and (winners not in ([0], [1], [0, 1])
                                     or any(type(winner) is not int for winner in winners)):
            raise ValueError("Finished SPSA outcomes need legal winner indices")
        indexed[key] = {"finished": status == "finished", "won": winners == [seat]}
    return indexed


def pair_result(pair, plus_records, minus_records):
    """Compare strict wins; draws and losses both contribute zero.

    Records must include candidate_seat, seed, status, winners and opponent_id
    (or real-game policy_ids). Scores are deliberately ignored. Unfinished
    games make the whole comparison ineligible rather than biasing its sample.
    """
    seat = _seat(pair["seat"])
    plus, minus = _records(plus_records, seat), _records(minus_records, seat)
    if plus.keys() != minus.keys():
        raise ValueError("SPSA arms must use identical seeds, opponents, sources and search levels")
    complete = bool(plus) and all(p["finished"] and minus[key]["finished"] for key, p in plus.items())
    finished = sum(p["finished"] and minus[key]["finished"] for key, p in plus.items())
    result = {"pair_id": pair["id"], "seat": seat, "eligible": complete,
              "pairs": len(plus), "finished_pairs": finished,
              "plus_win_rate": None, "minus_win_rate": None, "difference": None,
              "better": 0, "worse": 0}
    if complete:
        result.update(plus_win_rate=sum(p["won"] for p in plus.values()) / len(plus),
                      minus_win_rate=sum(p["won"] for p in minus.values()) / len(minus),
                      better=sum(p["won"] and not minus[key]["won"] for key, p in plus.items()),
                      worse=sum(not p["won"] and minus[key]["won"] for key, p in plus.items()))
        result["difference"] = result["plus_win_rate"] - result["minus_win_rate"]
    return result


def update_candidate(pair, result, *, learning_rate=0.03, max_step=0.10):
    """Return a gradient-guided proposal, never a replacement champion.

    Finite differences use the actual clipped distance in normalized space;
    the trust bound limits any single coefficient's step to ``max_step`` of
    its configured range. The caller must screen and confirm this proposal.
    """
    _number(learning_rate, "learning_rate", positive=True)
    _number(max_step, "max_step", positive=True)
    if max_step > 1:
        raise ValueError("SPSA maximum step cannot exceed the parameter range")
    if result.get("pair_id") != pair["id"] or result.get("seat") != pair["seat"]:
        raise ValueError("SPSA result belongs to another perturbation pair")
    policy, gradients = deepcopy(pair["center"]), {}
    rate = learning_rate / (pair["step"] + 1) ** 0.602
    if result["eligible"]:
        difference = _number(result["difference"], "strict-win difference")
        if not -1 <= difference <= 1:
            raise ValueError("SPSA win-rate difference is out of range")
        for row in pair["scales"]:
            span = row["span"]
            if not span:
                continue
            gradient = difference / span
            gradients[row["path"]] = gradient
            displacement = max(-max_step, min(max_step, rate * gradient))
            low, high, path = row["minimum"], row["maximum"], row["path"]
            value = _get(policy, path) + displacement * (high - low)
            _set(policy, path, max(low, min(high, value)))
    policy = normalize_params(policy).to_dict()
    return {"policy": policy, "updated": policy != pair["center"], "gradient": gradients,
            "learning_rate": rate, "max_step": max_step, "pair_id": pair["id"]}


def advance_state(state, pair, result):
    """Advance one completed seat iteration; replay of its last pair is safe."""
    if (not isinstance(state, dict) or state.get("version") != 1
            or not isinstance(state.get("seats"), list) or len(state["seats"]) != 2):
        raise ValueError("Invalid SPSA checkpoint state")
    if result.get("pair_id") != pair["id"] or result.get("seat") != pair["seat"]:
        raise ValueError("SPSA state update belongs to another pair")
    updated = deepcopy(state)
    entry = updated["seats"][_seat(pair["seat"])]
    if entry["last_pair_id"] == pair["id"]:
        return updated
    if entry["step"] != pair["step"]:
        raise ValueError("SPSA checkpoint does not match the pending iteration")
    if result["eligible"]:
        entry["step"] += 1
        entry["updates"] += int(update_candidate(pair, result)["updated"])
        entry["last_pair_id"] = pair["id"]
    return updated
