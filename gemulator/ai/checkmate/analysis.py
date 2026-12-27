"""Tactical analysis used by both live play and replay."""

from gemulator.ai.checkmate import _position, _winning_moves
from gemulator.ai.checkmate.solver import CHECKMATE, SKIPPED, checkmate_steps, move_key, run_search, search_jobs
from gemulator.rules import describe, legal_moves, reservation_parts

# Limits are (complete turns of the proving seat, seconds). Zero disables the timer.
LIMITS = {"fast": (3, 10), "standard": (3, 10), "strong": (3, 10), "extreme": (3, 10)}
ENDGAME_SCORE = 7


def _immediate(seat, move, view, nodes):
    line = [{"action": move, "explanation": describe(move, view)}]
    return {
        "status": CHECKMATE,
        "attacker": seat,
        "depth": 1,
        "max_depth": 1,
        "checked_depth": 0,
        "complete": True,
        "nodes": nodes,
        "elapsed_ms": 0,
        "jobs": 1,
        "line": line,
        "refutation": None,
    }


def _probe(view, limits, check_cancelled, jobs, include_openings, preferred_action, ignore_defender_blind):
    depth, seconds = limits
    seat = view["current_player"]
    if view["viewer"] != seat:
        return {"status": SKIPPED, "attacker": seat, "max_depth": depth, "reason": "actor_view_required"}
    if view["players"][seat]["score"] < ENDGAME_SCORE and not view["final_round"]:
        return {"status": SKIPPED, "attacker": seat, "max_depth": depth, "reason": "score_threshold"}
    return (
        yield from checkmate_steps(
            view,
            max_depth=depth,
            min_depth=1 if include_openings or depth == 1 else 2,
            combine_reservations=include_openings,
            time_limit=seconds,
            classify=True,
            check_cancelled=check_cancelled,
            jobs=jobs,
            preferred_action=preferred_action,
            ignore_defender_blind=ignore_defender_blind,
        )
    )


def _winning_choices(view, proofs):
    """Map shortest proofs back to live actions, before any observed return."""
    shortest = min(proof["depth"] for proof in proofs)
    keys = set()
    for proof in proofs:
        if proof["depth"] != shortest:
            continue
        move = proof["action"]
        if move["action"] == "reserve" and move.get("return_tokens"):
            move, _ = reservation_parts(move)
        keys.add(move_key(move))
    plans = legal_moves(_position(view)[0])
    return {i: move for i, move in enumerate(plans) if move_key(move) in keys}


def tactics_steps(
    view,
    level,
    *,
    check_cancelled=None,
    jobs=1,
    include_openings=False,
    preferred_action=None,
    ignore_defender_blind=False,
    time_limit=None,
):
    """Find proven openings for the acting seat from its own view."""
    actor = view["current_player"]
    wins, nodes = (
        ({}, 0)
        if include_openings
        else _winning_moves(
            view,
            check_cancelled=check_cancelled,
            ignore_defender_blind=ignore_defender_blind,
        )
    )
    if wins:
        attack = _immediate(actor, wins[min(wins)], view, nodes)
    else:
        attack = yield from _probe(
            view,
            LIMITS[level] if time_limit is None else (LIMITS[level][0], time_limit),
            check_cancelled,
            jobs,
            include_openings,
            preferred_action,
            ignore_defender_blind,
        )
        attack["nodes"] = attack.get("nodes", 0) + nodes
    proofs = attack.get("proven_actions", ())
    if proofs:
        wins = _winning_choices(view, proofs)
    if include_openings:
        for item in proofs:
            move = item["action"]
            item["explanation"] = describe(move, view)
            if move["action"] == "reserve" and move.get("return_tokens"):
                item["parts"] = [describe(part, view) for part in reservation_parts(move)]
    else:
        attack.pop("proven_actions", None)
    return wins, attack


def analyze_tactics(view, level, *, check_cancelled=None):
    steps = tactics_steps(view, level, check_cancelled=check_cancelled, jobs=search_jobs())
    return run_search(steps, check_cancelled)
