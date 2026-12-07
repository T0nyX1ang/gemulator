"""Tactical analysis used by both live play and replay."""

from gemulator.ai.bruteforce import FORCED_LOSS, SAFE, _position, purchase_loss_statuses, winning_moves
from gemulator.ai.bruteforce.solver import MATE, SKIPPED, mate_steps, move_key, run_search, search_jobs
from gemulator.rules import describe, legal_moves, reservations

# Limits are (complete turns of the proving seat, seconds). Zero disables the timer.
LIMITS = {"standard": (3, 10), "strong": (3, 10), "extreme": (3, 10)}
_ENDGAME_SCORE = 7


def _immediate(seat, move=None):
    line = [] if move is None else [{"action": move, "explanation": describe(move)}]
    return {
        "status": MATE,
        "attacker": seat,
        "depth": 1,
        "max_depth": 1,
        "checked_depth": 0,
        "complete": True,
        "nodes": 0,
        "elapsed_ms": 0,
        "jobs": 1,
        "line": line,
        "refutation": None,
    }


def _probe(view, seat, limits, check_cancelled, jobs, min_depth=1):
    depth, seconds = limits
    if view["players"][seat]["score"] < _ENDGAME_SCORE and not view["final_round"]:
        return {"status": SKIPPED, "attacker": seat, "max_depth": depth, "reason": "score_threshold"}
    return (
        yield from mate_steps(
            view,
            seat,
            max_depth=depth,
            min_depth=min_depth,
            time_limit=seconds,
            classify=True,
            check_cancelled=check_cancelled,
            jobs=jobs,
        )
    )


def tactics_steps(view, level, *, check_cancelled=None, jobs=1, include_openings=False):
    """Match tactical proofs to action indices in live play and replay."""
    actor = view["current_player"]
    wins = {} if include_openings else winning_moves(view, check_cancelled=check_cancelled)
    if wins:
        attack = _immediate(actor, wins[min(wins)])
    else:
        attack = yield from _probe(view, actor, LIMITS[level], check_cancelled, jobs, min_depth=1 if include_openings else 2)
    wins_found = attack.get("proven_actions", ()) if include_openings else attack.pop("proven_actions", ())
    if include_openings and wins_found:
        attack["proven_actions"] = [dict(item, explanation=describe(item["action"])) for item in wins_found]
    opponent, choices, defense, losses = None, None, None, {}
    plans = None
    if wins_found:
        plans = legal_moves(_position(view)[0])
        keys = {move_key(item["action"]) for item in wins_found}
        wins = {i: move for i, move in enumerate(plans) if move_key(move) in keys}
    if not wins:
        statuses = purchase_loss_statuses(view, check_cancelled=check_cancelled)
        losses = {i: 1 for i, status in enumerate(statuses) if status == FORCED_LOSS}
        if statuses and len(losses) == len(statuses):
            opponent = _immediate(1 - actor)
        else:
            opponent = yield from _probe(view, 1 - actor, LIMITS[level], check_cancelled, jobs)
        proofs = opponent.pop("proven_actions", [])
        refutation = opponent.get("refutation")
        if refutation is not None:
            cid = refutation["action"].get("card_id")
            if (
                cid is not None
                and not any(card["id"] == cid for row in view["market"].values() for card in row)
                and all(known != cid for _, known in reservations(view["players"][actor]))
            ):
                opponent["refutation"] = None
        # A replay must not match its moves to the action indices of a
        # hypothesized hand if the acting seat's own cards are unavailable.
        known_actor = all(cid is not None for _, cid in reservations(view["players"][actor]))
        proved_losses = False
        if proofs and known_actor:
            depths = {move_key(item["action"]): item["depth"] for item in proofs}
            plans = legal_moves(_position(view)[0])
            for i, move in enumerate(plans):
                depth = depths.get(move_key(move))
                if depth is not None and i not in losses:
                    losses[i] = depth
                    proved_losses = True
        if losses:
            count = len(plans) if plans is not None else len(statuses)
            alternatives = tuple(i for i in range(count) if i not in losses)
            safe = tuple(i for i in alternatives if statuses and statuses[i] == SAFE)
            choices = safe or alternatives or None
            if not alternatives:
                defense = "mate_unavoidable" if proved_losses else "unavoidable"
            elif proved_losses:
                defense = "mate_blocked"
            else:
                defense = "blocked" if safe else "uncertain"
    else:
        choices = tuple(wins)
    return wins, losses, choices, defense, {"attack": attack, "opponent": opponent}


def analyze_tactics(view, level, *, check_cancelled=None):
    steps = tactics_steps(view, level, check_cancelled=check_cancelled, jobs=search_jobs())
    return run_search(steps, check_cancelled)
