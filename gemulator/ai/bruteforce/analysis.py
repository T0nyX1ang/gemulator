"""Tactical analysis used by both live play and replay."""

from gemulator.ai.bruteforce import FORCED_LOSS, SAFE, _position, purchase_loss_statuses, winning_moves
from gemulator.ai.bruteforce.solver import MATE, SKIPPED, move_key, solve_mate
from gemulator.rules import describe, legal_moves, reservations

# Depth counts the proving seat's turns. The two seats have separate budgets.
LIMITS = {"standard": (2, 3000, 0.12), "strong": (3, 7000, 0.22), "extreme": (4, 13000, 0.35)}
_ENDGAME_SCORE = 7


def _immediate(seat, move=None):
    line = [] if move is None else [{"action": move, "explanation": describe(move)}]
    return {"status": MATE, "attacker": seat, "depth": 1, "max_depth": 1, "checked_depth": 0,
            "complete": True, "nodes": 0, "elapsed_ms": 0, "line": line, "refutation": None}


def _probe(view, seat, limits, check_cancelled, min_depth=1):
    depth, nodes, seconds = limits
    if view["players"][seat]["score"] < _ENDGAME_SCORE and not view["final_round"]:
        return {"status": SKIPPED, "attacker": seat, "max_depth": depth, "reason": "score_threshold"}
    return solve_mate(view, seat, max_depth=depth, min_depth=min_depth, max_nodes=nodes,
                      time_limit=seconds, classify=True, check_cancelled=check_cancelled)


def analyze_tactics(view, level, *, check_cancelled=None):
    """Match the proofs to the complete turns used as MCTS root actions."""
    actor = view["current_player"]
    wins = winning_moves(view, check_cancelled=check_cancelled)
    if wins:
        attack = _immediate(actor, next(iter(wins.values())))
    else:
        attack = _probe(view, actor, LIMITS[level], check_cancelled, min_depth=2)
    wins_found = attack.pop("proven_actions", [])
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
            opponent = _probe(view, 1 - actor, LIMITS[level], check_cancelled)
        proofs = opponent.pop("proven_actions", [])
        refutation = opponent.get("refutation")
        if refutation is not None:
            cid = refutation["action"].get("card_id")
            if (cid is not None and not any(card["id"] == cid for row in view["market"].values() for card in row)
                    and all(known != cid for _, known in reservations(view["players"][actor]))):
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
