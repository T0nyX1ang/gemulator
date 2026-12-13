"""Prove immediate wins using only information available to the acting seat."""

from gemulator.ai.checkmate.solver import _SecondSeatReplies, move_key, solve_checkmate
from gemulator.catalog import CARDS
from gemulator.engine import NOBLE_POINTS, TARGET_SCORE, eligible_nobles
from gemulator.rules import advance, legal_moves, position_from_decks, public_view, reservations, unseen_cards_by_level

_MAX_CARD_POINTS = max(card["points"] for card in CARDS.values())


def _position(view):
    visible = public_view(view, keep_actor=True)
    unseen = unseen_cards_by_level(visible)
    game = position_from_decks(visible, {tier: cards.copy() for tier, cards in unseen.items()})
    return game, unseen


def winning_moves(view, *, check_cancelled=None, ignore_defender_blind=False):
    """Return the legal move indices that guarantee an immediate win."""
    return _winning_moves(view, check_cancelled=check_cancelled, ignore_defender_blind=ignore_defender_blind)[0]


def _winning_moves(view, *, check_cancelled=None, ignore_defender_blind=False):
    """Map legal move indices to plans that guarantee the acting seat wins.

    Uses the same order as legal_moves. A first-seat plan must end the round
    with a lead no possible second-seat reply can erase. A second-seat plan
    settles the game itself, so the new card drawn during that turn is irrelevant.
    """
    actor = view["current_player"]
    if view["viewer"] != actor or view["phase"] == "finished":
        return {}, 0
    player, opponent = view["players"][actor], view["players"][1 - actor]
    goal = 0 if view["final_round"] else TARGET_SCORE
    minimum = max(goal, opponent["score"])
    noble_ceiling = NOBLE_POINTS if view["nobles"] else 0
    if player["score"] + _MAX_CARD_POINTS + noble_ceiling < minimum:
        return {}, 0
    if any(cid is None for _, cid in reservations(player)):
        return {}, 0

    game, unseen = _position(view)
    quiet_score = player["score"] + NOBLE_POINTS * bool(eligible_nobles(game))
    replies = None
    wins = {}
    deferred = {}
    nodes = 0
    for index, move in enumerate(legal_moves(game)):
        cid = move.get("card_id")
        ceiling = (
            player["score"] + CARDS[cid]["points"] + noble_ceiling
            if move["action"] == "buy" and isinstance(cid, str)
            else quiet_score
        )
        if ceiling < minimum:
            continue
        if check_cancelled is not None:
            check_cancelled()
        after = advance(game, move)
        nodes += 1
        if after["phase"] == "return_tokens":
            deferred[index] = move
        elif actor == 1:
            if after["phase"] == "finished" and after["winners"] == [actor]:
                wins[index] = move
        elif after["final_round"]:
            if replies is None:
                replies = _SecondSeatReplies(game, unseen, ignore_defender_blind=ignore_defender_blind)
            if not replies.can_prevent_win(after, cid):
                wins[index] = move
    if deferred:
        result = solve_checkmate(
            view,
            max_depth=1,
            classify=True,
            check_cancelled=check_cancelled,
            ignore_defender_blind=ignore_defender_blind,
        )
        nodes += result["nodes"]
        proven = {move_key(item["action"]) for item in result["proven_actions"]}
        wins.update((index, move) for index, move in deferred.items() if move_key(move) in proven)
    return wins, nodes
