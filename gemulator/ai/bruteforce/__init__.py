"""Prove immediate wins and screen first-seat moves for losing replies."""

from gemulator.catalog import CARDS, COLORS
from gemulator.engine import NOBLE_POINTS, TARGET_SCORE, _card_totals, _eligible_noble_ids, affordable, eligible_nobles, score
from gemulator.rules import advance, legal_moves, position_from_decks, public_view, reservations, unseen_cards_by_level

FORCED_LOSS = -1
POSSIBLE_LOSS = 0
SAFE = 1
_MAX_CARD_POINTS = max(card["points"] for card in CARDS.values())


def _reply_status(targets, visible, removed, hidden_slots, refill, unseen):
    if not targets:
        return SAFE
    if any(cid in visible and cid != removed for cid in targets):
        return FORCED_LOSS
    status = SAFE
    for tier, cards in unseen.items():
        slots = hidden_slots[tier] + (tier == refill)
        if slots:
            matches = sum(cid in targets for cid in cards)
            # The market refill and blind reservations must be distinct cards.
            # If too few harmless cards remain, one of these slots must win.
            if len(cards) - matches < slots:
                return FORCED_LOSS
            if matches:
                status = POSSIBLE_LOSS
    return status


def _position(view):
    visible = public_view(view, keep_actor=True)
    unseen = unseen_cards_by_level(visible)
    game = position_from_decks(visible, {tier: cards.copy() for tier, cards in unseen.items()})
    return game, unseen


class _SecondSeatReplies:
    def __init__(self, game, unseen, *, blank=False):
        opponent = game["players"][1]
        self.points = score(opponent)
        self.card_count = len(opponent["cards"])
        self.owned = _card_totals(tuple(opponent["cards"]))[0]
        market_tiers = {cid: tier for tier, row in game["market"].items() for cid in row}
        self.visible = set(market_tiers).union(opponent["public_reserved"])
        self.refills = {cid: tier for cid, tier in market_tiers.items() if game["decks"][tier]}
        self.unseen = unseen
        self.hidden = {tier: len(cards) - len(game["decks"][tier]) for tier, cards in unseen.items()}
        self.blank = blank
        candidates = self.visible.union(cid for cards in unseen.values() for cid in cards)
        self.buyable = {cid for cid in candidates if affordable(opponent, cid)}
        self.bonuses_after_buy = {
            color: tuple(count + (i == index) for i, count in enumerate(self.owned)) for index, color in enumerate(COLORS)
        }
        self.by_rank = {}

    def buys_reaching(self, required, nobles):
        key = (required, tuple(nobles))
        if key not in self.by_rank:
            noble_points = {
                color: NOBLE_POINTS if _eligible_noble_ids(owned, key[1]) else 0
                for color, owned in self.bonuses_after_buy.items()
            }
            self.by_rank[key] = {
                cid
                for cid in self.buyable
                if self.points + CARDS[cid]["points"] + noble_points[CARDS[cid]["bonus"]] >= required
            }
        return self.by_rank[key]

    def availability(self, cards, removed):
        return _reply_status(cards, self.visible, removed, self.hidden, self.refills.get(removed), self.unseen)

    def can_prevent_win(self, game, removed):
        """Test whether some hidden completion allows a draw or a second-seat win."""
        first = game["players"][0]
        first_score = score(first)
        first_cards = len(first["cards"])
        nobles = tuple(game["nobles"])
        required = first_score + (self.card_count + 1 > first_cards)
        if self.availability(self.buys_reaching(required, nobles), removed) != SAFE:
            return True
        quiet_score = self.points + NOBLE_POINTS * bool(_eligible_noble_ids(self.owned, nobles))
        if (quiet_score, -self.card_count) < (first_score, -first_cards):
            return False

        # Take and reserve can earn a noble. Pass is legal only in completions
        # that offer neither of those actions nor any affordable purchase.
        second = game["players"][1]
        can_take = any(game["bank"][color] for color in COLORS)
        can_reserve = len(second["reserved"]) < 3 and (
            self.blank or any(game["market"].values()) or any(game["decks"].values())
        )
        return can_take or can_reserve or self.availability(self.buyable, removed) != FORCED_LOSS


def winning_moves(view, *, check_cancelled=None):
    """Map legal move indices to plans that guarantee the acting seat wins.

    Uses the same order as legal_moves. A first-seat plan must end the round
    with a lead no possible second-seat reply can erase. A second-seat plan
    settles the game itself, so the new card drawn during that turn is irrelevant.
    """
    actor = view["current_player"]
    if view["viewer"] != actor or view["phase"] == "finished":
        return {}
    player, opponent = view["players"][actor], view["players"][1 - actor]
    goal = 0 if view["final_round"] else TARGET_SCORE
    minimum = max(goal, opponent["score"])
    noble_ceiling = NOBLE_POINTS if view["nobles"] else 0
    if player["score"] + _MAX_CARD_POINTS + noble_ceiling < minimum:
        return {}
    if any(cid is None for _, cid in reservations(player)):
        return {}

    game, unseen = _position(view)
    quiet_score = player["score"] + NOBLE_POINTS * bool(eligible_nobles(game))
    replies = None
    wins = {}
    deferred = {}
    for index, move in enumerate(legal_moves(game)):
        cid = move.get("card_id")
        ceiling = player["score"] + CARDS[cid]["points"] + noble_ceiling if move["action"] == "buy" else quiet_score
        if ceiling < minimum:
            continue
        if check_cancelled is not None:
            check_cancelled()
        after = advance(game, move)
        if after["phase"] == "return_tokens":
            deferred[index] = move
        elif actor == 1:
            if after["phase"] == "finished" and after["winners"] == [actor]:
                wins[index] = move
        elif after["final_round"]:
            if replies is None:
                replies = _SecondSeatReplies(game, unseen)
            if not replies.can_prevent_win(after, cid):
                wins[index] = move
    if deferred:
        from gemulator.ai.bruteforce.solver import move_key, solve_mate

        result = solve_mate(view, max_depth=1, classify=True, check_cancelled=check_cancelled)
        proven = {move_key(item["action"]) for item in result["proven_actions"]}
        wins.update((index, move) for index, move in deferred.items() if move_key(move) in proven)
    return wins


def purchase_loss_statuses(view, *, check_cancelled=None):
    """Classify each legal move, in legal_moves order, using the actor's information.

    An empty tuple means the screen can be skipped. Each other result says
    whether a sole opponent win by purchasing on the next turn is impossible,
    possible in some hidden completions, or inevitable across all completions.
    """
    if view["current_player"] != 0 or view["viewer"] != 0 or view["phase"] == "finished":
        return ()
    first, second = view["players"]
    goal = 0 if view["final_round"] else TARGET_SCORE
    minimum = max(goal, first["score"])
    noble_ceiling = NOBLE_POINTS if view["nobles"] else 0
    if second["score"] + _MAX_CARD_POINTS + noble_ceiling < minimum:
        return ()
    if any(cid is None for _, cid in reservations(first)):
        return ()

    game, unseen = _position(view)
    replies = _SecondSeatReplies(game, unseen)
    if not replies.buys_reaching(minimum, game["nobles"]):
        return ()

    by_action = {}
    statuses = []
    for move in legal_moves(game):
        kind, cid = move["action"], move.get("card_id")
        noble = move["followups"][0]["noble_id"] if move.get("followups") else move.get("noble_id")
        key = (kind, cid, noble)
        if key not in by_action:
            if check_cancelled is not None:
                check_cancelled()
            after = advance(game, move)
            player = after["players"][0]
            # Ties go to the seat with fewer cards, including the reply's purchase.
            points_needed = score(player) + (replies.card_count + 1 >= len(player["cards"]))
            eligible = eligible_nobles(after) if after["phase"] == "return_tokens" else ()
            if eligible:
                required = max(goal, points_needed + NOBLE_POINTS)
                possible = {
                    replies.availability(replies.buys_reaching(required, [n for n in after["nobles"] if n != picked]), cid)
                    for picked in eligible
                }
                by_action[key] = possible.pop() if len(possible) == 1 else POSSIBLE_LOSS
            else:
                required = max(goal, points_needed)
                by_action[key] = replies.availability(replies.buys_reaching(required, after["nobles"]), cid)
        statuses.append(by_action[key])
    return tuple(statuses)
