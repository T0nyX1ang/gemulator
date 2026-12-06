"""Full-width AND/OR proofs using only the proving player's information."""

from gemulator.ai.bruteforce import _SecondSeatReplies
from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS
from gemulator.compat import IS_MICROPYTHON, lru_cache, perf_counter
from gemulator.engine import (
    _CARD_BONUSES,
    _CARD_COSTS,
    NOBLE_POINTS,
    TARGET_SCORE,
    _card_totals,
    _eligible_noble_ids,
    affordable,
    legal_actions,
    score,
)
from gemulator.rules import (
    advance,
    describe,
    iter_legal_moves,
    position_from_decks,
    public_view,
    reservations,
    reserve_needs_return,
    unseen_cards_by_level,
)

MATE, NO_MATE, UNKNOWN, SKIPPED = "mate", "no_mate", "unknown", "skipped"
TIERS = ("1", "2", "3")
_PHASES = ("action", "return_tokens", "choose_noble")
_ORDER = ("buy", "reserve", "take", "reserve_deck", "pass")
_ATTACK_ORDER = ("buy", "take", "reserve", "reserve_deck", "pass")
_CARD_ID = {cid: int(cid[1:]) for cid in CARDS}
_CARD_BIT = {cid: 1 << number for cid, number in _CARD_ID.items()}
_POOL_BYTES = (max(_CARD_ID.values()) + 8) // 8
_CARD_POINTS = {cid: card["points"] for cid, card in CARDS.items()}
_CARD_TIER = {cid: str(card["level"]) for cid, card in CARDS.items()}
_NOBLE_ID = {nid: int(nid[1:]) for nid in NOBLES}
_MAX_CARD_POINTS = max(_CARD_POINTS.values())
_CARDS_AT_LEAST = tuple(tuple(cid for cid, points in _CARD_POINTS.items() if points >= needed)
                        for needed in range(_MAX_CARD_POINTS + 1))
_POINT_MASKS = tuple(sum(_CARD_BIT[cid] for cid in cards) for cards in _CARDS_AT_LEAST)
_TIER_MASKS = {tier: sum(_CARD_BIT[cid] for cid, level in _CARD_TIER.items() if level == tier) for tier in TIERS}
_MAX_MEMO_STATES = 32768 if IS_MICROPYTHON else 65536
_MAX_MOVE_HINTS = 1024
_BROWSER_SLICE_NODES = 4096 if IS_MICROPYTHON else 0


def move_key(move):
    """An identity for a complete turn independent of dictionary key order."""
    noble = next((step["noble_id"] for step in move.get("followups", ())), move.get("noble_id"))
    resources = tuple(tuple(move[field].get(color, 0) for color in TOKEN_COLORS) if field in move else ()
                      for field in ("tokens", "payment", "return_tokens"))
    return (move["action"], move.get("card_id"), move.get("level"), noble) + resources


class _Limit(Exception):
    pass


def _finish_search(steps):
    try:
        next(steps)
    except StopIteration as done:
        return done.args[0]
    raise AssertionError("A synchronous search paused")


class _Position:
    """One engine board plus each tier's pool of indistinguishable unknown cards.

    ``hidden`` records which concrete reservations merely stand for the
    defender's unknown slots. Their assigned identities have no strategic
    meaning and may be swapped with a card in the corresponding deck.
    """

    def __init__(self, board, pools, hidden, pool_mask=None):
        self.board = board
        self.pools = pools
        self.hidden = hidden
        self.pool_mask = pool_mask if pool_mask is not None else sum(_CARD_BIT[cid] for cards in pools.values() for cid in cards)
        self.final_replies = None

    def swapped(self, defender, slot, deck_card):
        board = self.board
        tier = _CARD_TIER[slot]
        deck = board["decks"][tier].copy()
        deck[deck.index(deck_card)] = slot
        decks = board["decks"].copy()
        decks[tier] = deck
        players = board["players"].copy()
        held = players[defender]["reserved"].copy()
        held[held.index(slot)] = deck_card
        players[defender] = dict(players[defender], reserved=held)
        return _Position(dict(board, players=players, decks=decks),
                         self.pools, tuple(deck_card if cid == slot else cid for cid in self.hidden), self.pool_mask)

    def key(self, remaining):
        board = self.board
        data = bytearray((remaining, board["current_player"], _PHASES.index(board["phase"]), board["final_round"]))
        data.extend(bytes(board["bank"][c] for c in TOKEN_COLORS))
        data.extend(bytes(sorted(_NOBLE_ID[nid] for nid in board["nobles"])))
        data.append(255)
        for tier in TIERS:
            data.append(len(board["decks"][tier]))
            data.extend(bytes(sorted(_CARD_ID[cid] for cid in board["market"][tier])))
            data.append(255)
        for player in board["players"]:
            owned, points = _card_totals(tuple(player["cards"]))
            data.extend(bytes(player["tokens"][c] for c in TOKEN_COLORS))
            data.extend(bytes(owned + (points + NOBLE_POINTS * len(player["nobles"]), len(player["cards"]))))
            data.extend(bytes(sorted(_CARD_ID[cid] for cid in player["reserved"] if cid not in self.hidden)))
            data.append(255)
        data.extend(self.pool_mask.to_bytes(_POOL_BYTES, "little"))
        return bytes(data)


def _position(view, attacker):
    public = public_view(view)
    if view["viewer"] == attacker:
        public["players"][attacker] = view["players"][attacker]
    if any(cid is None for _, cid in reservations(public["players"][attacker])):
        return None, "attacker_private_cards"
    pools = {tier: tuple(cards) for tier, cards in unseen_cards_by_level(public).items()}
    defender = 1 - attacker
    unknown = reservations(public["players"][defender])
    for tier in TIERS:
        slots = sum(str(level) == tier and cid is None for level, cid in unknown)
        if len(pools[tier]) != view["deck_counts"][tier] + slots:
            return None, "incomplete_inventory"
    board = position_from_decks(public, {tier: list(cards) for tier, cards in pools.items()})
    reserved = board["players"][defender]["reserved"]
    hidden = tuple(reserved[i] for i, (_, cid) in enumerate(unknown) if cid is None)
    return _Position(board, pools, hidden), None


def _visible(board):
    return [cid for tier in TIERS for cid in board["market"][tier]]


def _potential_score(position, seat, turns):
    """Optimistic reach bound with free bank access and no spending or discards."""
    if turns == 1:
        return _one_turn_ceiling(position, seat)
    board = position.board
    player = board["players"][seat]
    owned, _ = _card_totals(tuple(player["cards"]))
    known = _visible(board) + player["reserved"]
    hidden_tiers = {_CARD_TIER[cid] for cid in player["reserved"] if cid in position.hidden}
    for tier in hidden_tiers:
        known.extend(position.pools[tier])
    resources = tuple(owned[i] + player["tokens"][color] for i, color in enumerate(COLORS))
    gold = player["tokens"]["gold"]

    def best(cards, extra):
        points = 0
        for cid in cards:
            value = _CARD_POINTS[cid]
            if value <= points:
                continue
            costs = _CARD_COSTS[cid]
            if sum(max(0, costs[i] - have) for i, have in enumerate(resources)) <= gold + extra:
                points = value
        return points

    available_later = known + [cid for tier in TIERS for cid in position.pools[tier]]
    first = known if board["current_player"] == seat else available_later
    gain = 0 if board["current_player"] == seat and board["phase"] != "action" else best(first, 0)
    for turn in range(1, turns):
        # Each earlier complete move adds at most three usable resources.
        gain += best(available_later, 3 * turn)
    nobles = sum(sum(max(0, NOBLES[nid]["requirements"][color] - owned[i]) for i, color in enumerate(COLORS)) <= turns
                 for nid in board["nobles"])
    return score(player) + gain + min(turns, nobles) * NOBLE_POINTS


def _required(board, attacker):
    return max(0 if board["final_round"] else TARGET_SCORE, score(board["players"][1 - attacker]))


@lru_cache(maxsize=128)
def _discounted_prices(owned):
    return {cid: tuple(max(0, cost - owned[i]) for i, cost in enumerate(costs))
            for cid, costs in _CARD_COSTS.items()}


@lru_cache(maxsize=4096)
def _affordable_scoring_cards(owned, held):
    prices = _discounted_prices(owned)
    return sum(_CARD_BIT[cid] for cid in _CARDS_AT_LEAST[1]
               if sum(max(0, cost - held[i]) for i, cost in enumerate(prices[cid])) <= held[-1])


def _one_turn_ceiling(position, seat):
    board = position.board
    player = board["players"][seat]
    owned, points = _card_totals(tuple(player["cards"]))
    points += NOBLE_POINTS * (len(player["nobles"]) + bool(max(_noble_counts_after_buy(owned, tuple(board["nobles"])))))
    current = board["current_player"] == seat
    if current and board["phase"] != "action":
        return points

    stock = sum(_CARD_BIT[cid] for cid in _visible(board) + player["reserved"])
    if not current:
        stock |= position.pool_mask
    else:
        for cid in position.hidden:
            if cid in player["reserved"]:
                stock |= position.pool_mask & _TIER_MASKS[_CARD_TIER[cid]]
    held = tuple(player["tokens"][color] for color in TOKEN_COLORS)
    buys = stock & _affordable_scoring_cards(owned, held)
    return points + next((gain for gain in range(_MAX_CARD_POINTS, 0, -1) if buys & _POINT_MASKS[gain]), 0)


def _with_bonus(owned, bonus):
    return tuple(count + (i == bonus) for i, count in enumerate(owned))


@lru_cache(maxsize=2048)
def _noble_counts_after_buy(owned, nobles):
    return tuple(len(_eligible_noble_ids(_with_bonus(owned, i), nobles)) for i in range(len(COLORS)))


@lru_cache(maxsize=4096)
def _final_purchase_mask(owned, held, needed, nobles):
    possible = 0
    prices = _discounted_prices(owned)
    bonuses = _noble_counts_after_buy(owned, nobles)
    minimum = max(0, needed - NOBLE_POINTS * bool(max(bonuses)))
    if minimum > _MAX_CARD_POINTS:
        return 0
    for cid in _CARDS_AT_LEAST[minimum]:
        if (_CARD_POINTS[cid] + NOBLE_POINTS * bool(bonuses[_CARD_BONUSES[cid]]) >= needed
                and sum(max(0, cost - held[i]) for i, cost in enumerate(prices[cid])) <= held[-1]):
            possible |= _CARD_BIT[cid]
    return possible


def _second_seat_finish_mask(board):
    """Resolve a final back-seat turn by rank when only a purchase can win."""
    opponent, player = board["players"]
    owned, points = _card_totals(tuple(player["cards"]))
    points += len(player["nobles"]) * NOBLE_POINTS
    nobles = tuple(board["nobles"])
    opposing_points = score(opponent)
    required = max(0 if board["final_round"] else TARGET_SCORE, opposing_points)
    tied = required == opposing_points
    cards = len(player["cards"])
    opposing_cards = len(opponent["cards"])
    if points + NOBLE_POINTS * bool(_eligible_noble_ids(owned, nobles)) >= required + (tied and cards >= opposing_cards):
        return None  # Quiet turns can also win and may need a return or a noble choice.

    held = tuple(player["tokens"][color] for color in TOKEN_COLORS)
    needed = required + (tied and cards + 1 >= opposing_cards) - points
    return _final_purchase_mask(owned, held, needed, nobles)


def _second_seat_requires_buy(board):
    """Can the back seat rule out winning quietly after any front-seat reply?"""
    player = board["players"][1]
    owned, points = _card_totals(tuple(player["cards"]))
    points += NOBLE_POINTS * (len(player["nobles"]) + bool(_eligible_noble_ids(owned, tuple(board["nobles"]))))
    # The front seat can raise the required score, take away a noble or
    # change a tiebreak. Ignore the tiebreak for this lower bound.
    return points < _required(board, 1)


def _finishing_buy(board, buys, excluded=None):
    if buys:
        for cid in _visible(board) + board["players"][1]["reserved"]:
            if cid != excluded and buys & _CARD_BIT[cid]:
                return cid
    return None


def _purchase_step(board, card):
    # The finishing mask has already checked the card and its payment.
    move = {"action": "buy", "player_id": 1, "card_id": card}
    owned, _ = _card_totals(tuple(board["players"][1]["cards"]))
    eligible = _eligible_noble_ids(_with_bonus(owned, _CARD_BONUSES[card]), tuple(board["nobles"]))
    if len(eligible) > 1:
        move["followups"] = [{"action": "choose_noble", "player_id": 1, "noble_id": eligible[0]}]
    return _step(move)


@lru_cache(maxsize=4096)
def _purchase_after_gather(owned, held, required, nobles, supply):
    """Cards that could reach the target with one buy and one resource turn."""
    bonuses = _noble_counts_after_buy(owned, nobles)
    minimum = max(0, required - NOBLE_POINTS * min(2, max(bonuses)))
    if minimum > _MAX_CARD_POINTS:
        return 0
    prices = _discounted_prices(owned)
    possible = 0
    for cid in _CARDS_AT_LEAST[minimum]:
        if _CARD_POINTS[cid] + NOBLE_POINTS * min(2, bonuses[_CARD_BONUSES[cid]]) < required:
            continue
        missing = tuple(max(0, cost - held[i]) for i, cost in enumerate(prices[cid]))
        shortage = sum(missing) - held[-1]
        # Ignore discards and card availability here. A reserve gives at most
        # one gold; a take gives three different colors or a legal pair.
        if (shortage <= supply[-1]
                or shortage <= min(3, sum(bool(count and supply[i]) for i, count in enumerate(missing)))
                or (shortage == 2 and any(count >= 2 and supply[i] == 2 for i, count in enumerate(missing)))):
            possible |= _CARD_BIT[cid]
    return possible


@lru_cache(maxsize=4096)
def _first_of_two_buys(owned, held, required, nobles, stock):
    """Necessary scoring and payment conditions for two successive buys."""
    possible = []
    bonuses = min(2, sum(sum(max(0, NOBLES[nid]["requirements"][color] - owned[i])
                             for i, color in enumerate(COLORS)) <= 2 for nid in nobles))
    minimum = max(0, required - NOBLE_POINTS * bonuses - _MAX_CARD_POINTS)
    if minimum > _MAX_CARD_POINTS:
        return ()
    prices = _discounted_prices(owned)
    for cid in _CARDS_AT_LEAST[minimum]:
        if not stock & _CARD_BIT[cid]:
            continue
        price = prices[cid]
        left = tuple(held[i] - cost for i, cost in enumerate(price))
        gold = held[-1] + sum(min(0, count) for count in left)
        if gold < 0:
            continue
        colored = tuple(max(0, count) for count in left)
        discounts = _with_bonus(owned, _CARD_BONUSES[cid])
        discounted = _discounted_prices(discounts)
        needed = tuple(required - _CARD_POINTS[cid] - NOBLE_POINTS * min(2, count)
                       for count in _noble_counts_after_buy(discounts, nobles))
        minimum_second = max(0, min(needed))
        if minimum_second <= _MAX_CARD_POINTS and any(
            other != cid and stock & _CARD_BIT[other] and _CARD_POINTS[other] >= needed[_CARD_BONUSES[other]]
            and sum(max(0, cost - colored[i]) for i, cost in enumerate(discounted[other])) <= gold
            for other in _CARDS_AT_LEAST[minimum_second]
        ):
            possible.append(cid)
    return tuple(possible)


def _two_turn_buys(position, attacker, required):
    """Return viable first purchases if scoring within two turns requires two buys."""
    board = position.board
    player = board["players"][attacker]
    owned, points = _card_totals(tuple(player["cards"]))
    needed = required - points - len(player["nobles"]) * NOBLE_POINTS
    nobles = tuple(board["nobles"])
    if needed <= min(2, len(_eligible_noble_ids(owned, nobles))) * NOBLE_POINTS:
        return None
    held = tuple(player["tokens"][color] for color in TOKEN_COLORS)
    current = board["current_player"] == attacker
    pending = current and board["phase"] != "action"
    reserved = player["reserved"]
    visible = sum(_CARD_BIT[cid] for cid in _visible(board) + reserved)
    stock = visible | position.pool_mask
    if pending:
        supply = (0,) * len(TOKEN_COLORS)
    elif current:
        bank = board["bank"]
        supply = tuple(2 if bank[color] >= 4 else int(bank[color] > 0) for color in COLORS)
        supply += (int(len(reserved) < 3 and bank["gold"] > 0),)
    else:
        supply = (2,) * len(COLORS) + (int(len(reserved) < 3),)
    if stock & _purchase_after_gather(owned, held, needed, nobles, supply):
        return None
    if pending:
        return ()
    possible = _first_of_two_buys(owned, held, needed, nobles, stock)
    if not current:
        return possible
    return tuple(cid for cid in possible if visible & _CARD_BIT[cid])


def _could_reach(position, attacker, remaining):
    board = position.board
    required = _required(board, attacker)
    ceiling = score(board["players"][attacker]) + _MAX_CARD_POINTS * remaining
    ceiling += NOBLE_POINTS * min(remaining, len(board["nobles"]))
    if ceiling < required:
        return False
    if remaining == 2:
        return _two_turn_buys(position, attacker, required) != ()
    return remaining > 2 or _potential_score(position, attacker, remaining) >= required


def _final_plans(board, attacker):
    player = board["players"][attacker]
    owned, _ = _card_totals(tuple(player["cards"]))
    nobles, points, need = tuple(board["nobles"]), score(player), _required(board, attacker)
    if points + NOBLE_POINTS * bool(_eligible_noble_ids(owned, nobles)) >= need:
        return iter_legal_moves(board, order=_ORDER)
    if board["phase"] != "action":
        return ()
    eligible = {color: NOBLE_POINTS * bool(_eligible_noble_ids(
        tuple(count + (i == index) for i, count in enumerate(owned)), nobles)) for index, color in enumerate(COLORS)}
    cards = {cid for cid in _visible(board) + player["reserved"]
             if points + _CARD_POINTS[cid] + eligible[CARDS[cid]["bonus"]] >= need}
    return iter_legal_moves(board, order=("buy",), buy_cards=cards) if cards else ()


def _step(move, reveal=None):
    return {"action": move} if reveal is None else {"action": move, "reveal": reveal}


class _Search:
    def __init__(self, attacker, max_nodes, time_limit, check_cancelled, pause_interval=0):
        self.attacker = attacker
        self.defender = 1 - attacker
        self.max_nodes = max_nodes
        self.check_cancelled = check_cancelled
        self.started = perf_counter()
        self.deadline = self.started + time_limit if time_limit else None
        self.nodes = 0
        self.pause_interval = pause_interval
        self.pause_at = pause_interval
        self.memo = {}
        self.hints = {}

    def tick(self):
        if self.check_cancelled is not None:
            self.check_cancelled()
        if self.max_nodes and self.nodes >= self.max_nodes:
            raise _Limit("nodes")
        if self.deadline is not None and self.nodes % 8 == 0:
            self.check_time()
        self.nodes += 1
        if self.pause_at and self.nodes >= self.pause_at:
            self.pause_at = self.nodes + self.pause_interval
            return True
        return False

    def check_time(self):
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise _Limit("time")

    def plans(self, position, remaining, *, resource_variants=True):
        board = position.board
        if board["current_player"] == self.attacker:
            if remaining == 1:
                moves = _final_plans(board, self.attacker)
            else:
                cards = _two_turn_buys(position, self.attacker, _required(board, self.attacker)) if remaining == 2 else None
                order = _ATTACK_ORDER if cards is None else ("buy",)
                moves = iter_legal_moves(board, order=order, buy_cards=set(cards) if cards is not None else None)
            for move in moves:
                yield position, move
            return
        if not position.hidden or board["phase"] != "action":
            for move in iter_legal_moves(board, order=_ORDER, resource_variants=resource_variants):
                yield position, move
            return

        for move in iter_legal_moves(board, order=("buy",), resource_variants=resource_variants):
            if move["card_id"] not in position.hidden:
                yield position, move

        harmless_assignment = True
        has_hidden_buy = False
        player = board["players"][self.defender]
        for tier in TIERS:
            slots = [cid for cid in position.hidden if _CARD_TIER[cid] == tier]
            if not slots:
                continue
            harmless = 0
            for cid in position.pools[tier]:
                if not affordable(player, cid):
                    harmless += 1
                    continue
                has_hidden_buy = True
                assigned = position if cid in slots else position.swapped(self.defender, slots[0], cid)
                for move in iter_legal_moves(assigned.board, order=("buy",), buy_cards=(cid,),
                                             resource_variants=resource_variants):
                    yield assigned, move
            harmless_assignment = harmless_assignment and harmless >= len(slots)

        for move in iter_legal_moves(board, order=("reserve", "take", "reserve_deck"),
                                     resource_variants=resource_variants):
            yield position, move
        available = legal_actions(board)
        if harmless_assignment and not (available["take"] or available["reserve"] or available["reserve_deck"] or
                                       any(cid not in position.hidden for cid in available["buy"])):
            if has_hidden_buy:
                # A forced pass would tell the attacker that none of these slots
                # is affordable. Do not treat that narrower belief as refuted.
                yield position, None
            else:
                for move in iter_legal_moves(board, order=("pass",)):
                    yield position, move

    def outcomes(self, position, move, refills=None):
        board = position.board
        actor, kind, cid = board["current_player"], move["action"], move.get("card_id")
        hidden = position.hidden
        if kind == "buy" and cid in hidden:
            tier = _CARD_TIER[cid]
            pools = position.pools.copy()
            pools[tier] = tuple(card for card in pools[tier] if card != cid)
            yield _Position(advance(board, move), pools, tuple(card for card in hidden if card != cid),
                            position.pool_mask ^ _CARD_BIT[cid]), None
            return

        blind = kind == "reserve" and cid is None
        tier = str(move["level"]) if blind else _CARD_TIER.get(cid)
        draws = tier is not None and board["decks"][tier] and (blind or cid in board["market"][tier])
        if not draws:
            yield _Position(advance(board, move), position.pools, hidden, position.pool_mask), None
        elif blind and actor == self.defender:
            after = advance(board, move)
            yield _Position(after, position.pools, hidden + (board["decks"][tier][-1],), position.pool_mask), None
        else:
            for card in position.pools[tier] if refills is None else refills:
                assigned = position.swapped(self.defender, card, board["decks"][tier][-1]) if card in hidden else position
                source = assigned.board
                deck = source["decks"][tier]
                if card != deck[-1]:
                    decks = source["decks"].copy()
                    decks[tier] = [cid for cid in deck if cid != card] + [card]
                    source = dict(source, decks=decks)
                pools = position.pools.copy()
                pools[tier] = tuple(cid for cid in pools[tier] if cid != card)
                yield _Position(advance(source, move), pools, assigned.hidden, position.pool_mask ^ _CARD_BIT[card]), card

    def after(self, position, move, remaining, refills=None):
        return _finish_search(self.after_steps(position, move, remaining, refills))

    def after_steps(self, position, move, remaining, refills=None):
        if self.tick():
            yield None
        if move is None:
            return UNKNOWN, ()
        board = position.board
        attacking = board["current_player"] == self.attacker
        deferred = move["action"] == "reserve" and "return_tokens" not in move and reserve_needs_return(board)
        if attacking and remaining == 1 and not deferred:
            # Once the attacker has used its last turn, the only live branch is
            # the second seat's final reply. Its score test covers all draws.
            after = advance(board, move)
            if self.attacker == 1:
                won = after["phase"] == "finished" and after["winners"] == [self.attacker]
            elif after["final_round"]:
                if position.final_replies is None:
                    position.final_replies = _SecondSeatReplies(board, position.pools)
                won = not position.final_replies.can_prevent_win(after, move.get("card_id"))
            else:
                won = False
            return (MATE if won else NO_MATE), (_step(move),)

        # The last defender reply cannot change the winner by drawing a card.
        if board["final_round"] and board["current_player"] == 1 and not deferred:
            won = advance(board, move)["winners"] == [self.attacker]
            return (MATE if won else NO_MATE), (_step(move),)

        if not attacking and self.attacker == 1 and remaining == 1 and not deferred:
            cid = move.get("card_id")
            tier = _CARD_TIER.get(cid)
            if refills is None and tier is not None and cid in board["market"][tier] and board["decks"][tier]:
                # The refill only changes one purchase on the last turn.
                # Test the entire draw pool using the same finishing mask.
                child, reveal = next(self.outcomes(position, move))
                buys = _second_seat_finish_mask(child.board)
                if buys is not None:
                    card = _finishing_buy(child.board, buys, excluded=reveal)
                    if card is None:
                        refutes = next((cid for cid in position.pools[tier] if not buys & _CARD_BIT[cid]), None)
                        if refutes is not None:
                            return NO_MATE, (_step(move, refutes),)
                        card = reveal
                    return MATE, (_step(move, reveal), _purchase_step(child.board, card))

        result, line = MATE, ()
        for child, reveal in self.outcomes(position, move, refills):
            completed = child.board["phase"] == "finished" or child.board["current_player"] != board["current_player"]
            verdict, continuation = yield from self.node_steps(child, remaining - (attacking and completed))
            if verdict == NO_MATE:
                return NO_MATE, (_step(move, reveal),) + continuation
            if verdict == UNKNOWN:
                result = UNKNOWN
            elif len(continuation) + 1 > len(line):
                line = (_step(move, reveal),) + continuation
        return result, line

    def _last_reply_cut(self, position):
        board = position.board
        if board["final_round"] or board["phase"] != "action":
            return False
        attacker, defender = board["players"][self.attacker], board["players"][self.defender]
        market = _visible(board)
        points = score(attacker)
        guaranteed, best, second = 0, 0, 0
        for cid in market + attacker["reserved"]:
            total = points + _CARD_POINTS[cid]
            if total < TARGET_SCORE or not affordable(attacker, cid):
                continue
            if total > best:
                second, best = best, total
            else:
                second = max(second, total)
            if cid in attacker["reserved"] or (len(defender["reserved"]) == 3 and not affordable(defender, cid)):
                guaranteed = max(guaranteed, total)
        guaranteed = max(guaranteed, second)
        if guaranteed < TARGET_SCORE:
            return False
        reach = _potential_score(position, self.defender, 1)
        if self.attacker == 0:
            return reach < TARGET_SCORE and guaranteed > _potential_score(position, self.defender, 2)
        return guaranteed > reach

    def _ordered_plans(self, position, remaining, hint, resource_variants):
        plans = self.plans(position, remaining, resource_variants=resource_variants)
        if hint is None:
            yield from plans
            return
        earlier = []
        for assigned, move in plans:
            if move == hint:
                yield assigned, move
                break
            earlier.append((assigned, move))
        yield from earlier
        yield from plans

    def node_steps(self, position, remaining):
        if self.tick():
            yield None
        board = position.board
        if board["phase"] == "finished":
            return (MATE if board["winners"] == [self.attacker] else NO_MATE), ()
        attacking = board["current_player"] == self.attacker
        if attacking and self.attacker == 1 and remaining == 1 and board["phase"] == "action":
            buys = _second_seat_finish_mask(board)
            if buys is not None:
                card = _finishing_buy(board, buys)
                return (MATE, (_purchase_step(board, card),)) if card is not None else (NO_MATE, ())
        if not remaining or not _could_reach(position, self.attacker, remaining):
            return NO_MATE, ()
        key = position.key(remaining)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        if not attacking and remaining == 1 and self._last_reply_cut(position):
            verdict, line = MATE, ()
            # Choose a sample continuation; the bound above covers every reply.
            move = next(iter_legal_moves(board, order=_ORDER), None)
            if move is not None:
                child, reveal = next(self.outcomes(position, move))
                try:
                    result, continuation = yield from self.node_steps(child, remaining)
                except _Limit as error:
                    if str(error) == "time":
                        raise
                    result = UNKNOWN
                if result == MATE:
                    line = (_step(move, reveal),) + continuation
        else:
            verdict, line, examined = (NO_MATE if attacking else MATE), (), False
            # A useful move often survives an unrelated refill. Use it only
            # for ordering, then prove it again in the current exact position.
            hint_key = None
            if remaining > 1 and board["phase"] == "action":
                player = board["players"][board["current_player"]]
                owned, _ = _card_totals(tuple(player["cards"]))
                hint_key = bytes((remaining, board["current_player"], _required(board, self.attacker)) + owned
                                 + tuple(player["tokens"][color] for color in TOKEN_COLORS))
            # A final purchase uses only the back seat's existing holdings.
            # Front-seat payments and coin choices leave its options and rank
            # unchanged when a non-purchase win is impossible.
            resource_variants = not (not attacking and self.attacker == 1 and remaining == 1
                                     and _second_seat_requires_buy(board))
            for assigned, move in self._ordered_plans(position, remaining, self.hints.get(hint_key), resource_variants):
                examined = True
                result, continuation = yield from self.after_steps(assigned, move, remaining)
                if (attacking and result == MATE) or (not attacking and result == NO_MATE):
                    verdict, line = result, continuation
                    if hint_key is not None:
                        if len(self.hints) >= _MAX_MOVE_HINTS:
                            self.hints.clear()
                        self.hints[hint_key] = move
                    break
                if result == UNKNOWN:
                    verdict = UNKNOWN
                elif len(continuation) > len(line):
                    line = continuation
            if not attacking and not examined:
                verdict = UNKNOWN
        if verdict != UNKNOWN:
            if len(self.memo) >= _MAX_MEMO_STATES:
                self.memo.clear()
            self.memo[key] = (verdict, line)
        return verdict, line


def _annotated(line):
    return [dict(step, explanation=describe(step["action"])) for step in line]


def root_batches(plans, jobs):
    size = max(1, min(6, (len(plans) + 4 * jobs - 1) // (4 * jobs)))
    return (plans[start:start + size] for start in range(0, len(plans), size))


def batch_steps(attacker, depth, plans, decisive, check_cancelled=None, *, pause_interval=_BROWSER_SLICE_NODES):
    search = _Search(attacker, 0, 0, check_cancelled, pause_interval)
    results = {}
    for index, position, move, refills in plans:
        verdict, line = yield from search.after_steps(position, move, depth, refills)
        results[index] = (verdict, line)
        if verdict == decisive:
            break
    return search.nodes, results


def evaluate_batch(attacker, depth, plans, decisive, check_cancelled=None):
    return _finish_search(batch_steps(attacker, depth, plans, decisive, check_cancelled, pause_interval=0))


def _root_tasks(pending, jobs, split_refills):
    tasks, parts = [], {}
    for index, position, move in pending:
        draws = (None,)
        if split_refills and move is not None and move["action"] == "buy":
            cid = move["card_id"]
            tier = _CARD_TIER[cid]
            board = position.board
            pool = position.pools[tier]
            if cid in board["market"][tier] and board["decks"][tier] and len(pool) >= 8:
                # Interleave the early and late draws so every worker gets
                # hints from the start of the pool before checking its tail.
                groups = min(4, jobs, len(pool) // 4)
                draws = tuple(tuple(pool[j] for j in range(i, len(pool), groups)) for i in range(groups))
        start = len(tasks)
        tasks.extend((start + offset, position, move, cards) for offset, cards in enumerate(draws))
        parts[index] = range(start, len(tasks))
    return tasks, parts


def _refill_answer(results, parts):
    status, longest = MATE, ()
    for part in parts:
        verdict, line = results.get(part, (UNKNOWN, ()))
        if verdict == NO_MATE:
            return verdict, line
        if verdict == UNKNOWN:
            status = UNKNOWN
        elif len(line) > len(longest):
            longest = line
    return status, longest


def _root_answers(search, position, depth, proofs, classify, jobs):
    """Evaluate independent root actions, reusing shallower positive proofs."""
    plans = search.plans(position, depth)
    attacking = position.board["current_player"] == search.attacker
    decisive = None if classify else (MATE if attacking else NO_MATE)
    if jobs > 1 and depth >= 2:
        planned = [(move_key(move) if move is not None else None, assigned, move) for assigned, move in plans]
        pending = [(index, assigned, move) for index, (key, assigned, move) in enumerate(planned) if key not in proofs]
        tasks, parts = _root_tasks(pending, jobs, classify and not attacking and depth >= 3)
        if len(tasks) > 1:
            search.check_time()
            evaluated = yield (search.attacker, depth, tasks, jobs, decisive, search.deadline)
            if evaluated is not None:
                nodes, results, used, timed_out = evaluated
                search.nodes += nodes
                answers = []
                for index, (key, _, move) in enumerate(planned):
                    if key in proofs:
                        answers.append((key, move, MATE, proofs[key]["line"]))
                    elif classify or any(part in results for part in parts[index]):
                        verdict, line = _refill_answer(results, parts[index])
                        answers.append((key, move, verdict, line))
                return answers, used, timed_out
        plans = ((assigned, move) for _, assigned, move in planned)

    def serial():
        for assigned, move in plans:
            key = move_key(move) if move is not None else None
            proof = proofs.get(key)
            if proof is None:
                verdict, line = yield from search.after_steps(assigned, move, depth)
                search.check_time()
            else:
                verdict, line = MATE, proof["line"]
            yield key, move, verdict, line

    return serial(), 1, False


def mate_steps(view, attacker=None, *, max_depth=4, min_depth=1, max_nodes=0, time_limit=0,
               classify=False, check_cancelled=None, jobs=1):
    """Yield independent root branches and return the completed exact proof."""
    if not 1 <= min_depth <= max_depth <= 64 or max_nodes < 0 or time_limit < 0:
        raise ValueError("Invalid mate search limits")
    actor = view["current_player"]
    attacker = actor if attacker is None else attacker
    if attacker not in (0, 1):
        raise ValueError("Invalid proving seat")
    search = _Search(attacker, max_nodes, time_limit, check_cancelled, _BROWSER_SLICE_NODES)
    result = {"attacker": attacker, "status": UNKNOWN, "max_depth": max_depth, "checked_depth": 0,
              "depth": None, "line": [], "proven_actions": [], "refutation": None, "jobs": 1}
    if view["phase"] == "finished":
        won = view["winners"] == [attacker]
        return dict(result, status=MATE if won else NO_MATE, depth=0 if won else None, complete=True, nodes=0, elapsed_ms=0)
    position, reason = _position(view, attacker)
    if position is None:
        return dict(result, reason=reason, complete=False, nodes=0, elapsed_ms=0)

    if max_depth < 2 or max_nodes:
        jobs = 1
    attacking = actor == attacker
    proofs = {}
    try:
        for depth in range(min_depth, max_depth + 1):
            previous_depth = result["checked_depth"]
            search.tick()
            reachable = _could_reach(position, attacker, depth)
            search.check_time()
            if not reachable:
                result.update(status=NO_MATE, checked_depth=depth, complete=True)
                continue
            result.update(status=UNKNOWN, complete=False, refutation=None)
            proved, refuted, unresolved = False, False, False
            longest = ()
            answers, used, timed_out = yield from _root_answers(search, position, depth, proofs, classify, jobs)
            result["jobs"] = max(result["jobs"], used)
            for answer in answers:
                if answer is None:
                    yield None
                    continue
                key, move, verdict, line = answer
                earlier = proofs.get(key)
                if verdict == MATE:
                    proved = True
                    if earlier is None:
                        proofs[key] = {"action": move, "depth": depth, "line": line}
                    if attacking and result["status"] != MATE:
                        result.update(status=MATE, depth=depth, line=_annotated(line))
                    if len(line) > len(longest):
                        longest = line
                    if attacking and not classify:
                        break
                elif verdict == NO_MATE:
                    refuted = True
                    if not attacking and result["refutation"] is None:
                        result.update(status=NO_MATE, checked_depth=depth, refutation=_annotated(line)[0])
                    if not attacking and not classify:
                        break
                else:
                    unresolved = True
            if timed_out:
                raise _Limit("time")
            search.check_time()
            if (attacking and proved) or (not attacking and not refuted and not unresolved and proved):
                result.update(status=MATE, depth=depth, complete=not classify or not unresolved)
                if not attacking:
                    result["line"] = _annotated(longest)
                break
            if not unresolved or (not attacking and refuted):
                result.update(status=NO_MATE, checked_depth=depth, complete=not unresolved)
    except _Limit as error:
        reason = str(error)
        result.update(reason=reason, complete=False)
        if reason == "time":
            result.update(status=UNKNOWN, checked_depth=previous_depth)
        elif result["status"] != MATE and result["checked_depth"] < max_depth:
            result["status"] = UNKNOWN
    if result["status"] == UNKNOWN and "reason" not in result:
        result["reason"] = "hidden_information"
    result["proven_actions"] = [{"action": item["action"], "depth": item["depth"]} for item in proofs.values()]
    result.update(nodes=search.nodes, elapsed_ms=round((perf_counter() - search.started) * 1000))
    return result


def search_jobs(requested=0):
    if type(requested) is not int or requested < 0:
        raise ValueError("Invalid mate search job count")
    if IS_MICROPYTHON or requested == 1:
        return 1
    from gemulator.ai.bruteforce.parallel import default_jobs

    return default_jobs(requested)


def run_search(steps, check_cancelled=None):
    """Drive a search locally; browser workers resume the same steps by RPC."""
    result = None
    while True:
        try:
            work = steps.send(result)
        except StopIteration as done:
            return done.args[0]
        if work is None:
            result = None
            continue
        from gemulator.ai.bruteforce.parallel import evaluate_roots

        result = evaluate_roots(*work, check_cancelled=check_cancelled)


def solve_mate(view, attacker=None, *, max_depth=4, min_depth=1, max_nodes=0, time_limit=0,
               classify=False, check_cancelled=None, jobs=0):
    """Prove a sole win within a number of the attacker's complete turns."""
    steps = mate_steps(view, attacker, max_depth=max_depth, min_depth=min_depth, max_nodes=max_nodes,
                       time_limit=time_limit, classify=classify, check_cancelled=check_cancelled, jobs=search_jobs(jobs))
    return run_search(steps, check_cancelled)
