"""Full-width AND/OR proofs using only the proving player's information."""

from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS
from gemulator.compat import IS_MICROPYTHON, lru_cache, perf_counter
from gemulator.engine import (
    _CARD_BONUSES,
    _CARD_COSTS,
    NOBLE_POINTS,
    TARGET_SCORE,
    _card_totals,
    _eligible_noble_ids,
    _token_counts,
    default_payment,
    describe_action,
    score,
)
from gemulator.rules import (
    _nobles_by_bonus,
    _purchase_plans,
    _with_bonus,
    _with_noble_choices,
    advance,
    iter_legal_moves,
    position_from_decks,
    public_view,
    reservation_parts,
    reservations,
    reserve_needs_return,
    unseen_cards_by_level,
)

CHECKMATE, NO_CHECKMATE, UNKNOWN, SKIPPED = "checkmate", "no_checkmate", "unknown", "skipped"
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
_CARDS_AT_LEAST = tuple(
    tuple(cid for cid, points in _CARD_POINTS.items() if points >= needed) for needed in range(_MAX_CARD_POINTS + 1)
)
_CARD_FROM_BIT = {bit: cid for cid, bit in _CARD_BIT.items()}
_POINT_MASKS = tuple(sum(_CARD_BIT[cid] for cid in cards) for cards in _CARDS_AT_LEAST)
_BONUS_MASKS = tuple(sum(_CARD_BIT[cid] for cid in CARDS if _CARD_BONUSES[cid] == i) for i in range(len(COLORS)))
_COST_MASKS = tuple(
    tuple(
        sum(_CARD_BIT[cid] for cid, cost in _CARD_COSTS.items() if cost[i] <= amount)
        for amount in range(max(cost[i] for cost in _CARD_COSTS.values()) + 1)
    )
    for i in range(len(COLORS))
)
_TIER_MASKS = {tier: sum(_CARD_BIT[cid] for cid, level in _CARD_TIER.items() if level == tier) for tier in TIERS}
_MAX_MEMO_STATES = 32768 if IS_MICROPYTHON else 65536
_MAX_MOVE_HINTS = 1024
_BROWSER_SLICE_NODES = 4096 if IS_MICROPYTHON else 0


@lru_cache(maxsize=1024)
def _pack_cards(cards):
    return bytes(sorted(_CARD_ID[cid] for cid in cards)) + b"\xff"


@lru_cache(maxsize=1024)
def _pack_row(deck_size, cards):
    return bytes((deck_size,)) + _pack_cards(cards)


@lru_cache(maxsize=32)
def _pack_nobles(nobles):
    return bytes(sorted(_NOBLE_ID[nid] for nid in nobles)) + b"\xff"


@lru_cache(maxsize=1024)
def _pack_player(tokens, cards, noble_count, visible):
    owned, points = _card_totals(cards)
    return bytes(tokens + owned + (points + NOBLE_POINTS * noble_count, len(cards))) + _pack_cards(visible)


@lru_cache(maxsize=2048)
def _card_mask(cards):
    return sum(_CARD_BIT[cid] for cid in cards)


def _mask_cards(mask):
    while mask:
        bit = mask & -mask
        yield _CARD_FROM_BIT[bit]
        mask ^= bit


@lru_cache(maxsize=4096)
def _payable_mask(resources, gold):
    """Intersect cost masks with a shared gold budget across colors."""
    if not gold:
        mask = _POINT_MASKS[0]
        for i, limits in enumerate(_COST_MASKS):
            mask &= limits[min(resources[i], len(limits) - 1)]
        return mask

    payable = [_POINT_MASKS[0]] * (gold + 1)
    for i, limits in enumerate(_COST_MASKS):
        held = resources[i]
        maximum = len(limits) - 1 - held
        if maximum <= 0:
            continue
        # Descending budgets keep smaller entries at the previous color.
        for budget in range(gold, -1, -1):
            mask = payable[budget] & limits[held]
            for used in range(1, min(budget, maximum) + 1):
                mask |= payable[budget - used] & limits[held + used]
            payable[budget] = mask
    return payable[gold]


@lru_cache(maxsize=4096)
def _payable_with(owned, held):
    return _payable_mask(tuple(count + held[i] for i, count in enumerate(owned)), held[-1])


def move_key(move):
    """An identity for a complete turn independent of dictionary key order."""
    noble = next((step["noble_id"] for step in move.get("followups", ())), move.get("noble_id"))
    resources = tuple(
        tuple(move[field].get(color, 0) for color in TOKEN_COLORS) if field in move else ()
        for field in ("tokens", "payment", "return_tokens")
    )
    return (move["action"], move.get("card_id"), move.get("level"), noble) + resources


def _opening_key(board, move):
    """Match a recorded choice to its legal representative."""
    key = move_key(move)
    kind = move["action"]
    if kind == "take":
        taken, returned = move["tokens"], move.get("return_tokens", {})
        return key[:4] + (tuple(taken.get(color, 0) - returned.get(color, 0) for color in TOKEN_COLORS),)
    if kind == "buy" and "payment" in move:
        expected = default_payment(board["players"][move["player_id"]], move["card_id"])
        if all(move["payment"].get(color, 0) == expected[color] for color in TOKEN_COLORS):
            return key[:5] + ((),) + key[6:]
    if kind == "reserve" and not any(move.get("return_tokens", {}).values()):
        return key[:6] + ((),)
    return key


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
    In an abstract proof each tier's pool covers the deck, these hidden
    reservations, and the public slots counted in ``blanks``.
    """

    def __init__(self, board, pools, hidden, pool_mask=None, blanks=None):
        self.board = board
        self.pools = pools
        self.hidden = hidden
        self.pool_mask = (
            pool_mask if pool_mask is not None else sum(_CARD_BIT[cid] for cards in pools.values() for cid in cards)
        )
        self.final_replies = None
        self._market_mask = None
        self._back_needs_purchase = None
        self._two_turn_choices = None
        # In a blank proof, unknown public slots count against the stock,
        # but their representative cards are absent from the engine board.
        self.blanks = blanks

    def back_needs_purchase(self):
        if self._back_needs_purchase is None:
            self._back_needs_purchase = _second_seat_requires_buy(self.board)
        return self._back_needs_purchase

    def two_turn_buys(self, seat, required):
        cached = self._two_turn_choices
        if cached is None or cached[0] != seat or cached[1] != required:
            cached = self._two_turn_choices = (seat, required, _two_turn_buys(self, seat, required))
        return cached[2]

    def known_stock(self, player):
        if self._market_mask is None:
            market = self.board["market"]
            self._market_mask = (
                _card_mask(tuple(market["1"])) | _card_mask(tuple(market["2"])) | _card_mask(tuple(market["3"]))
            )
        return self._market_mask | _card_mask(tuple(player["reserved"]))

    def possible_stock(self, player, *, ignore_hidden=False):
        stock = self.known_stock(player)
        if ignore_hidden:
            stock &= ~_card_mask(self.hidden)
        for tier in _unknown_purchase_tiers(self, player, ignore_hidden=ignore_hidden):
            stock |= self.pool_mask & _TIER_MASKS[tier]
        return stock

    def swapped(self, defender, slot, deck_card):
        board = self.board
        tier = _CARD_TIER[slot]
        decks = board["decks"]
        if deck_card in decks[tier]:
            deck = decks[tier].copy()
            deck[deck.index(deck_card)] = slot
            decks = dict(decks)
            decks[tier] = deck
        players = board["players"].copy()
        held = players[defender]["reserved"].copy()
        held[held.index(slot)] = deck_card
        players[defender] = dict(players[defender], reserved=held)
        return _Position(
            dict(board, players=players, decks=decks),
            self.pools,
            tuple(deck_card if cid == slot else cid for cid in self.hidden),
            self.pool_mask,
            self.blanks,
        )

    def show_blank(self, defender, index, tier, card, blank_counts):
        """Expose one possible identity of a blank so the defender can play it."""
        assigned = self
        board = self.board
        deck = board["decks"][tier]
        if card in deck or card in self.hidden:
            missing = next(cid for cid in self.pools[tier] if cid not in deck and cid not in self.hidden)
            if card in self.hidden:
                assigned = self.swapped(defender, card, missing)
                board = assigned.board
            else:
                decks = dict(board["decks"])
                decks[tier] = [missing if cid == card else cid for cid in deck]
                board = dict(board, decks=decks)
        market = dict(board["market"])
        market[tier] = market[tier] + [card]
        pools = dict(self.pools)
        pools[tier] = tuple(cid for cid in pools[tier] if cid != card)
        blanks = list(blank_counts)
        blanks[index] -= 1
        return _Position(dict(board, market=market), pools, assigned.hidden, self.pool_mask ^ _CARD_BIT[card], tuple(blanks))

    def key(self, remaining):
        board = self.board
        header = (remaining, board["current_player"], _PHASES.index(board["phase"]), board["final_round"])
        data = bytearray(header + _token_counts(board["bank"]))
        data.extend(_pack_nobles(tuple(board["nobles"])))
        for tier in TIERS:
            data.extend(_pack_row(len(board["decks"][tier]), tuple(board["market"][tier])))
        for player in board["players"]:
            reserved = player["reserved"]
            visible = tuple(cid for cid in reserved if cid not in self.hidden) if self.hidden else tuple(reserved)
            data.extend(_pack_player(_token_counts(player["tokens"]), tuple(player["cards"]), len(player["nobles"]), visible))
        data.extend(self.pool_mask.to_bytes(_POOL_BYTES, "little"))
        if self.blanks is not None:
            data.extend(bytes(self.blanks))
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


def _unknown_purchase_tiers(position, player, *, ignore_hidden=False):
    tiers = set() if ignore_hidden else {_CARD_TIER[cid] for cid in player["reserved"] if cid in position.hidden}
    if position.blanks is not None:
        tiers.update(tier for i, tier in enumerate(TIERS) if position.blanks[i])
    return tiers


def _required(board, attacker):
    return max(0 if board["final_round"] else TARGET_SCORE, score(board["players"][1 - attacker]))


@lru_cache(maxsize=128)
def _discounted_prices(owned):
    return {cid: tuple(max(0, cost - owned[i]) for i, cost in enumerate(costs)) for cid, costs in _CARD_COSTS.items()}


def _could_score_in_one_turn(position, seat, required):
    board = position.board
    player = board["players"][seat]
    owned, points = _card_totals(tuple(player["cards"]))
    points += NOBLE_POINTS * len(player["nobles"])
    nobles = tuple(board["nobles"])
    if points + NOBLE_POINTS * bool(_eligible_noble_ids(owned, nobles)) >= required:
        return True
    current = board["current_player"] == seat
    if current and board["phase"] != "action":
        return False

    held = _token_counts(player["tokens"])
    buys = _final_purchase_mask(owned, held, required - points, nobles)
    if not buys:
        return False
    stock = position.possible_stock(player) if current else position.known_stock(player) | position.pool_mask
    return bool(stock & buys)


@lru_cache(maxsize=2048)
def _noble_counts_after_buy(owned, nobles):
    return tuple(map(len, _nobles_by_bonus(owned, nobles)))


@lru_cache(maxsize=4096)
def _scoring_purchases(owned, needed, nobles, noble_limit):
    possible = 0
    for bonus, count in enumerate(_noble_counts_after_buy(owned, nobles)):
        minimum = max(0, needed - NOBLE_POINTS * min(noble_limit, count))
        if minimum <= _MAX_CARD_POINTS:
            possible |= _BONUS_MASKS[bonus] & _POINT_MASKS[minimum]
    return possible


@lru_cache(maxsize=4096)
def _final_purchase_mask(owned, held, needed, nobles):
    scoring = _scoring_purchases(owned, needed, nobles, 1)
    return (scoring & _payable_with(owned, held)) if scoring else 0


class _SecondSeatReplies:
    """Compare the second seat's replies against all first-seat finishes on this board."""

    def __init__(self, game, unseen, *, blank=False, ignore_defender_blind=False):
        opponent = game["players"][1]
        self.ignore_defender_blind = ignore_defender_blind
        self.owned, points = _card_totals(tuple(opponent["cards"]))
        self.points = points + NOBLE_POINTS * len(opponent["nobles"])
        self.card_count = len(opponent["cards"])
        self.buyable = _payable_with(self.owned, _token_counts(opponent["tokens"]))
        self.game = game
        self.unseen = unseen
        self.pools = []
        self.blank = blank

    def _prepare_stock(self):
        game = self.game
        self.visible = _card_mask(tuple(game["players"][1]["public_reserved"]))
        for tier, cards in self.unseen.items():
            row = _card_mask(tuple(game["market"][tier]))
            self.visible |= row
            size = len(game["decks"][tier])
            hidden = 0 if self.ignore_defender_blind else len(cards) - size
            self.pools.append((row if size else 0, hidden, _card_mask(tuple(cards))))

    def _available(self, targets, removed, *, guaranteed=False):
        if not targets:
            return False
        if not self.pools:
            self._prepare_stock()
        if targets & self.visible & ~removed:
            return True
        for row, hidden, pool in self.pools:
            slots = hidden + bool(removed & row)
            if not slots or not pool & targets:
                continue
            if not guaranteed:
                return True
            # Hidden reservations and the refill must be distinct cards.
            # A purchase is forced only if there are too few harmless cards.
            harmless = pool & ~targets
            for _ in range(slots):
                if not harmless:
                    return True
                harmless &= harmless - 1
        return False

    def can_prevent_win(self, game, removed, *, purchase=None):
        first = game["players"][0]
        first_score = score(first)
        first_cards = len(first["cards"])
        nobles = tuple(game["nobles"])
        if purchase is not None:
            # The second seat's buying power is independent of the payment.
            # Only a quiet reply may need the actual post-payment bank.
            first_score += _CARD_POINTS[removed]
            first_cards += 1
            owned = _card_totals(tuple(first["cards"]))[0]
            eligible = _nobles_by_bonus(owned, nobles)[_CARD_BONUSES[removed]]
            if eligible:
                claimed = eligible[0] if len(eligible) == 1 else purchase["followups"][0]["noble_id"]
                nobles = tuple(nid for nid in nobles if nid != claimed)
                first_score += NOBLE_POINTS
            if first_score < TARGET_SCORE and not game["final_round"]:
                return True
        required = first_score + (self.card_count + 1 > first_cards)
        removed = _CARD_BIT.get(removed, 0)
        targets = self.buyable & _scoring_purchases(self.owned, required - self.points, nobles, 1)
        if self._available(targets, removed):
            return True
        quiet_score = self.points + NOBLE_POINTS * bool(_eligible_noble_ids(self.owned, nobles))
        if (quiet_score, -self.card_count) < (first_score, -first_cards):
            return False
        # A pass is legal only when no other action is available.
        if purchase is not None:
            game = advance(game, purchase)
        can_take = any(game["bank"][color] for color in COLORS)
        can_reserve = len(game["players"][1]["reserved"]) < 3 and (
            self.blank or any(game["market"].values()) or any(game["decks"].values())
        )
        return can_take or can_reserve or not self._available(self.buyable, removed, guaranteed=True)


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

    held = _token_counts(player["tokens"])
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


def _purchase_step(board, card, nobles=None):
    # The finishing mask has already checked the card and its payment.
    move = {"action": "buy", "player_id": 1, "card_id": card}
    owned, _ = _card_totals(tuple(board["players"][1]["cards"]))
    eligible = _eligible_noble_ids(
        _with_bonus(owned, _CARD_BONUSES[card]), tuple(board["nobles"]) if nobles is None else nobles
    )
    if len(eligible) > 1:
        move["followups"] = [{"action": "choose_noble", "player_id": 1, "noble_id": eligible[0]}]
    return _step(board, move)


def _back_seat_purchase_reply(position, move, refills):
    """Resolve the last back-seat purchase without applying the front move.

    The caller has ruled out winning quietly. The front seat can change the
    target rank, remove a noble and replace at most one market card. Its
    payments and token choices cannot change the back seat's purchasing power.
    """
    board = position.board
    front, back = board["players"]
    cid = move.get("card_id")
    bought = move["action"] == "buy"
    front_owned, front_points = _card_totals(tuple(front["cards"]))
    front_points += len(front["nobles"]) * NOBLE_POINTS
    nobles = tuple(board["nobles"])
    if bought:
        front_owned = _with_bonus(front_owned, _CARD_BONUSES[cid])
        front_points += _CARD_POINTS[cid]
    eligible = _eligible_noble_ids(front_owned, nobles)
    if eligible:
        if len(eligible) == 1:
            removed = eligible[0]
        elif not move.get("followups"):
            return None
        else:
            removed = move["followups"][0]["noble_id"]
        nobles = tuple(noble for noble in nobles if noble != removed)
        front_points += NOBLE_POINTS

    owned, points = _card_totals(tuple(back["cards"]))
    points += len(back["nobles"]) * NOBLE_POINTS
    required = max(0 if board["final_round"] else TARGET_SCORE, front_points)
    tied_rank = required == front_points and len(back["cards"]) + 1 >= len(front["cards"]) + bought
    held = _token_counts(back["tokens"])
    wins = _final_purchase_mask(owned, held, required + tied_rank - points, nobles)

    tier = _CARD_TIER.get(cid)
    removed_from_market = tier is not None and cid in board["market"][tier]
    available = position.known_stock(back) & wins
    if removed_from_market:
        available &= ~_CARD_BIT[cid]
    known = _CARD_FROM_BIT[available & -available] if available else None
    draws = ()
    if removed_from_market and board["decks"][tier] and position.blanks is None:
        draws = position.pools[tier] if refills is None else refills
    if known is None:
        if not draws:
            return NO_CHECKMATE, (_step(board, move),)
        counterexample = next((card for card in draws if not wins & _CARD_BIT[card]), None)
        if counterexample is not None:
            return NO_CHECKMATE, (_step(board, move, counterexample),)
        known = draws[0]
    return CHECKMATE, (_step(board, move, draws[0] if draws else None), _purchase_step(board, known, nobles))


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
        if (
            shortage <= supply[-1]
            or shortage <= min(3, sum(bool(count and supply[i]) for i, count in enumerate(missing)))
            or (shortage == 2 and any(count >= 2 and supply[i] == 2 for i, count in enumerate(missing)))
        ):
            possible |= _CARD_BIT[cid]
    return possible


@lru_cache(maxsize=4096)
def _first_of_two_buys(owned, held, required, nobles, stock):
    """Necessary scoring and payment conditions for two successive buys."""
    possible = []
    bonuses = min(
        2,
        sum(
            sum(max(0, NOBLES[nid]["requirements"][color] - owned[i]) for i, color in enumerate(COLORS)) <= 2 for nid in nobles
        ),
    )
    minimum = max(0, required - NOBLE_POINTS * bonuses - _MAX_CARD_POINTS)
    if minimum > _MAX_CARD_POINTS:
        return ()
    prices = _discounted_prices(owned)
    first = stock & _POINT_MASKS[minimum] & _payable_with(owned, held)
    for cid in _mask_cards(first):
        price = prices[cid]
        left = tuple(held[i] - cost for i, cost in enumerate(price))
        gold = held[-1] + sum(min(0, count) for count in left)
        colored = tuple(max(0, count) for count in left)
        discounts = _with_bonus(owned, _CARD_BONUSES[cid])
        second = (stock ^ _CARD_BIT[cid]) & _scoring_purchases(discounts, required - _CARD_POINTS[cid], nobles, 2)
        if second and second & _payable_with(discounts, colored + (gold,)):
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
    held = _token_counts(player["tokens"])
    current = board["current_player"] == attacker
    pending = current and board["phase"] != "action"
    reserved = player["reserved"]
    stock = position.known_stock(player) | position.pool_mask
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
    visible = position.possible_stock(player)
    return tuple(cid for cid in possible if visible & _CARD_BIT[cid])


def _could_reach(position, attacker, remaining):
    board = position.board
    required = _required(board, attacker)
    if remaining == 1:
        return _could_score_in_one_turn(position, attacker, required)
    ceiling = score(board["players"][attacker]) + _MAX_CARD_POINTS * remaining
    ceiling += NOBLE_POINTS * min(remaining, len(board["nobles"]))
    if ceiling < required:
        return False
    if remaining == 2:
        return position.two_turn_buys(attacker, required) != ()
    return remaining > 2


def _final_plans(board, attacker):
    player = board["players"][attacker]
    owned, points = _card_totals(tuple(player["cards"]))
    points += NOBLE_POINTS * len(player["nobles"])
    nobles, need = tuple(board["nobles"]), _required(board, attacker)
    if points + NOBLE_POINTS * bool(_eligible_noble_ids(owned, nobles)) >= need:
        return iter_legal_moves(board, order=_ORDER)
    if board["phase"] != "action":
        return ()
    held = _token_counts(player["tokens"])
    mask = _final_purchase_mask(owned, held, need - points, nobles)
    cards = (cid for cid in _visible(board) + player["reserved"] if mask & _CARD_BIT[cid])
    moves = _purchase_plans(attacker, cards, owned, held)
    return _with_noble_choices(moves, attacker, owned, nobles)


def _step(board, move, reveal=None):
    step = {"action": move}
    if reveal is not None:
        step["reveal"] = reveal
    if move["action"] == "buy" and move.get("payment") is None:
        step["payment"] = default_payment(board["players"][move["player_id"]], move["card_id"])
    if move["action"] == "reserve" and board["bank"]["gold"]:
        step["gold"] = True
    return step


def _replace_draw(after, tier, drawn, card, actor, slot):
    """Change just the drawn card, keeping the original successor intact."""
    if card == drawn:
        return after
    board = after.copy()
    deck = after["decks"][tier]
    if card in deck:
        board["decks"] = after["decks"].copy()
        deck = board["decks"][tier] = deck.copy()
        deck[deck.index(card)] = drawn
    if slot is None:
        # A blind reservation is appended before any required discard.
        players = board["players"] = after["players"].copy()
        players[actor] = dict(players[actor], reserved=players[actor]["reserved"][:-1] + [card])
    else:
        market = board["market"] = after["market"].copy()
        market[tier] = market[tier].copy()
        market[tier][slot] = card
    return board


class _Search:
    def __init__(self, attacker, time_limit, check_cancelled, pause_interval=0, *, ignore_defender_blind=False):
        self.attacker = attacker
        self.defender = 1 - attacker
        self.ignore_defender_blind = ignore_defender_blind
        self.check_cancelled = check_cancelled
        self.started = perf_counter()
        self.deadline = self.started + time_limit if time_limit else None
        self.nodes = 0
        self.pause_interval = pause_interval
        self.pause_at = pause_interval
        self.memo = {}
        self.hints = {}
        self.refill_hints = {}

    def tick(self):
        if self.check_cancelled is not None:
            self.check_cancelled()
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
                cards = position.two_turn_buys(self.attacker, _required(board, self.attacker)) if remaining == 2 else None
                order = _ATTACK_ORDER if cards is None else ("buy",)
                moves = iter_legal_moves(board, order=order, buy_cards=set(cards) if cards is not None else None)
            for move in moves:
                # An omitted market slot might make a pass illegal.
                if move["action"] != "pass" or not any(position.blanks or ()):
                    yield position, move
            return
        has_blanks = any(position.blanks or ())
        if board["phase"] != "action" or not (position.hidden or has_blanks):
            for move in iter_legal_moves(board, order=_ORDER, resource_variants=resource_variants):
                yield position, move
            return

        public_moves = False
        for move in iter_legal_moves(board, order=("buy",), resource_variants=resource_variants):
            if move["card_id"] not in position.hidden:
                public_moves = True
                yield position, move

        harmless_assignment = True
        has_hidden_buy = False
        player = board["players"][self.defender]
        for tier in () if self.ignore_defender_blind else TIERS:
            slots = [cid for cid in position.hidden if _CARD_TIER[cid] == tier]
            if not slots:
                continue
            harmless = 0
            payable = _payable_with(_card_totals(tuple(player["cards"]))[0], _token_counts(player["tokens"]))
            for cid in position.pools[tier]:
                if not payable & _CARD_BIT[cid]:
                    harmless += 1
                    continue
                has_hidden_buy = True
                assigned = position if cid in slots else position.swapped(self.defender, slots[0], cid)
                for move in iter_legal_moves(
                    assigned.board, order=("buy",), buy_cards=(cid,), resource_variants=resource_variants
                ):
                    yield assigned, move
            harmless_assignment = harmless_assignment and harmless >= len(slots)

        if has_blanks:
            yield from self._blank_plans(position, ("buy",), resource_variants)
        for move in iter_legal_moves(board, order=("reserve",), resource_variants=resource_variants):
            public_moves = True
            yield position, move
        if has_blanks and len(player["reserved"]) < 3:
            yield from self._blank_plans(position, ("reserve",), resource_variants)
        for move in iter_legal_moves(board, order=("take", "reserve_deck"), resource_variants=resource_variants):
            public_moves = True
            yield position, move
        if harmless_assignment and not public_moves:
            if has_hidden_buy or has_blanks or (self.ignore_defender_blind and position.hidden):
                # A possibly forced pass must not be resolved from a placeholder
                # reservation's identity.
                yield position, None
            else:
                for move in iter_legal_moves(board, order=("pass",)):
                    yield position, move

    def _blank_plans(self, position, order, resource_variants):
        blanks = position.blanks
        if blanks is None:
            return
        buying = order == ("buy",)
        payable = _POINT_MASKS[0]
        if buying:
            player = position.board["players"][self.defender]
            owned, _ = _card_totals(tuple(player["cards"]))
            held = _token_counts(player["tokens"])
            payable = _payable_with(owned, held)
        for index, tier in enumerate(TIERS):
            if not blanks[index]:
                continue
            # When the deck is nonempty, a blind reservation already covers
            # taking any of these cards without telling the attacker its ID.
            if not buying and position.board["decks"][tier]:
                continue
            for cid in position.pools[tier]:
                if not _CARD_BIT[cid] & payable:
                    continue
                assigned = position.show_blank(self.defender, index, tier, cid, blanks)
                for move in iter_legal_moves(
                    assigned.board, order=order, buy_cards=(cid,), resource_variants=resource_variants
                ):
                    if move["card_id"] == cid:
                        yield assigned, move

    def _blank_refill(self, position, move, tier, child=None):
        if child is None:
            board = advance(position.board, move)
            hidden = position.hidden
        else:
            # Reuse the first concrete successor and keep its example intact.
            board = dict(child.board, market=dict(child.board["market"]))
            board["market"][tier] = board["market"][tier].copy()
            hidden = child.hidden
        board["market"][tier].pop(position.board["market"][tier].index(move["card_id"]))
        blanks = [0, 0, 0] if position.blanks is None else list(position.blanks)
        blanks[int(tier) - 1] += 1
        return _Position(board, position.pools, hidden, position.pool_mask, tuple(blanks))

    def outcomes(self, position, move, refills=None):
        board = position.board
        actor, kind, cid = board["current_player"], move["action"], move.get("card_id")
        hidden = position.hidden
        if kind == "buy" and cid in hidden:
            tier = _CARD_TIER[cid]
            pools = position.pools.copy()
            pools[tier] = tuple(card for card in pools[tier] if card != cid)
            yield (
                _Position(
                    advance(board, move),
                    pools,
                    tuple(card for card in hidden if card != cid),
                    position.pool_mask ^ _CARD_BIT[cid],
                    position.blanks,
                ),
                None,
            )
            return

        blind = kind == "reserve" and cid is None
        tier = str(move["level"]) if blind else None if cid is None else _CARD_TIER.get(cid)
        draws = tier is not None and board["decks"][tier] and (blind or cid in board["market"][tier])
        if not draws:
            yield _Position(advance(board, move), position.pools, hidden, position.pool_mask, position.blanks), None
        elif blind and actor == self.defender:
            after = advance(board, move)
            yield (
                _Position(after, position.pools, hidden + (board["decks"][tier][-1],), position.pool_mask, position.blanks),
                None,
            )
        elif not blind and position.blanks is not None:
            yield self._blank_refill(position, move, tier), None
        else:
            # Payment, noble visits and turn completion are independent of the
            # reveal. Only a draw from a hidden slot needs a new assignment.
            drawn = board["decks"][tier][-1]
            slot = None if blind else board["market"][tier].index(cid)
            after = None
            for card in position.pools[tier] if refills is None else refills:
                if card in hidden:
                    assigned = position.swapped(self.defender, card, drawn)
                    child, slots = advance(assigned.board, move), assigned.hidden
                else:
                    if after is None:
                        after = advance(board, move)
                    child, slots = _replace_draw(after, tier, drawn, card, actor, slot), hidden
                pools = position.pools.copy()
                pools[tier] = tuple(cid for cid in pools[tier] if cid != card)
                yield _Position(child, pools, slots, position.pool_mask ^ _CARD_BIT[card], position.blanks), card

    def after(self, position, move, remaining, refills=None):
        return _finish_search(self.after_steps(position, move, remaining, refills))

    def _order_refills(self, board, cards, attacking, hint):
        # Public draws can help either seat. Try the ones most likely to
        # break the proof first, then verify the remaining draws normally.
        player = board["players"][1 - board["current_player"]]
        owned, _ = _card_totals(tuple(player["cards"]))
        held = _token_counts(player["tokens"])
        payable = _payable_with(owned, held)
        wins = payable & _scoring_purchases(owned, TARGET_SCORE - score(player), tuple(board["nobles"]), 1)
        direction = -1 if attacking else 1

        def priority(cid):
            bit = _CARD_BIT[cid]
            return (cid != hint, direction * bool(wins & bit), direction * bool(payable & bit), direction * _CARD_POINTS[cid])

        return sorted(cards, key=priority)

    def after_steps(self, position, move, remaining, refills=None, *, order_refills=False):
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
            purchase = move if self.attacker == 0 and move["action"] == "buy" else None
            after = board if purchase else advance(board, move)
            if self.attacker == 1:
                won = after["phase"] == "finished" and after["winners"] == [self.attacker]
            elif purchase or after["final_round"]:
                if (
                    position.final_replies is None
                    or position.final_replies.ignore_defender_blind != self.ignore_defender_blind
                ):
                    position.final_replies = _SecondSeatReplies(
                        board,
                        position.pools,
                        blank=any(position.blanks or ()),
                        ignore_defender_blind=self.ignore_defender_blind,
                    )
                won = not position.final_replies.can_prevent_win(after, move.get("card_id"), purchase=purchase)
            else:
                won = False
            return (CHECKMATE if won else NO_CHECKMATE), (_step(board, move),)

        # The last defender reply cannot change the winner by drawing a card.
        if board["final_round"] and board["current_player"] == 1 and not deferred:
            won = advance(board, move)["winners"] == [self.attacker]
            return (CHECKMATE if won else NO_CHECKMATE), (_step(board, move),)

        if (
            not attacking
            and self.attacker == 1
            and remaining == 1
            and not deferred
            and board["phase"] == "action"
            and position.back_needs_purchase()
        ):
            direct = _back_seat_purchase_reply(position, move, refills)
            if direct is not None:
                return direct

        if position.blanks is None and not attacking and self.attacker == 1 and remaining == 1 and not deferred:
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
                            return NO_CHECKMATE, (_step(board, move, refutes),)
                        card = reveal
                    return CHECKMATE, (_step(board, move, reveal), _purchase_step(child.board, card))

        cid = move.get("card_id")
        tier = _CARD_TIER.get(cid)
        public_refill = (
            position.blanks is None
            and tier is not None
            and cid in board["market"][tier]
            and board["decks"][tier]
            and len(position.pools[tier] if refills is None else refills) > 2
        )
        hint_key = None
        if public_refill and remaining >= 2 and (order_refills or not IS_MICROPYTHON):
            hint_key = (board["current_player"], tier, remaining)
            cards = position.pools[tier] if refills is None else refills
            refills = self._order_refills(board, cards, attacking, self.refill_hints.get(hint_key))
        result, line = CHECKMATE, ()
        for index, (child, reveal) in enumerate(self.outcomes(position, move, refills)):
            completed = child.board["phase"] == "finished" or child.board["current_player"] != board["current_player"]
            depth = remaining - (attacking and completed)
            verdict, continuation = yield from self.node_steps(child, depth)
            if verdict == NO_CHECKMATE:
                if hint_key is not None:
                    self.refill_hints[hint_key] = reveal
                return NO_CHECKMATE, (_step(board, move, reveal),) + continuation
            if verdict == UNKNOWN:
                result = UNKNOWN
            elif len(continuation) + 1 > len(line):
                line = (_step(board, move, reveal),) + continuation
            if index == 0 and public_refill:
                # Keep one real continuation as the witness. The blank grants
                # the defender extra options, so only its positive result can
                # cover the remaining draws.
                blank = self._blank_refill(position, move, tier, child)
                covered, _ = yield from self.node_steps(blank, depth)
                if covered == CHECKMATE:
                    break
        return result, line

    def _last_reply_cut(self, position):
        board = position.board
        if board["final_round"] or board["phase"] != "action":
            return False
        attacker, defender = board["players"][self.attacker], board["players"][self.defender]
        nobles = tuple(board["nobles"])
        points = score(attacker)
        owned, _ = _card_totals(tuple(attacker["cards"]))
        held = _token_counts(attacker["tokens"])
        buys = position.known_stock(attacker) & _final_purchase_mask(owned, held, TARGET_SCORE - points, nobles)
        if not buys:
            return False
        held_cards = _card_mask(tuple(attacker["reserved"]))
        single_market_buy = not (buys & (buys - 1)) and not (buys & held_cards)
        can_reserve = len(defender["reserved"]) < 3
        if single_market_buy and can_reserve:
            return False
        defender_owned, _ = _card_totals(tuple(defender["cards"]))
        defender_held = _token_counts(defender["tokens"])
        defender_payable = _payable_with(defender_owned, defender_held)
        if single_market_buy and buys & defender_payable:
            return False

        defender_nobles = _nobles_by_bonus(defender_owned, nobles)
        claimed = set(_eligible_noble_ids(defender_owned, nobles))
        gain = NOBLE_POINTS * bool(claimed)
        defender_buys = defender_payable & position.possible_stock(defender, ignore_hidden=self.ignore_defender_blind)
        for cid in _mask_cards(defender_buys):
            eligible = defender_nobles[_CARD_BONUSES[cid]]
            gain = max(gain, _CARD_POINTS[cid] + NOBLE_POINTS * bool(eligible))
            claimed.update(eligible)
        reach = score(defender) + gain
        if self.attacker == 0 and reach >= TARGET_SCORE:
            return False

        guaranteed, best, second = 0, 0, 0
        attacker_nobles = _nobles_by_bonus(owned, nobles)
        protected = held_cards
        if not can_reserve:
            protected |= buys & ~defender_buys
        for cid in _mask_cards(buys):
            eligible = attacker_nobles[_CARD_BONUSES[cid]]
            # The defender claims at most one noble, even across all possible
            # purchases of undisclosed reservations.
            noble = len(eligible) > 1 or any(nid not in claimed for nid in eligible)
            total = points + _CARD_POINTS[cid] + NOBLE_POINTS * noble
            if total > best:
                second, best = best, total
            else:
                second = max(second, total)
            if protected & _CARD_BIT[cid]:
                guaranteed = max(guaranteed, total)
        guaranteed = max(guaranteed, second)
        if guaranteed < TARGET_SCORE or guaranteed <= reach:
            return False
        return self.attacker == 1 or _two_turn_buys(position, self.defender, guaranteed) == ()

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
            return (CHECKMATE if board["winners"] == [self.attacker] else NO_CHECKMATE), ()
        attacking = board["current_player"] == self.attacker
        if attacking and self.attacker == 1 and remaining == 1 and board["phase"] == "action":
            buys = _second_seat_finish_mask(board)
            if buys is not None:
                card = _finishing_buy(board, buys)
                return (CHECKMATE, (_purchase_step(board, card),)) if card is not None else (NO_CHECKMATE, ())
        if not remaining or not _could_reach(position, self.attacker, remaining):
            return NO_CHECKMATE, ()
        key = position.key(remaining)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        if not attacking and remaining == 1 and self._last_reply_cut(position):
            verdict, line = CHECKMATE, ()
            # Choose a sample continuation; the bound above covers every reply.
            sample = next(self.plans(position, remaining), None) if position.blanks is None else None
            if sample is not None and sample[1] is not None:
                assigned, move = sample
                child, reveal = next(self.outcomes(assigned, move))
                result, continuation = yield from self.node_steps(child, remaining)
                if result == CHECKMATE:
                    line = (_step(board, move, reveal),) + continuation
        else:
            verdict, line, examined = (NO_CHECKMATE if attacking else CHECKMATE), (), False
            # A useful move often survives an unrelated refill. Use it only
            # for ordering, then prove it again in the current exact position.
            hint_key = None
            if remaining > 1 and board["phase"] == "action":
                player = board["players"][board["current_player"]]
                owned, _ = _card_totals(tuple(player["cards"]))
                hint_key = bytes(
                    (remaining, board["current_player"], _required(board, self.attacker))
                    + owned
                    + _token_counts(player["tokens"])
                )
            # A final purchase uses only the back seat's existing holdings.
            # Front-seat payments and coin choices leave its options and rank
            # unchanged when a non-purchase win is impossible.
            resource_variants = not (
                not attacking and self.attacker == 1 and remaining == 1 and position.back_needs_purchase()
            )
            for assigned, move in self._ordered_plans(position, remaining, self.hints.get(hint_key), resource_variants):
                examined = True
                result, continuation = yield from self.after_steps(assigned, move, remaining)
                if (attacking and result == CHECKMATE) or (not attacking and result == NO_CHECKMATE):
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
    grouped = []
    for step in line:
        move = step["action"]
        if grouped and move["action"] in ("return_tokens", "choose_noble"):
            previous = grouped[-1]["action"]
            if previous["player_id"] == move["player_id"]:
                if move["action"] == "return_tokens":
                    combined = dict(previous, return_tokens=move["tokens"])
                    if move.get("followups"):
                        combined["followups"] = move["followups"]
                    grouped[-1]["action"] = combined
                else:
                    grouped[-1]["action"] = dict(previous, followups=list(previous.get("followups", ())) + [move])
                continue
        grouped.append(step.copy())
    for step in grouped:
        move = step["action"]
        payment = step.pop("payment", None)
        if payment is not None:
            move = dict(move, payment=payment)
        gold = step.pop("gold", False)
        step["explanation"] = describe_action(move, gold=gold)
        if move["action"] == "reserve" and move.get("return_tokens"):
            opening, reply = reservation_parts(move)
            step["parts"] = [describe_action(opening, gold=gold), describe_action(reply)]
    return grouped


def root_batches(plans, jobs):
    size = max(1, min(6, (len(plans) + 4 * jobs - 1) // (4 * jobs)))
    return (plans[start : start + size] for start in range(0, len(plans), size))


def batch_steps(
    attacker,
    depth,
    plans,
    decisive,
    check_cancelled=None,
    *,
    pause_interval=_BROWSER_SLICE_NODES,
    ignore_defender_blind=False,
):
    search = _Search(attacker, 0, check_cancelled, pause_interval, ignore_defender_blind=ignore_defender_blind)
    results = {}
    for index, position, move, refills in plans:
        verdict, line = yield from search.after_steps(position, move, depth, refills)
        results[index] = (verdict, line)
        if verdict == decisive:
            break
    return search.nodes, results


def evaluate_batch(attacker, depth, plans, decisive, check_cancelled=None, *, ignore_defender_blind=False):
    return _finish_search(
        batch_steps(
            attacker, depth, plans, decisive, check_cancelled, pause_interval=0, ignore_defender_blind=ignore_defender_blind
        )
    )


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
    status, longest = CHECKMATE, ()
    for part in parts:
        verdict, line = results.get(part, (UNKNOWN, ()))
        if verdict == NO_CHECKMATE:
            return verdict, line
        if verdict == UNKNOWN:
            status = UNKNOWN
        elif len(line) > len(longest):
            longest = line
    return status, longest


def _root_answers(search, position, depth, proofs, classify, jobs, preferred_answer=None):
    """Evaluate independent root actions, reusing already verified answers."""
    known = {key: (CHECKMATE, proof["line"]) for key, proof in proofs.items() if proof["depth"] <= depth}
    if preferred_answer is not None:
        key, verdict, line = preferred_answer
        known[key] = (verdict, line)
    plans = search.plans(position, depth)
    attacking = position.board["current_player"] == search.attacker
    decisive = None if classify else (CHECKMATE if attacking else NO_CHECKMATE)
    if jobs > 1 and depth >= 2:
        planned = [(move_key(move) if move is not None else None, assigned, move) for assigned, move in plans]
        pending = [(index, assigned, move) for index, (key, assigned, move) in enumerate(planned) if key not in known]
        # Keep each refill pool together when native workers already have
        # enough independent moves. This reuses one blank proof per move.
        split_refills = classify and not attacking and depth >= 3 and (IS_MICROPYTHON or len(pending) < jobs * 2)
        tasks, parts = _root_tasks(pending, jobs, split_refills)
        if len(tasks) > 1:
            search.check_time()
            evaluated = yield (
                search.attacker,
                depth,
                tasks,
                jobs,
                decisive,
                search.deadline,
                parts,
                search.ignore_defender_blind,
            )
            if evaluated is not None:
                nodes, results, used, timed_out = evaluated
                search.nodes += nodes
                answers = []
                for index, (key, _, move) in enumerate(planned):
                    if key in known:
                        verdict, line = known[key]
                        answers.append((key, move, verdict, line))
                    elif classify or any(part in results for part in parts[index]):
                        verdict, line = _refill_answer(results, parts[index])
                        answers.append((key, move, verdict, line))
                return answers, used, timed_out
        plans = ((assigned, move) for _, assigned, move in planned)

    def serial():
        for assigned, move in plans:
            key = move_key(move) if move is not None else None
            answer = known.get(key)
            if answer is None:
                verdict, line = yield from search.after_steps(assigned, move, depth)
                search.check_time()
            else:
                verdict, line = answer
            yield key, move, verdict, line

    return serial(), 1, False


def _check_preferred(search, position, recorded, depths, result):
    proofs, answers, reach_by_depth = {}, {}, {}
    board = position.board
    kind = recorded["action"]
    order = ("reserve_deck",) if kind == "reserve" and "level" in recorded else (kind,)
    opening = _opening_key(board, recorded)
    move = next((move for move in iter_legal_moves(board, order=order) if _opening_key(board, move) == opening), None)
    if move is None:
        return proofs, answers, reach_by_depth
    key = move_key(move)
    for depth in depths:
        result["preferred_opening"] = {"status": UNKNOWN, "depth": depth}
        if search.tick():
            yield None
        reachable = reach_by_depth[depth] = _could_reach(position, search.attacker, depth)
        verdict, line = NO_CHECKMATE, ()
        if reachable and any(plan is not None and move_key(plan) == key for _, plan in search.plans(position, depth)):
            verdict, line = yield from search.after_steps(position, move, depth, order_refills=True)
            if verdict == NO_CHECKMATE:
                answers[depth] = (key, verdict, line)
        result["preferred_opening"]["status"] = verdict
        if verdict == CHECKMATE:
            proofs[key] = {"action": move, "depth": depth, "line": line}
            result.update(status=CHECKMATE, depth=depth, line=_annotated(line))
            break
    return proofs, answers, reach_by_depth


def played_win_steps(previous, plan, limits, check_cancelled):
    """Verify just the preceding move, using the mover's information at that turn."""
    depth = previous.get("depth")
    after_return = previous.get("after_return")
    if depth and after_return is None:
        return True, 0
    max_depth, seconds = limits
    actor = previous["actor"]
    search = _Search(actor, seconds, check_cancelled, _BROWSER_SLICE_NODES)
    try:
        if not depth:
            position, _ = _position(previous["view"], actor)
            if position is None or plan is None:
                return False, 0
            result = {}
            yield from _check_preferred(search, position, plan, range(1, max_depth + 1), result)
            depth = result.get("depth")
        if depth and after_return is not None:
            # A winning reservation guarantees some return for each draw.
            # Check the actual return and noble choice against every reply.
            position, _ = _position(after_return, actor)
            if position is None:
                return False, search.nodes
            verdict, _ = yield from search.node_steps(position, max(1, depth - 1))
            return verdict == CHECKMATE, search.nodes
        return bool(depth), search.nodes
    except _Limit:
        return False, search.nodes


def _verify_reservation_returns(search, position, result, preferred):
    """Only certify a fixed repayment when it works for every possible draw."""
    openings = result["proven_actions"]
    targets = {
        (item["action"].get("card_id"), item["action"].get("level")): item
        for item in openings
        if item["action"]["action"] == "reserve"
    }
    if not targets:
        return
    moves = iter_legal_moves(position.board, order=("reserve", "reserve_deck"), combine_reservations=True)
    candidates = [(move, targets.get((move.get("card_id"), move.get("level")))) for move in moves]
    played = result.get("preferred_opening", {})
    preferred_key = move_key(preferred) if played.get("reservation_depth") else None
    if preferred_key:
        candidates.sort(key=lambda pair: move_key(pair[0]) != preferred_key)
    fixed = []
    try:
        for move, proof in candidates:
            if not proof:
                continue
            if preferred_key and move_key(move) == preferred_key:
                verdict = played["status"]
            else:
                search.check_time()
                verdict, _ = yield from search.after_steps(position, move, proof["depth"])
            if verdict == CHECKMATE:
                fixed.append({"action": move, "depth": proof["depth"]})
                proof["fixed"] = True
    except _Limit:
        result.update(status=UNKNOWN, reason="time", complete=False)
    # When different draws need different returns, retain the adaptive proof
    # for the position, without awarding 100% to an unverified pair.
    result["proven_actions"] = [item for item in openings if not item.get("fixed")] + fixed


def checkmate_steps(
    view,
    attacker=None,
    *,
    max_depth=4,
    min_depth=1,
    time_limit=0.0,
    classify=True,
    check_cancelled=None,
    jobs=1,
    preferred_action=None,
    ignore_defender_blind=False,
    combine_reservations=False,
):
    """Yield independent root branches and stop at the first proven depth."""
    if not 1 <= min_depth <= max_depth <= 64 or time_limit < 0:
        raise ValueError("Invalid checkmate search limits")
    actor = view["current_player"]
    attacker = actor if attacker is None else attacker
    if attacker not in (0, 1):
        raise ValueError("Invalid proving seat")
    search = _Search(attacker, time_limit, check_cancelled, _BROWSER_SLICE_NODES, ignore_defender_blind=ignore_defender_blind)
    result = {
        "attacker": attacker,
        "status": UNKNOWN,
        "max_depth": max_depth,
        "checked_depth": 0,
        "depth": None,
        "line": [],
        "proven_actions": [],
        "refutation": None,
        "jobs": 1,
    }
    if ignore_defender_blind:
        result["ignore_defender_blind"] = True
    if view["phase"] == "finished":
        won = view["winners"] == [attacker]
        return dict(
            result, status=CHECKMATE if won else NO_CHECKMATE, depth=0 if won else None, complete=True, nodes=0, elapsed_ms=0
        )
    position, reason = _position(view, attacker)
    if position is None:
        return dict(result, reason=reason, complete=False, nodes=0, elapsed_ms=0)

    if max_depth < 2:
        jobs = 1
    attacking = actor == attacker
    combine = combine_reservations and attacking and reserve_needs_return(position.board)
    proofs = {}
    preferred_answers, reach_by_depth = {}, {}
    previous_depth = 0
    depths = range(min_depth, max_depth + 1)
    try:
        if attacking and preferred_action is not None:
            preferred = preferred_action
            if combine and preferred["action"] == "reserve":
                preferred = {key: value for key, value in preferred.items() if key not in ("return_tokens", "followups")}
            proofs, preferred_answers, reach_by_depth = yield from _check_preferred(
                search, position, preferred, depths, result
            )
            if proofs and combine and preferred_action["action"] == "reserve" and preferred_action.get("return_tokens"):
                # Verify the actual repayment before other openings consume the deadline.
                played = result["preferred_opening"]
                played.update(status=UNKNOWN, reservation_depth=played["depth"])
                verdict, _ = yield from search.after_steps(position, preferred_action, played["depth"])
                played["status"] = verdict
        for depth in depths:
            previous_depth = result["checked_depth"]
            search.tick()
            reachable = reach_by_depth[depth] if depth in reach_by_depth else _could_reach(position, attacker, depth)
            search.check_time()
            if not reachable:
                result.update(status=NO_CHECKMATE, checked_depth=depth, complete=True)
                continue
            result.update(status=UNKNOWN, complete=False, refutation=None)
            proved, refuted, unresolved = False, False, False
            longest = ()
            answers, used, timed_out = yield from _root_answers(
                search, position, depth, proofs, classify, jobs, preferred_answers.get(depth)
            )
            result["jobs"] = max(result["jobs"], used)
            for answer in answers:
                if answer is None:
                    yield None
                    continue
                key, move, verdict, line = answer
                earlier = proofs.get(key)
                if verdict == CHECKMATE:
                    proved = True
                    if earlier is None or depth < earlier["depth"]:
                        proofs[key] = {"action": move, "depth": depth, "line": line}
                    if attacking and (result["depth"] is None or depth < result["depth"]):
                        result.update(status=CHECKMATE, depth=depth, line=_annotated(line))
                    if len(line) > len(longest):
                        longest = line
                    if attacking and not classify:
                        break
                elif verdict == NO_CHECKMATE:
                    refuted = True
                    if not attacking and result["refutation"] is None:
                        result.update(status=NO_CHECKMATE, checked_depth=depth, refutation=_annotated(line)[0])
                    if not attacking and not classify:
                        break
                else:
                    unresolved = True
            if timed_out:
                raise _Limit("time")
            search.check_time()
            if (attacking and proved) or (not attacking and not refuted and not unresolved and proved):
                result.update(status=CHECKMATE, complete=not classify or not unresolved)
                if not attacking:
                    result["depth"] = depth
                    result["line"] = _annotated(longest)
                break
            if not unresolved or (not attacking and refuted):
                result.update(status=NO_CHECKMATE, checked_depth=depth, complete=not unresolved)
    except _Limit:
        result.update(status=UNKNOWN, reason="time", complete=False, checked_depth=previous_depth)
    if result["status"] == UNKNOWN and "reason" not in result:
        result["reason"] = "hidden_information"
    result["proven_actions"] = [{"action": item["action"], "depth": item["depth"]} for item in proofs.values()]
    if combine:
        yield from _verify_reservation_returns(search, position, result, preferred_action)
    result.update(nodes=search.nodes, elapsed_ms=round((perf_counter() - search.started) * 1000))
    return result


def search_jobs(requested=0):
    if type(requested) is not int or requested < 0:
        raise ValueError("Invalid checkmate search job count")
    if IS_MICROPYTHON or requested == 1:
        return 1
    from gemulator.ai.checkmate.parallel import default_jobs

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
        from gemulator.ai.checkmate.parallel import evaluate_roots

        result = evaluate_roots(*work, check_cancelled=check_cancelled)


def solve_checkmate(
    view,
    attacker=None,
    *,
    max_depth=4,
    min_depth=1,
    time_limit=0.0,
    classify=True,
    check_cancelled=None,
    jobs=0,
    preferred_action=None,
    ignore_defender_blind=False,
):
    """Prove a sole win within a number of the attacker's complete turns."""
    steps = checkmate_steps(
        view,
        attacker,
        max_depth=max_depth,
        min_depth=min_depth,
        time_limit=time_limit,
        classify=classify,
        check_cancelled=check_cancelled,
        jobs=search_jobs(jobs),
        preferred_action=preferred_action,
        ignore_defender_blind=ignore_defender_blind,
    )
    return run_search(steps, check_cancelled)
