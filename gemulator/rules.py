"""Complete legal turns, player views, and hidden-position reconstruction."""

from gemulator.catalog import CARDS, COLORS, TOKEN_COLORS
from gemulator.compat import IS_MICROPYTHON, lru_cache, zip
from gemulator.engine import (
    _CARD_BONUSES,
    RuleError,
    _buyable_cards,
    _can_pass,
    _card_totals,
    _discounted_cost,
    _eligible_noble_ids,
    _legal_take_counts,
    _reservable_cards,
    _token_counts,
    apply_action,
    default_payment,
    describe_action,
    token_vector_code,
)

_OPERATION_FIELDS = {
    "take": ("tokens", "return_tokens"),
    "buy": ("card_id", "payment"),
    "reserve": ("card_id", "level", "return_tokens"),
    "return_tokens": ("tokens",),
    "choose_noble": ("noble_id",),
    "pass": (),
}


def operation_fields(move):
    """Keep only fields which describe this executed operation, not unrelated metadata."""
    fields = ("action", "player_id") + _OPERATION_FIELDS[move["action"]]
    return {key: move[key] for key in fields if key in move and move[key] is not None}


def reservations(player):
    return tuple((card["level"], card.get("id")) for card in player["reserved"])


def public_view(view, *, keep_actor=False):
    """Remove private identities even when both seats use the same model."""
    players = []
    for player in view["players"]:
        if keep_actor and player["id"] == view["current_player"]:
            players.append(player)
            continue
        public = {card["id"] for card in player["public_reserved"]}
        players.append(
            dict(
                player,
                reserved=[
                    card if card.get("id") in public else {"hidden": True, "level": card["level"]}
                    for card in player["reserved"]
                ],
            )
        )
    return dict(view, viewer=view["current_player"], players=players)


def unseen_cards_by_level(view):
    """List the cards that could be in a deck or an undisclosed reservation."""
    visible = {c["id"] for row in view["market"].values() for c in row}
    for player in view["players"]:
        visible.update(c["id"] for c in player["cards"])
        visible.update(cid for _, cid in reservations(player) if cid is not None)
    unseen = {tier: [] for tier in ("1", "2", "3")}
    for cid, card in CARDS.items():
        if cid not in visible:
            unseen[str(card["level"])].append(cid)
    return unseen


def position_from_decks(view, decks):
    """Deal hidden reservations from the supplied decks and build a legal board."""
    players = []
    for player in view["players"]:
        held = [cid if cid is not None else decks[str(level)].pop() for level, cid in reservations(player)]
        players.append(
            {
                "id": player["id"],
                "name": player["name"],
                "tokens": player["tokens"].copy(),
                "turns": player["turns"],
                "reserved": held,
                "cards": [c["id"] for c in player["cards"]],
                "public_reserved": [c["id"] for c in player["public_reserved"]],
                "nobles": [n["id"] for n in player["nobles"]],
            }
        )
    return {
        "revision": view["revision"],
        "current_player": view["current_player"],
        "turn": view["turn"],
        "phase": view["phase"],
        "final_round": view["final_round"],
        "winners": view["winners"],
        "id": "sample",
        "players": players,
        "decks": decks,
        "bank": view["bank"].copy(),
        "log": [],
        "market": {tier: [c["id"] for c in view["market"][tier]] for tier in decks},
        "nobles": [n["id"] for n in view["nobles"]],
    }


def sample_position(view, rng):
    decks = unseen_cards_by_level(view)
    for tier in ("1", "2", "3"):
        rng.shuffle(decks[tier])
    return position_from_decks(view, decks)


def _tokens(counts):
    return {c: n for c, n in zip(TOKEN_COLORS, counts, strict=True) if n}


@lru_cache(maxsize=128)
def _token_option(counts):
    return _tokens(counts), token_vector_code(counts)


@lru_cache(maxsize=4)
def _return_options(count):
    """Enumerate only once per excess, in the original color/count order."""
    options = []

    def visit(recurse, remaining, counts):
        if len(counts) == len(TOKEN_COLORS) - 1:
            amounts = counts + (remaining,)
            required = tuple((i, n) for i, n in enumerate(amounts) if n)
            options.append((required, _token_option(amounts)))
            return
        for n in range(remaining + 1):
            recurse(recurse, remaining - n, counts + (n,))

    visit(visit, count, ())
    return tuple(options)


@lru_cache(maxsize=2048)
def _returns(holdings):
    result = []
    for required, option in _return_options(sum(holdings) - 10):
        for i, n in required:
            if n > holdings[i]:
                break
        else:
            result.append(option)
    return tuple(result)


@lru_cache(maxsize=2048)
def _payments(cost, holdings):
    result = []

    def visit(recurse, index, gold, counts):
        if index == len(COLORS):
            result.append(counts + (gold,))
            return
        for ordinary in range(min(cost[index], holdings[index]), -1, -1):
            used = gold + cost[index] - ordinary
            if used <= holdings[-1]:
                recurse(recurse, index + 1, used, counts + (ordinary,))

    visit(visit, 0, 0, ())
    return tuple(result)


def _take_patterns(selections, holdings, distinct):
    seen = set()
    total = sum(holdings)
    for selection in selections:
        taken = selection + (0,)
        tokens, gain = _token_option(taken)
        if total + sum(taken) <= 10:
            if distinct and total >= 8:
                if gain in seen:
                    continue
                seen.add(gain)
            yield tokens, None, gain
            continue
        held = tuple(n + gained for n, gained in zip(holdings, taken, strict=True))
        for returned, paid in _returns(held):
            delta = gain - paid
            if distinct:
                if delta in seen:
                    continue
                seen.add(delta)
            yield tokens, returned, delta


@lru_cache(maxsize=64 if IS_MICROPYTHON else 512)
def _distinct_takes(selections, holdings):
    return tuple(_take_patterns(selections, holdings, True))


def _take_options(bank, holdings, distinct=True, resource_variants=True):
    selections = _legal_take_counts(_token_counts(bank)[:5])
    if distinct and resource_variants:
        # With seven or fewer tokens the hand cannot affect any pickup.
        return _distinct_takes(selections, holdings if sum(holdings) >= 8 else ())
    return _take_patterns(selections, holdings, distinct)


def _take_move(actor, taken, returned):
    action = {"action": "take", "player_id": actor, "tokens": taken.copy()}
    if returned:
        action["return_tokens"] = returned.copy()
    return action


_MOVE_ORDER = ("take", "buy", "reserve", "reserve_deck", "pass")


def reserve_needs_return(game):
    """Reserving while full and collecting gold opens a decision after the draw."""
    return (
        game["phase"] == "action"
        and game["bank"]["gold"] > 0
        and sum(game["players"][game["current_player"]]["tokens"].values()) == 10
    )


def _with_reservation_returns(moves, holdings):
    # The new gold can itself be returned. Neither the drawn card nor the
    # replacement in the market affects which tokens the player holds.
    payments = _returns(holdings[:-1] + (holdings[-1] + 1,))
    for move in moves:
        if move["action"] == "reserve":
            for paid, _ in payments:
                yield dict(move, return_tokens=paid.copy())
        else:
            yield move


def _purchase_plans(actor, cards, owned, holdings, resource_variants=True):
    """Expand payable cards in the caller's order, default payment first."""
    for cid in cards:
        buy = {"action": "buy", "player_id": actor, "card_id": cid}
        yield buy
        if resource_variants and holdings[-1]:
            costs = _discounted_cost(owned, cid)
            # _payments tries the maximum ordinary payment in each color
            # first. That first combination is the implicit default above.
            for paid in _payments(costs, holdings)[1:]:
                yield dict(buy, payment=dict(zip(TOKEN_COLORS, paid, strict=True)))


def _move_plans(game, actor, player, owned, holdings, order, distinct, buy_cards, resource_variants):
    for kind in order:
        if kind == "take":
            for taken, returned, _ in _take_options(game["bank"], holdings, distinct, resource_variants):
                yield _take_move(actor, taken, returned)
                if not resource_variants:
                    break
        elif kind == "buy":
            cards = _buyable_cards(game, player, buy_cards)
            yield from _purchase_plans(actor, cards, owned, holdings, resource_variants)
        elif kind in ("reserve", "reserve_deck"):
            field = "card_id" if kind == "reserve" else "level"
            for target in _reservable_cards(game, player, kind):
                yield {"action": "reserve", "player_id": actor, field: target}
        elif kind == "pass" and _can_pass(game, player):
            yield {"action": "pass", "player_id": actor}


@lru_cache(maxsize=1024)
def _with_bonus(owned, bonus):
    return tuple(count + (i == bonus) for i, count in enumerate(owned))


@lru_cache(maxsize=2048)
def _nobles_by_bonus(owned, nobles):
    return tuple(_eligible_noble_ids(_with_bonus(owned, i), nobles) for i in range(len(COLORS)))


def _with_noble_choices(moves, actor, owned, nobles, *, deferred=False):
    if not nobles or max(owned) < 2:
        yield from moves
        return
    quiet = _eligible_noble_ids(owned, nobles)
    by_bonus = None
    for move in moves:
        if move["action"] == "buy":
            if by_bonus is None:
                by_bonus = _nobles_by_bonus(owned, nobles)
            eligible = by_bonus[_CARD_BONUSES[move["card_id"]]]
        elif deferred and move["action"] == "reserve":
            yield move
            continue
        else:
            eligible = quiet
        if len(eligible) > 1:
            for noble in eligible:
                yield dict(move, followups=[{"action": "choose_noble", "player_id": actor, "noble_id": noble}])
        else:
            yield move


def iter_legal_moves(
    game, *, distinct=True, order=_MOVE_ORDER, buy_cards=None, resource_variants=True, combine_reservations=False
):
    """Generate legal plans, optionally keeping one take, one return and the default payment."""
    actor, phase = game["current_player"], game["phase"]
    if phase == "finished":
        return
    player = game["players"][actor]
    owned = _card_totals(tuple(player["cards"]))[0]
    nobles = tuple(game["nobles"])
    if phase == "choose_noble":
        for noble in _eligible_noble_ids(owned, nobles):
            yield {"action": phase, "player_id": actor, "noble_id": noble}
        return

    holdings = _token_counts(player["tokens"])
    if phase == "return_tokens":
        payments = _returns(holdings)
        if not resource_variants:
            payments = payments[:1]
        moves = ({"action": phase, "player_id": actor, "tokens": paid.copy()} for paid, _ in payments)
    else:
        moves = _move_plans(game, actor, player, owned, holdings, order, distinct, buy_cards, resource_variants)
    deferred = reserve_needs_return(game)
    if deferred and combine_reservations:
        moves = _with_reservation_returns(moves, holdings)
        deferred = False
    yield from _with_noble_choices(moves, actor, owned, nobles, deferred=deferred)


def legal_moves(game, *, distinct=True):
    """Include payment variants, legal returns and each available noble choice."""
    return tuple(iter_legal_moves(game, distinct=distinct))


def turn_steps(game, move, *, simulate=False):
    """Apply a plan through the next turn or a reservation's return decision."""
    first = {key: value for key, value in move.items() if key != "followups"} if "followups" in move else move
    for command in (first,) + tuple(move.get("followups", ())):
        if game["current_player"] != move["player_id"]:
            raise RuleError("后续选择不属于当前回合。")
        after = apply_action(game, command, simulate=simulate, record_log=not simulate)
        yield game, after, command
        game = after
    if first["action"] == "reserve" and game["phase"] == "return_tokens" and not move.get("followups"):
        return
    if game["phase"] != "finished" and game["current_player"] == move["player_id"]:
        raise RuleError("搜索计划缺少本回合的必要选择。")


def advance(game, move):
    for _, after, _ in turn_steps(game, move, simulate=True):
        game = after
    return game


def describe(move, board):
    if move["action"] == "buy" and move.get("payment") is None:
        player = board["players"][move["player_id"]]
        cid = move["card_id"]
        if "deck_counts" in board:
            cards = player["reserved"] + board["market"][str(CARDS[cid]["level"])]
            payment = next(card["suggested_payment"] for card in cards if card.get("id") == cid)
        else:
            payment = default_payment(player, cid)
        move = dict(move, payment=payment)
    return describe_action(move, gold=board["bank"]["gold"] > 0)


def reservation_parts(move):
    """Separate the two decisions of a reservation with a token return."""
    opening = {key: value for key, value in move.items() if key not in ("return_tokens", "followups")}
    reply = {"action": "return_tokens", "player_id": move["player_id"], "tokens": move["return_tokens"]}
    if move.get("followups"):
        reply["followups"] = move["followups"]
    return opening, reply
