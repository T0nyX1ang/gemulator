"""Complete legal turns, player views, and hidden-position reconstruction."""

from gemulator.catalog import CARDS, COLOR_NAMES, COLORS, TOKEN_COLORS
from gemulator.compat import lru_cache
from gemulator.engine import (
    RuleError,
    _buyable_cards,
    _can_pass,
    _card_totals,
    _eligible_noble_ids,
    _payment_for_cost,
    _reservable_cards,
    apply_action,
    legal_takes,
    price,
)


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
    return dict(
        {k: view[k] for k in ("revision", "current_player", "turn", "phase", "final_round", "winners")},
        id="sample",
        players=players,
        decks=decks,
        bank=view["bank"].copy(),
        log=[],
        market={tier: [c["id"] for c in view["market"][tier]] for tier in decks},
        nobles=[n["id"] for n in view["nobles"]],
    )


def sample_position(view, rng):
    decks = unseen_cards_by_level(view)
    for tier in ("1", "2", "3"):
        rng.shuffle(decks[tier])
    return position_from_decks(view, decks)


def _counts(tokens):
    return tuple(tokens.get(color, 0) for color in TOKEN_COLORS)


def _tokens(counts):
    return {c: n for c, n in zip(TOKEN_COLORS, counts) if n}


@lru_cache(maxsize=2048)
def _returns(holdings):
    result = []

    def visit(index, remaining, counts):
        if index == len(holdings) - 1:
            if remaining <= holdings[index]:
                result.append(counts + (remaining,))
            return
        for count in range(min(remaining, holdings[index]) + 1):
            visit(index + 1, remaining - count, counts + (count,))

    visit(0, sum(holdings) - 10, ())
    visit = None
    return tuple(result)


@lru_cache(maxsize=2048)
def _payments(cost, holdings):
    result = []

    def visit(index, gold, counts):
        if index == len(COLORS):
            result.append(counts + (gold,))
            return
        for ordinary in range(min(cost[index], holdings[index]), -1, -1):
            used = gold + cost[index] - ordinary
            if used <= holdings[-1]:
                visit(index + 1, used, counts + (ordinary,))

    visit(0, 0, ())
    visit = None
    return tuple(result)


def _takes(actor, selections, holdings, distinct):
    seen = set()
    distinct = distinct and sum(holdings) >= 8
    for taken in selections:
        action = {"action": "take", "player_id": actor, "tokens": taken}
        held = tuple(n + gained for n, gained in zip(holdings, _counts(taken)))
        if sum(held) <= 10:
            key = bytes(held)
            if not distinct or key not in seen:
                if distinct:
                    seen.add(key)
                yield action
            continue
        for returned in _returns(held):
            if distinct:
                after = bytes(n - paid for n, paid in zip(held, returned))
                if after in seen:
                    continue
                seen.add(after)
            yield dict(action, return_tokens=_tokens(returned))


_MOVE_ORDER = ("take", "buy", "reserve", "reserve_deck", "pass")


def reserve_needs_return(game):
    """Reserving while full and collecting gold opens a decision after the draw."""
    return (
        game["phase"] == "action"
        and game["bank"]["gold"] > 0
        and sum(game["players"][game["current_player"]]["tokens"].values()) == 10
    )


def _move_plans(game, actor, player, holdings, order, distinct, buy_cards, resource_variants):
    for kind in order:
        if kind == "take":
            takes = _takes(actor, legal_takes(game["bank"]), holdings, distinct)
            if resource_variants:
                yield from takes
            else:
                take = next(takes, None)
                if take is not None:
                    yield take
        elif kind == "buy":
            for cid in _buyable_cards(game, player, buy_cards):
                buy = {"action": "buy", "player_id": actor, "card_id": cid}
                yield buy
                if resource_variants and holdings[-1]:
                    costs = price(player, cid)
                    standard = _counts(_payment_for_cost(player, costs))
                    for paid in _payments(tuple(costs[c] for c in COLORS), holdings):
                        if paid != standard:
                            yield dict(buy, payment=dict(zip(TOKEN_COLORS, paid)))
        elif kind in ("reserve", "reserve_deck"):
            field = "card_id" if kind == "reserve" else "level"
            for target in _reservable_cards(game, player, kind):
                yield {"action": "reserve", "player_id": actor, field: target}
        elif kind == "pass" and _can_pass(game, player):
            yield {"action": "pass", "player_id": actor}


def iter_legal_moves(game, *, distinct=True, order=_MOVE_ORDER, buy_cards=None, resource_variants=True):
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

    holdings = _counts(player["tokens"])
    if phase == "return_tokens":
        payments = _returns(holdings)
        if not resource_variants:
            payments = payments[:1]
        moves = ({"action": phase, "player_id": actor, "tokens": _tokens(paid)} for paid in payments)
    else:
        moves = _move_plans(game, actor, player, holdings, order, distinct, buy_cards, resource_variants)
    if not nobles or max(owned) < 2:
        yield from moves
        return
    deferred = reserve_needs_return(game)
    by_bonus = {}
    for move in moves:
        if deferred and move["action"] == "reserve":
            yield move
            continue
        bonus = CARDS[move["card_id"]]["bonus"] if move["action"] == "buy" else None
        if bonus not in by_bonus:
            discounts = tuple(n + int(c == bonus) for c, n in zip(COLORS, owned)) if bonus else owned
            by_bonus[bonus] = _eligible_noble_ids(discounts, nobles)
        eligible = by_bonus[bonus]
        if len(eligible) > 1:
            for noble in eligible:
                yield dict(move, followups=[{"action": "choose_noble", "player_id": actor, "noble_id": noble}])
        else:
            yield move


def legal_moves(game, *, distinct=True):
    """Include payment variants, legal returns and each available noble choice."""
    return tuple(iter_legal_moves(game, distinct=distinct))


def turn_steps(game, move, *, simulate=False):
    """Apply a plan through the next turn or a reservation's return decision."""
    first = {key: value for key, value in move.items() if key != "followups"}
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


def describe(move):
    def coins(tokens):
        return "、".join(f"{COLOR_NAMES[c]}×{n}" for c, n in tokens.items() if n)

    kind, cid = move["action"], move.get("card_id")
    if cid is not None:
        card = CARDS[cid]
        verb = "购买" if kind == "buy" else "预留"
        detail = f"{verb}{card['level']}级{COLOR_NAMES[card['bonus']]}卡（{card['points']} 点声望）"
    elif kind == "reserve":
        detail = f"盲抽预留{move['level']}级卡牌"
    elif kind in ("take", "return_tokens"):
        detail = ("拿取" if kind == "take" else "归还") + coins(move["tokens"])
    else:
        detail = "选择贵族来访" if kind == "choose_noble" else "跳过回合"
    returned = move.get("return_tokens") or next(
        (step["tokens"] for step in move.get("followups", ()) if step["action"] == "return_tokens"), None
    )
    if returned:
        detail += "，归还" + coins(returned)
    return detail
