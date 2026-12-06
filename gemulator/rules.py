"""Complete legal turns, player views, and hidden-position reconstruction."""

from gemulator.catalog import CARDS, COLOR_NAMES, COLORS, TOKEN_COLORS
from gemulator.compat import lru_cache
from gemulator.engine import RuleError, _card_totals, _eligible_noble_ids, apply_action, default_payment, legal_actions, price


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
        players.append(dict(player, reserved=[card if card.get("id") in public else
                            {"hidden": True, "level": card["level"]} for card in player["reserved"]]))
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
        players.append({"id": player["id"], "name": player["name"], "tokens": player["tokens"].copy(),
                        "turns": player["turns"], "reserved": held, "cards": [c["id"] for c in player["cards"]],
                        "public_reserved": [c["id"] for c in player["public_reserved"]],
                        "nobles": [n["id"] for n in player["nobles"]]})
    return dict({k: view[k] for k in ("revision", "current_player", "turn", "phase", "final_round", "winners")},
                id="sample", players=players, decks=decks, bank=view["bank"].copy(), log=[],
                market={tier: [c["id"] for c in view["market"][tier]] for tier in decks},
                nobles=[n["id"] for n in view["nobles"]])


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


def legal_moves(game, *, distinct=True):
    """Include payment variants, all mandatory returns and each noble choice."""
    actor = game["current_player"]
    player = game["players"][actor]
    phase = game["phase"]
    owned = _card_totals(tuple(player["cards"]))[0]
    nobles = tuple(game["nobles"])
    holdings = _counts(player["tokens"])
    by_bonus = {}

    def with_noble(move, bonus=None):
        if bonus not in by_bonus:
            discounts = tuple(n + int(c == bonus) for c, n in zip(COLORS, owned)) if bonus else owned
            by_bonus[bonus] = _eligible_noble_ids(discounts, nobles)
        eligible = by_bonus[bonus]
        if len(eligible) > 1:
            for noble in eligible:
                yield dict(move, followups=[{"action": "choose_noble", "player_id": actor, "noble_id": noble}])
        else:
            yield move

    if phase == "return_tokens":
        return tuple(plan for paid in _returns(holdings)
                     for plan in with_noble({"action": phase, "player_id": actor, "tokens": _tokens(paid)}))
    if phase == "choose_noble":
        return tuple({"action": phase, "player_id": actor, "noble_id": n} for n in _eligible_noble_ids(owned, nobles))
    if phase != "action":
        return ()

    available = legal_actions(game)
    moves = list(_takes(actor, available["take"], holdings, distinct))
    for cid in available["buy"]:
        buy = {"action": "buy", "player_id": actor, "card_id": cid}
        moves.append(buy)
        if holdings[-1]:
            costs = price(player, cid)
            standard = _counts(default_payment(player, cid))
            for paid in _payments(tuple(costs[c] for c in COLORS), holdings):
                if paid != standard:
                    moves.append(dict(buy, payment=dict(zip(TOKEN_COLORS, paid))))
    reserve = {"action": "reserve", "player_id": actor}
    targets = [dict(reserve, card_id=cid) for cid in available["reserve"]]
    targets.extend(dict(reserve, level=tier) for tier in available["reserve_deck"])
    if targets and sum(holdings) == 10 and game["bank"]["gold"]:
        returns = [_tokens(paid) for paid in _returns(holdings[:-1] + (holdings[-1] + 1,))]
        moves.extend(dict(move, return_tokens=paid) for move in targets for paid in returns)
    else:
        moves.extend(targets)
    if available["pass"]:
        moves.append({"action": "pass", "player_id": actor})
    if not nobles or max(owned) < 2:
        return tuple(moves)
    return tuple(plan for move in moves for plan in with_noble(move, CARDS[move["card_id"]]["bonus"]
                                                             if move["action"] == "buy" else None))


def turn_steps(game, move, *, simulate=False):
    """Apply one complete turn through the same rules used by human actions."""
    first = {key: value for key, value in move.items() if key != "followups"}
    for command in (first,) + tuple(move.get("followups", ())):
        if game["current_player"] != move["player_id"]:
            raise RuleError("后续选择不属于当前回合。")
        after = apply_action(game, command, simulate=simulate, record_log=not simulate)
        yield game, after, command
        game = after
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
    if move.get("return_tokens"):
        detail += "，归还" + coins(move["return_tokens"])
    return detail
