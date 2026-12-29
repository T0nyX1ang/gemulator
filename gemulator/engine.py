"""Rules engine, independent of HTTP and storage. All state is JSON serializable."""

from gemulator.catalog import CARDS, COLOR_NAMES, COLORS, NOBLES, TOKEN_COLORS, empty_tokens
from gemulator.compat import IS_MICROPYTHON, combinations, deepcopy, lru_cache, make_rng, uuid4, zip

TARGET_SCORE = 15
NOBLE_POINTS = 3
DEFAULT_NAMES = ("玩家一", "玩家二")

# MicroPython's default strip() only handles ASCII whitespace.
_NAME_WHITESPACE = (
    " \t\n\r\v\f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)

_CARD_COSTS = {card_id: tuple(card["cost"][color] for color in COLORS) for card_id, card in CARDS.items()}
_CARD_BONUSES = {card_id: COLORS.index(card["bonus"]) for card_id, card in CARDS.items()}

if IS_MICROPYTHON:

    def _micro_token_counts(tokens):
        return tuple(tokens[color] for color in TOKEN_COLORS)

    _token_counts = _micro_token_counts
else:
    from operator import itemgetter

    _token_counts = itemgetter(*TOKEN_COLORS)


class RuleError(ValueError):
    pass


def normalize_player_names(names):
    if not isinstance(names, (list, tuple)) or len(names) != 2:
        raise RuleError("请提供两位玩家的名称。")
    result = []
    for name in names:
        if not isinstance(name, str):
            raise RuleError("请提供两位玩家的名称。")
        start, end = 0, len(name)
        while start < end and name[start] in _NAME_WHITESPACE:
            start += 1
        while end > start and name[end - 1] in _NAME_WHITESPACE:
            end -= 1
        name = name[start:end]
        if not 1 <= len(name) <= 20:
            raise RuleError("玩家名称须为 1 至 20 个字符。")
        for char in name:
            code = ord(char)
            if code < 32 or 127 <= code <= 159 or 0xD800 <= code <= 0xDFFF or code in (0x2028, 0x2029):
                raise RuleError("玩家名称中包含无效字符。")
        result.append(name)
    return result


def token_vector_code(counts):
    # Three bits per color distinguish both legal holdings (0..5) and
    # take/return deltas (-3..2). Subtracting two hand codes gives the delta.
    return sum(n << (3 * i) for i, n in enumerate(counts))


def new_game(names=DEFAULT_NAMES, seed=None, revision=1):
    names = normalize_player_names(names)
    rng = make_rng(seed)
    decks, market = {}, {}
    for level in (1, 2, 3):
        deck = [card_id for card_id, card in CARDS.items() if card["level"] == level]
        rng.shuffle(deck)
        market[str(level)] = [deck.pop() for _ in range(4)]
        decks[str(level)] = deck
    game = {
        "id": uuid4().hex,
        "revision": revision,
        "players": [
            {
                "id": index,
                "name": name,
                "tokens": empty_tokens(),
                "cards": [],
                "reserved": [],
                "public_reserved": [],
                "nobles": [],
                "turns": 0,
            }
            for index, name in enumerate(names)
        ],
        "bank": dict(dict.fromkeys(COLORS, 4), gold=5),
        "decks": decks,
        "market": market,
        "nobles": rng.sample(list(NOBLES), 3),
        "current_player": 0,
        "turn": 1,
        "phase": "action",
        "final_round": False,
        "winners": [],
        "take_history": [],
        "log": [],
    }
    _log(game, f"对局开始，{names[0]}先手。", with_player=False)
    return game


@lru_cache(maxsize=8192)
def _card_totals(cards):
    """Cache immutable totals, never a mutable player or result dictionary."""
    owned = [0] * len(COLORS)
    points = 0
    for card_id in cards:
        owned[_CARD_BONUSES[card_id]] += 1
        points += CARDS[card_id]["points"]
    return tuple(owned), points


def bonuses(player):
    return dict(zip(COLORS, _card_totals(tuple(player["cards"]))[0], strict=True))


def score(player):
    return _card_totals(tuple(player["cards"]))[1] + NOBLE_POINTS * len(player["nobles"])


@lru_cache(maxsize=2048)
def _discounted_cost(owned, card_id):
    return tuple(max(0, cost - owned[i]) for i, cost in enumerate(_CARD_COSTS[card_id]))


def price(player, card_id):
    owned = _card_totals(tuple(player["cards"]))[0]
    costs = _discounted_cost(owned, card_id)
    return {color: costs[i] for i, color in enumerate(COLORS)}


def default_payment(player, card_id):
    owned = _card_totals(tuple(player["cards"]))[0]
    return _payment_for_cost(_token_counts(player["tokens"]), _discounted_cost(owned, card_id)).copy()


@lru_cache(maxsize=4096)
def _payment_for_cost(held, cost):
    payment = {color: min(cost[i], held[i]) for i, color in enumerate(COLORS)}
    payment["gold"] = sum(cost) - sum(payment.values())
    return payment


def affordable(player, card_id):
    owned = _card_totals(tuple(player["cards"]))[0]
    return (
        sum(
            max(0, cost - owned[i] - player["tokens"][color])
            for i, (color, cost) in enumerate(zip(COLORS, _CARD_COSTS[card_id], strict=True))
        )
        <= player["tokens"]["gold"]
    )


@lru_cache(maxsize=4096)
def _eligible_noble_ids(owned, nobles):
    return tuple(n for n in nobles if all(owned[i] >= NOBLES[n]["requirements"][c] for i, c in enumerate(COLORS)))


def eligible_nobles(game):
    owned = _card_totals(tuple(game["players"][game["current_player"]]["cards"]))[0]
    return list(_eligible_noble_ids(owned, tuple(game["nobles"])))


@lru_cache(maxsize=4096)
def _legal_take_counts(bank):
    available = [i for i, count in enumerate(bank) if count > 0]
    selections = combinations(available, min(3, len(available))) if available else ()
    takes = [tuple(int(i in selection) for i in range(len(COLORS))) for selection in selections]
    takes.extend(
        tuple(2 * int(i == selected) for i in range(len(COLORS))) for selected, count in enumerate(bank) if count >= 4
    )
    return tuple(takes)


def legal_takes(bank):
    """Take one from each of up to three available colors, or a legal pair.

    Gold is excluded. When only two/one ordinary colors remain, their two/one
    single tokens are still a complete action; no third color is required.
    """
    return [
        {color: count for color, count in zip(COLORS, counts, strict=True) if count}
        for counts in _legal_take_counts(tuple(bank[color] for color in COLORS))
    ]


def _market_cards(game):
    for level in ("1", "2", "3"):
        yield from game["market"][level]


def _buyable_cards(game, player, candidates=None):
    owned = _card_totals(tuple(player["cards"]))[0]
    resources = tuple(owned[i] + player["tokens"][color] for i, color in enumerate(COLORS))
    gold = player["tokens"]["gold"]
    for source in (_market_cards(game), player["reserved"]):
        for card in source:
            if (candidates is None or card in candidates) and _can_pay(_CARD_COSTS[card], resources, gold):
                yield card


def _can_pay(costs, resources, gold):
    for i, cost in enumerate(costs):
        available = resources[i]
        if cost > available:
            gold -= cost - available
            if gold < 0:
                return False
    return True


def _reservable_cards(game, player, kind):
    if len(player["reserved"]) < 3:
        if kind == "reserve":
            yield from _market_cards(game)
        else:
            for level in ("1", "2", "3"):
                if game["decks"][level]:
                    yield int(level)


def _can_pass(game, player):
    return (
        game["phase"] == "action"
        and not any(game["bank"][color] for color in COLORS)
        and next(_reservable_cards(game, player, "reserve"), None) is None
        and next(_reservable_cards(game, player, "reserve_deck"), None) is None
        and next(_buyable_cards(game, player), None) is None
    )


def legal_actions(game):
    result = {"take": [], "buy": [], "reserve": [], "reserve_deck": [], "pass": False}
    if game["phase"] != "action":
        return result
    player = game["players"][game["current_player"]]
    result["take"] = legal_takes(game["bank"])
    result["buy"] = list(_buyable_cards(game, player))
    result["reserve"] = list(_reservable_cards(game, player, "reserve"))
    result["reserve_deck"] = list(_reservable_cards(game, player, "reserve_deck"))
    result["pass"] = not any(result[key] for key in ("take", "buy", "reserve", "reserve_deck"))
    return result


def _token_text(tokens, *, gold_name="黄金"):
    return "、".join(
        f"{gold_name if color == 'gold' else COLOR_NAMES[color]} x{tokens[color]}"
        for color in TOKEN_COLORS
        if tokens.get(color)
    )


def _card_face(card):
    return f"{card['level']} 级{COLOR_NAMES[card['bonus']]}卡牌，{card['points']} 点声望"


def card_description(card):
    cost = _token_text(card["cost"]) or "0 枚宝石"
    return f"{card['id']}（{_card_face(card)}，费用：{cost}）"


def describe_action(move, *, gold=False):
    kind = move["action"]
    cid = move.get("card_id")
    if kind in ("buy", "reserve") and cid is not None:
        card = CARDS[cid]
        if kind == "buy":
            color, points = COLOR_NAMES[card["bonus"]], card["points"]
            paid = _token_text(move.get("payment") or {}) or "0 枚宝石"
            face = _card_face(card)
            return f"购买 {cid}（{face}，支付：{paid}）；获得 1 张{color}卡牌和 {points} 点声望"
        detail = f"预留 {card_description(card)}"
    elif kind == "reserve":
        detail = f"从 {move['level']} 级牌堆盲抽并预留一张卡牌"
    elif kind in ("take", "return_tokens"):
        verb = "拿取" if kind == "take" else "归还"
        tokens = _token_text(move["tokens"], gold_name="金币" if kind == "return_tokens" else "黄金")
        detail = f"{verb} {tokens}"
    elif kind == "choose_noble":
        return f"选择贵族 {move['noble_id']} 来访"
    else:
        return "跳过回合"
    if kind == "reserve" and gold:
        detail += "，获得黄金 ×1"
    returned = move.get("return_tokens") or next(
        (step["tokens"] for step in move.get("followups", ()) if step["action"] == "return_tokens"), None
    )
    returned_text = _token_text(returned, gold_name="金币") if returned else ""
    if returned_text:
        detail += f"，归还 {returned_text}"
    return detail


def _log(game, message, *, with_player=True):
    player_id = game["current_player"] if with_player else None
    game["log"].append({"turn": game["turn"], "player_id": player_id, "message": message})


def _token_map(values):
    if not isinstance(values, dict) or not values or any(c not in TOKEN_COLORS for c in values):
        raise RuleError("请提供正确的宝石颜色和数量。")
    if any(type(n) is not int or n < 0 for n in values.values()):
        raise RuleError("宝石数量必须是非负整数。")
    return {c: values.get(c, 0) for c in TOKEN_COLORS}


def _combined_return(game, values):
    """Validate and return excess coins after a take or a reservation."""
    returned = empty_tokens() if isinstance(values, dict) and not values else _token_map(values)
    player = game["players"][game["current_player"]]
    excess = max(0, sum(player["tokens"].values()) - 10)
    if sum(returned.values()) != excess:
        raise RuleError("合并行动时，归还数量必须恰好等于超出 10 枚的数量。")
    if any(returned[c] > player["tokens"][c] for c in TOKEN_COLORS):
        raise RuleError("不能归还行动后仍未持有的宝石。")
    for c in TOKEN_COLORS:
        player["tokens"][c] -= returned[c]
        game["bank"][c] += returned[c]
    return returned


def _remove_card(game, card_id, allow_reserved=False):
    player = game["players"][game["current_player"]]
    if allow_reserved and card_id in player["reserved"]:
        player["reserved"].remove(card_id)
        if card_id in player.get("public_reserved", []):
            player["public_reserved"].remove(card_id)
        return
    for level, row in game["market"].items():
        if card_id in row:
            slot = row.index(card_id)
            if game["decks"][level]:
                row[slot] = game["decks"][level].pop()
            else:
                row.pop(slot)
            return
    raise RuleError("这张卡牌已不在公共市场或你的预留手牌中。")


def _claim_noble(game, noble_id, record_log=True):
    player = game["players"][game["current_player"]]
    game["nobles"].remove(noble_id)
    player["nobles"].append(noble_id)
    if record_log:
        _log(game, f"{NOBLES[noble_id]['name']} 来访，获得 3 点声望")


def result_message(game):
    winners = "、".join(game["players"][i]["name"] for i in game["winners"])
    return f"对局结束：{winners}获胜" if winners else "对局结束"


def _finish_turn(game, record_log=True):
    player = game["players"][game["current_player"]]
    player["turns"] += 1
    if score(player) >= TARGET_SCORE:
        game["final_round"] = True
    if game["final_round"] and game["current_player"] == 1:
        ranking = [(score(p), -len(p["cards"])) for p in game["players"]]
        game["winners"] = [i for i, rank in enumerate(ranking) if rank == max(ranking)]
        game["phase"] = "finished"
        if record_log:
            _log(game, result_message(game), with_player=False)
    else:
        game["current_player"] = 1 - game["current_player"]
        game["turn"] += 1
        game["phase"] = "action"


def _resolve_turn(game, record_log=True):
    player = game["players"][game["current_player"]]
    if sum(player["tokens"].values()) > 10:
        game["phase"] = "return_tokens"
        return
    eligible = eligible_nobles(game)
    if len(eligible) > 1:
        game["phase"] = "choose_noble"
        return
    if eligible:
        _claim_noble(game, eligible[0], record_log)
    _finish_turn(game, record_log)


def _simulation_copy(original, action=None):
    """Copy the components touched by a simulated action.

    Search never consumes earlier log entries. Real actions retain the full
    deepcopy path; both paths execute exactly the same validation and rules.
    """
    actor = original["current_player"]
    players = original["players"].copy()
    player = players[actor]
    changed = dict(player, tokens=player["tokens"].copy(), nobles=player["nobles"].copy())
    players[actor] = changed
    game = original.copy()
    game.update(
        players=players,
        bank=original["bank"].copy(),
        nobles=original["nobles"].copy(),
        log=[],
    )
    if action is None:
        return game
    kind = action.get("action")
    if kind in ("buy", "reserve"):
        cid = action.get("card_id")
        reserved = kind == "buy" and cid in player["reserved"]
        if kind == "buy":
            changed["cards"] = player["cards"].copy()
        if reserved or kind == "reserve":
            changed["reserved"] = player["reserved"].copy()
            changed["public_reserved"] = player.get("public_reserved", []).copy()
        if not reserved:
            level = (
                next((tier for tier, row in original["market"].items() if cid in row), None)
                if cid is not None
                else str(action.get("level"))
            )
            if level in original["decks"]:
                if cid is not None:
                    game["market"] = dict(original["market"])
                    game["market"][level] = original["market"][level].copy()
                if original["decks"][level]:
                    game["decks"] = dict(original["decks"])
                    game["decks"][level] = original["decks"][level].copy()
    return game


def _take_history(before, after, kind):
    """Keep turn starts only while exchanges can restore the same position."""
    if after["phase"] not in ("action", "return_tokens") or before["nobles"] != after["nobles"]:
        return []
    history = after["take_history"]
    if kind == "return_tokens" and "_pending_take" in before:
        return history
    if kind != "take":
        return []
    actor = before["current_player"]
    players = before["players"]
    held = _token_counts(players[actor]["tokens"])
    if sum(held) != 10:
        return []
    other = _token_counts(players[1 - actor]["tokens"])
    # Cards and nobles are unchanged, and the two hands determine the bank.
    position = [actor, token_vector_code(held), token_vector_code(other)]
    return history + [position] if history.count(position) < 2 else history


def _advance_generated_take(original, taken, returned):
    """Only for complete, already legal take rows emitted by indexed_moves."""
    game = _simulation_copy(original)
    held = game["players"][game["current_player"]]["tokens"]
    bank = game["bank"]
    for color, count in taken.items():
        held[color] += count
        bank[color] -= count
    if returned is not None:
        for color, count in returned.items():
            held[color] -= count
            bank[color] += count
    _resolve_turn(game, False)
    return _finish_action(original, game, "take", taken == returned)


def apply_action(original, action, *, simulate=False, record_log=True):
    """Return a validated new state, optionally omitting simulated log text.

    Both simulation modes use the real rules. The AI alone requests no logs;
    normal play and replay still record every operation and payment.
    """
    game = _simulation_copy(original, action) if simulate else deepcopy(original)
    if game["phase"] == "finished":
        raise RuleError("对局已经结束，请开始新对局。")
    if action.get("player_id") != game["current_player"]:
        raise RuleError("还没轮到这位玩家。")
    player = game["players"][game["current_player"]]
    kind = action.get("action")
    idle_take = False
    if action.get("return_tokens") is not None and kind not in ("take", "reserve"):
        raise RuleError("只有拿取和预留行动可以同时指定归还宝石。")
    if game["phase"] == "return_tokens":
        if kind != "return_tokens":
            raise RuleError("请先归还超出 10 枚上限的宝石。")
        returned = _token_map(action.get("tokens"))
        if sum(returned.values()) != sum(player["tokens"].values()) - 10:
            raise RuleError("归还数量必须恰好等于超出的宝石数量。")
        if any(returned[c] > player["tokens"][c] for c in TOKEN_COLORS):
            raise RuleError("不能归还你没有的宝石。")
        for c in TOKEN_COLORS:
            player["tokens"][c] -= returned[c]
            game["bank"][c] += returned[c]
        idle_take = game.pop("_pending_take", None) == returned
        if record_log:
            _log(game, describe_action(dict(action, tokens=returned)))
        _resolve_turn(game, record_log)
    elif game["phase"] == "choose_noble":
        if kind != "choose_noble" or action.get("noble_id") not in eligible_nobles(game):
            raise RuleError("请选择一位满足来访条件的贵族。")
        _claim_noble(game, action["noble_id"], record_log)
        _finish_turn(game, record_log)
    elif kind == "take":
        taken = _token_map(action.get("tokens"))
        nonzero = {c: n for c, n in taken.items() if n}
        if (
            game["phase"] != "action"
            or taken["gold"]
            or tuple(taken[c] for c in COLORS) not in _legal_take_counts(tuple(game["bank"][c] for c in COLORS))
        ):
            raise RuleError(
                "异色拿取时：至少三种普通颜色可取三枚；只剩两种时各取一枚，共两枚；只剩一种时可取一枚。同色两枚仍要求该色库存至少四枚，黄金不能直接拿取。"
            )
        for c in TOKEN_COLORS:
            player["tokens"][c] += taken[c]
            game["bank"][c] -= taken[c]
        returned = action.get("return_tokens")
        if returned is not None:
            returned = _combined_return(game, returned)
            idle_take = taken == returned
        if record_log:
            _log(game, describe_action(dict(action, tokens=nonzero, return_tokens=returned)))
        _resolve_turn(game, record_log)
        if game["phase"] == "return_tokens":
            game["_pending_take"] = taken
    elif kind == "reserve":
        if len(player["reserved"]) >= 3:
            raise RuleError("最多只能预留三张卡牌。")
        card_id, level = action.get("card_id"), action.get("level")
        if card_id is not None and level is not None:
            raise RuleError("请选择公开卡牌或盲抽牌堆中的一种。")
        if card_id is not None:
            _remove_card(game, card_id)
        elif type(level) is int and str(level) in game["decks"] and game["decks"][str(level)]:
            card_id = game["decks"][str(level)].pop()
        else:
            raise RuleError("请选择公开卡牌或尚未耗尽的牌堆。")
        player["reserved"].append(card_id)
        if level is None:
            player.setdefault("public_reserved", []).append(card_id)
        gold = int(game["bank"]["gold"] > 0)
        game["bank"]["gold"] -= gold
        player["tokens"]["gold"] += gold
        returned = action.get("return_tokens")
        if returned is not None:
            returned = _combined_return(game, returned)
        if record_log:
            _log(game, describe_action(dict(action, return_tokens=returned), gold=bool(gold)))
        _resolve_turn(game, record_log)
    elif kind == "buy":
        card_id = action.get("card_id")
        if card_id not in player["reserved"] and not any(card_id in row for row in game["market"].values()):
            raise RuleError("请选择公共市场或自己预留的卡牌。")
        cost = _discounted_cost(_card_totals(tuple(player["cards"]))[0], card_id)
        if action.get("payment") is None:
            payment = _payment_for_cost(_token_counts(player["tokens"]), cost)
            if payment["gold"] > player["tokens"]["gold"]:
                raise RuleError("你持有的宝石不足以支付。")
        else:
            payment = _token_map(action["payment"])
            if any(payment[c] > player["tokens"][c] for c in TOKEN_COLORS):
                raise RuleError("你持有的宝石不足以支付。")
            if any(payment[c] > cost[i] for i, c in enumerate(COLORS)) or sum(payment.values()) != sum(cost):
                raise RuleError("支付数量与折扣后的费用不符。黄金可替代任意颜色。")
        _remove_card(game, card_id, allow_reserved=True)
        for c in TOKEN_COLORS:
            player["tokens"][c] -= payment[c]
            game["bank"][c] += payment[c]
        player["cards"].append(card_id)
        if record_log:
            _log(game, describe_action(dict(action, payment=payment)))
        _resolve_turn(game, record_log)
    elif kind == "pass" and _can_pass(game, player):
        if record_log:
            _log(game, "没有可执行的行动，跳过本回合")
        _resolve_turn(game, record_log)
    else:
        raise RuleError("当前不能执行这项操作。")
    return _finish_action(original, game, kind, idle_take)


def _finish_action(original, game, kind, idle_take):
    # Count completed turns only. A reservation or a noble visit still makes progress.
    if idle_take and game["phase"] == "action" and game["nobles"] == original["nobles"]:
        game["idle_takes"] = original.get("idle_takes", 0) + 1
    elif "_pending_take" not in game:
        game.pop("idle_takes", None)
    # Sampled search boards omit this field. Arena and self-play use real
    # boards even when they advance through the log-free simulation path.
    if "take_history" in original:
        game["take_history"] = _take_history(original, game, kind)
    game["revision"] += 1
    return game


def snapshot(game, viewer=None):
    """Hide draw order and the other player's reserved cards."""
    viewer = game["current_player"] if viewer is None else viewer
    perspective = game["players"][viewer]

    def card_info(card_id):
        card = CARDS[card_id]
        return dict(deepcopy(card), description=card_description(card))

    def card_view(card_id):
        return dict(
            card_info(card_id),
            discounted_cost=price(perspective, card_id),
            affordable=affordable(perspective, card_id),
            suggested_payment=default_payment(perspective, card_id),
        )

    players = []
    for player in game["players"]:
        public = player.get("public_reserved", [])
        reserved = [
            card_view(c) if viewer == player["id"] or c in public else {"hidden": True, "level": CARDS[c]["level"]}
            for c in player["reserved"]
        ]
        players.append(
            {
                "id": player["id"],
                "name": player["name"],
                "tokens": deepcopy(player["tokens"]),
                "turns": player["turns"],
                "score": score(player),
                "bonuses": bonuses(player),
                "card_count": len(player["cards"]),
                "cards": [card_info(c) for c in player["cards"]],
                "reserved": reserved,
                "public_reserved": [card_info(c) for c in public],
                "nobles": [deepcopy(NOBLES[n]) for n in player["nobles"]],
            }
        )
    return {
        "id": game["id"],
        "revision": game["revision"],
        "bank": deepcopy(game["bank"]),
        "current_player": game["current_player"],
        "turn": game["turn"],
        "phase": game["phase"],
        "idle_takes": game.get("idle_takes", 0),
        "take_history": deepcopy(game.get("take_history", [])),
        "final_round": game["final_round"],
        "winners": deepcopy(game["winners"]),
        "log": deepcopy(game["log"]),
        "round": (game["turn"] + 1) // 2,
        "viewer": viewer,
        "players": players,
        "market": {level: [card_view(c) for c in row] for level, row in game["market"].items()},
        "deck_counts": {level: len(deck) for level, deck in game["decks"].items()},
        "nobles": [deepcopy(NOBLES[n]) for n in game["nobles"]],
        "eligible_nobles": eligible_nobles(game) if game["phase"] != "finished" else [],
        "tokens_to_return": max(0, sum(game["players"][game["current_player"]]["tokens"].values()) - 10),
        "legal_actions": legal_actions(game)
        if viewer == game["current_player"]
        else {"take": [], "buy": [], "reserve": [], "reserve_deck": [], "pass": False},
    }
