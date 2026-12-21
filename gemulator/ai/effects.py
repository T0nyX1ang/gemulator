"""Explain a completed turn using public facts, without inspecting either blind hand."""

from gemulator.catalog import CARDS, COLOR_NAMES, COLORS, NOBLES
from gemulator.engine import (
    NOBLE_POINTS,
    TARGET_SCORE,
    affordable,
    bonuses,
    card_description,
    default_payment,
    legal_takes,
    price,
    score,
)


def _hand(player):
    # Never pass private card IDs or the deck to the tactical comparisons.
    return {
        "cards": player["cards"],
        "tokens": player["tokens"],
        "nobles": player["nobles"],
        "public": player["public_reserved"],
        "slots": len(player["reserved"]),
    }


def _shortfall(hand, cid):
    return max(0, default_payment(hand, cid)["gold"] - hand["tokens"]["gold"])


def _missing(owned, nid):
    return {c: n - owned[c] for c, n in NOBLES[nid]["requirements"].items() if n > owned[c]}


def _gain(hand, cid, nobles):
    """A purchase can earn at most one visit, even if several nobles qualify."""
    card = CARDS[cid]
    owned = bonuses(hand)
    owned[card["bonus"]] += 1
    visits = [nid for nid in nobles if not _missing(owned, nid)]
    return card["points"] + (NOBLE_POINTS if visits else 0), visits


def _purchase_description(cid, gain, visits):
    card = card_description(CARDS[cid])
    if not visits:
        return card
    noble = NOBLES[visits[0]]["name"]
    return f"{card}，加上{noble} 来访的 {NOBLE_POINTS} 点，共 {gain} 点声望"


def _public_purchases(hand, market, nobles):
    return [_gain(hand, cid, nobles) for cid in market + hand["public"] if affordable(hand, cid)]


def _denial(rival, cid, market, remaining, nobles, new_nobles):
    if cid not in market or not affordable(rival, cid):
        return None
    gain, visits = _gain(rival, cid, nobles)
    text = f"对手原本买得起 {_purchase_description(cid, gain, visits)}"
    if score(rival) < TARGET_SCORE <= score(rival) + gain:
        text += f"，足以达到 {score(rival) + gain} 点声望"
    if not gain:
        return text + "，现已无法从市场取得这张牌"
    # The replacement is now public. Include it when testing whether a threat remains.
    replies = _public_purchases(rival, remaining, new_nobles)
    maximum = max([points for points, _ in replies] or [0])
    if visits and _missing(bonuses(rival), visits[0]):
        nid = visits[0]
        if nid in new_nobles and not any(nid in eligible for _, eligible in replies):
            text += f"，现有可购明牌均无法引来{NOBLES[nid]['name']}"
    if maximum >= gain:
        return text + f"，仍有明牌可得 {maximum} 点"
    return text + f"，目前单次购买明牌最多得 {maximum} 点"


def _opportunity(old, new, rival, cards, nobles):
    improved = []
    for cid in cards:
        was, now = _shortfall(old, cid), _shortfall(new, cid)
        if now < was:
            gain, visits = _gain(new, cid, nobles)
            improved.append((now, gain, cid, was, visits))
    if not improved:
        return None
    now, gain, cid, was, visits = min(improved, key=lambda item: (item[0], -item[1], item[2]))
    if now:
        return f"购买 {card_description(CARDS[cid])} 的缺口从 {was} 枚降至 {now} 枚（已计黄金）"
    text = f"现已买得起 {_purchase_description(cid, gain, visits)}"
    if score(new) < TARGET_SCORE <= score(new) + gain:
        text += f"，按当前牌面可达到 {score(new) + gain} 点声望"
    if cid in new["public"]:
        return text + "，此牌已在自己的预留区"
    if affordable(rival, cid):
        text += "，对手也买得起，能先买走"
    elif rival["slots"] < 3:
        text += "，对手仍可先预留"
    return text


def _noble_progress(new, rival, nobles, color, cards):
    owned, other = bonuses(new), bonuses(rival)
    race = []
    for nid in nobles:
        if owned[color] <= NOBLES[nid]["requirements"][color]:
            missing = _missing(owned, nid)
            race.append((sum(missing.values()), nid, missing))
    if not race:
        return None
    gap, nid, missing = min(race)
    name = NOBLES[nid]["name"]
    if not gap:
        return f"也已满足{name}的条件，本回合只能接待一位贵族"
    need = "、".join(f"{COLOR_NAMES[c]}卡牌 x{n}" for c, n in missing.items())
    theirs = sum(_missing(other, nid).values())
    text = f"{name} 的卡牌缺口从 {gap + 1} 张降至 {gap} 张，还需 {need}，对手还差 {theirs} 张"
    if gap == 1:
        for cid in cards:
            if CARDS[cid]["bonus"] in missing and affordable(new, cid):
                return text + f"，当前可购买 {card_description(CARDS[cid])} 补足"
    return text


def _discount(old, new, color, cards):
    previous = bonuses(old)[color]
    cheaper = [cid for cid in cards if CARDS[cid]["cost"][color] > previous]
    if not cheaper:
        return None
    cid = min(cheaper, key=lambda c: (_shortfall(new, c), -CARDS[c]["points"], c))
    count = len(cheaper)
    cost = sum(price(new, cid).values())
    return (
        f"新购的{COLOR_NAMES[color]}卡牌让 {count} 张明牌各少付 1 枚，"
        f"{card_description(CARDS[cid])} 的实际费用从 {cost + 1} 枚降至 {cost} 枚"
    )


def _one_take(hand, cid, takes):
    # If the cost fits in ten tokens, any excess can be returned without
    # discarding the tokens needed for this purchase.
    cost = price(hand, cid)
    if sum(cost.values()) > 10:
        return False
    held = hand["tokens"]
    need = {c: n - held[c] for c, n in cost.items() if n > held[c]}
    return any(sum(max(0, n - take.get(c, 0)) for c, n in need.items()) <= held["gold"] for take in takes)


def _supply(rival, cards, nobles, original, bank):
    depleted = [c for c in COLORS if original[c] > bank[c] and (bank[c] == 0 or original[c] == 4)]
    if not depleted:
        return None
    old_takes, new_takes = legal_takes(original), legal_takes(bank)
    blocked = [
        cid
        for cid in cards
        if not affordable(rival, cid) and _one_take(rival, cid, old_takes) and not _one_take(rival, cid, new_takes)
    ]
    if blocked:
        target = max(blocked, key=lambda cid: _gain(rival, cid, nobles)[0])
        need = price(rival, target)
        depleted = [c for c in depleted if need[c] > rival["tokens"][c]] or depleted
    changes = []
    for color, name in COLOR_NAMES.items():
        if color in depleted:
            limit = "无库存" if not bank[color] else "不能再双取"
            changes.append(f"{name} {original[color]}→{bank[color]} 枚（{limit}）")
    text = "、".join(changes)
    if blocked:
        text += f"，对手原可一次拿齐 {card_description(CARDS[target])} 的缺币，现在一次普通拿币无法补齐"
    return text


def _payment(old, new, rival, action, cards, nobles, bank):
    default = default_payment(old, action["card_id"])
    paid = action.get("payment", default)
    kept = {c: default[c] - paid.get(c, 0) for c in COLORS if default[c] > paid.get(c, 0)}
    if not kept:
        return None
    saved = "、".join(f"{name} ×{kept[c]}" for c, name in COLOR_NAMES.items() if c in kept)
    text = f"比默认支付多用 {sum(kept.values())} 枚黄金，保留{saved}"
    otherwise = bank.copy()
    for color, count in kept.items():
        otherwise[color] += count
    control = _supply(rival, cards, nobles, otherwise, bank)
    if control:
        return text + "，" + control
    return text + f"，手中还剩 {new['tokens']['gold']} 枚黄金"


def public_effects(before, after, action, stats=None):
    """Return at most three observations. No deck, blind identities or sampled lines."""
    actor = before["current_player"]
    old, new = _hand(before["players"][actor]), _hand(after["players"][actor])
    rival = _hand(before["players"][1 - actor])
    market = [c for row in before["market"].values() for c in row]
    remaining = [c for row in after["market"].values() for c in row]
    # Don't attribute a newly flipped target to the earlier choice.
    common = [c for c in market if c in remaining]
    ours, theirs = common + new["public"], common + rival["public"]
    kind, target = action["action"], action.get("card_id")
    nobles = after["nobles"]
    effects = []

    def add(label, text):
        if text:
            effects.append(f"{label} · {text}")

    if stats and (stats.get("forced_win") or stats.get("conditional_checkmate")):
        depth = stats.get("checkmate_depth") or 1
        if stats.get("conditional_checkmate"):
            add("乐观胜势", f"忽略对手购买盲预留的应手时，含本手在内 {depth} 手内可胜，尚未完成严格证明")
        else:
            add("必胜", f"含本手在内，已证明本方可在 {depth} 手内获胜")
    gained = new["nobles"][len(old["nobles"]) :]
    if gained or score(new) > score(old):
        visit = f"{NOBLES[gained[0]]['name']} 来访，额外获得 {NOBLE_POINTS} 点，" if gained else ""
        add("得分", f"{visit}声望从 {score(old)} 升至 {score(new)}")
    if after["phase"] == "finished":
        text = f"本方 {score(new)} 点，对手 {score(rival)} 点"
        if score(new) == score(rival):
            text += f"，已购发展卡 {len(new['cards'])} 比 {len(rival['cards'])}，张数较少者胜"
        add("终局", text)
        return effects
    if after["phase"] != "action":
        return effects
    if after["final_round"]:
        gap = score(new) - score(rival)
        replies = _public_purchases(rival, remaining, nobles)
        maximum = max([points for points, _ in replies] or [0])
        text = f"对手最后一手需 {gap} 点追平，当前购买明牌最多可得 {maximum} 点"
        if maximum == gap:
            text += f"，若购牌追平，本方已购 {len(new['cards'])} 张，对手将有 {len(rival['cards']) + 1} 张"
        add("终局", text)
        return effects[:3]
    add("防守", _denial(rival, target, market, remaining, before["nobles"], nobles))
    if kind == "buy":
        add("支付", _payment(old, new, rival, action, theirs, nobles, after["bank"]))
    if kind == "reserve" and new["slots"] == 3:
        add("占槽", "预留已满 3 张，买掉一张预留牌前，无法再预留市场牌或盲抽")
    add("进攻", _opportunity(old, new, rival, ours, nobles))
    if kind == "buy":
        color = CARDS[target]["bonus"]
        add("贵族", _noble_progress(new, rival, nobles, color, ours))
        add("发展", _discount(old, new, color, ours))
    if kind == "take":
        add("控币", _supply(rival, theirs, nobles, before["bank"], after["bank"]))
    lost = [c for c in ours if c != target and affordable(old, c) and not affordable(new, c)]
    if lost:
        cid = max(lost, key=lambda c: _gain(old, c, before["nobles"])[0])
        add("代价", f"原本可购买的 {card_description(CARDS[cid])} 现在还缺 {_shortfall(new, cid)} 枚")
    elif sum(new["tokens"].values()) == 10 and kind in ("take", "reserve"):
        add("持币", "已持有 10 枚，再拿币时必须归还同等数量")
    if not effects and kind == "reserve":
        add("占槽", f"预留已占 {new['slots']} / 3 个位置，还可预留 {3 - new['slots']} 张")
    return effects[:3]
