"""Explain a completed turn using public facts, without inspecting either blind hand."""

from gemulator.catalog import CARDS, COLOR_NAMES, COLORS, NOBLES, TOKEN_COLORS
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


def _best_cards(ranks):
    """Keep every card tied on the actual criteria, with a stable presentation order."""
    best = min(ranks.values())
    return sorted(cid for cid, rank in ranks.items() if rank == best)


def _cards(ids):
    return " / ".join(card_description(CARDS[cid]) for cid in ids)


def _explain_cards(ids, suffix):
    # Only share a statement across cards for which it is true. Use an explicit
    # group order since MicroPython dictionaries need not preserve insertion.
    groups = {}
    for cid in ids:
        groups.setdefault(suffix(cid), []).append(cid)
    ordered = sorted(groups, key=lambda text: groups[text][0])
    return " / ".join(_cards(groups[text]) + text for text in ordered)


def _visit_text(gain, visits):
    if not visits:
        return ""
    noble = "或".join(NOBLES[nid]["name"] for nid in visits)
    return f"，加上{noble} 来访的 {NOBLE_POINTS} 点，共 {gain} 点声望"


def _public_purchases(hand, market, nobles):
    return [_gain(hand, cid, nobles) for cid in market + hand["public"] if affordable(hand, cid)]


def _denial(rival, cid, market, remaining, nobles, new_nobles):
    if cid not in market or not affordable(rival, cid):
        return None
    gain, visits = _gain(rival, cid, nobles)
    text = f"对手原本买得起 {card_description(CARDS[cid])}" + _visit_text(gain, visits)
    if score(rival) < TARGET_SCORE <= score(rival) + gain:
        text += f"，足以达到 {score(rival) + gain} 点声望"
    if not gain:
        return text + "，现已无法从市场取得这张牌"
    # The replacement is now public. Include it when testing whether a threat remains.
    replies = _public_purchases(rival, remaining, new_nobles)
    maximum = max([points for points, _ in replies] or [0])
    lost = [
        NOBLES[nid]["name"]
        for nid in visits
        if nid in new_nobles and _missing(bonuses(rival), nid) and not any(nid in eligible for _, eligible in replies)
    ]
    if lost:
        text += "，现有可购明牌均无法引来" + "、".join(lost)
    if maximum >= gain:
        return text + f"，仍有明牌可得 {maximum} 点"
    return text + f"，目前单次购买明牌最多得 {maximum} 点"


def _opportunity(old, new, rival, cards, nobles):
    improved = {}
    for cid in cards:
        was, now = _shortfall(old, cid), _shortfall(new, cid)
        if now < was:
            improved[cid] = now, -_gain(new, cid, nobles)[0]
    if not improved:
        return None
    targets = _best_cards(improved)
    now = improved[targets[0]][0]
    if now:
        return "购买 " + _explain_cards(
            targets, lambda cid: f" 的缺口从 {_shortfall(old, cid)} 枚降至 {now} 枚（已计黄金）"
        )

    def details(cid):
        gain, visits = _gain(new, cid, nobles)
        text = _visit_text(gain, visits)
        if score(new) < TARGET_SCORE <= score(new) + gain:
            text += f"，按当前牌面可达到 {score(new) + gain} 点声望"
        if cid in new["public"]:
            return text + "，已在自己的预留区"
        if affordable(rival, cid):
            return text + "，对手也买得起，能先买走"
        if rival["slots"] < 3:
            return text + "，对手仍可先预留"
        return text

    return "现已买得起 " + _explain_cards(targets, details)


def _noble_progress(new, rival, nobles, color, cards):
    owned, other = bonuses(new), bonuses(rival)
    race = []
    for nid in nobles:
        if owned[color] <= NOBLES[nid]["requirements"][color]:
            missing = _missing(owned, nid)
            race.append((sum(missing.values()), nid, missing))
    if not race:
        return None
    gap = min(item[0] for item in race)
    closest = sorted((nid, missing) for distance, nid, missing in race if distance == gap)
    if not gap:
        names = "、".join(NOBLES[nid]["name"] for nid, _ in closest)
        return f"也已满足{names}的条件，本回合只能接待一位贵族"
    details = []
    for nid, missing in closest:
        name = NOBLES[nid]["name"]
        need = "、".join(f"{COLOR_NAMES[c]}卡牌 x{n}" for c, n in missing.items())
        theirs = sum(_missing(other, nid).values())
        details.append(f"{name} 的卡牌缺口从 {gap + 1} 张降至 {gap} 张，还需 {need}，对手还差 {theirs} 张")
    text = "，".join(details)
    if gap == 1:
        needed = {c for _, missing in closest for c in missing}
        targets = sorted(cid for cid in cards if CARDS[cid]["bonus"] in needed and affordable(new, cid))
        if targets:
            suffix = "对应贵族的需求" if len(closest) > 1 else ""
            return text + f"，当前可购买 {_cards(targets)} 补足{suffix}"
    return text


def _discount(old, new, color, cards):
    previous = bonuses(old)[color]
    cheaper = [cid for cid in cards if CARDS[cid]["cost"][color] > previous]
    if not cheaper:
        return None
    targets = _best_cards({cid: (_shortfall(new, cid), -CARDS[cid]["points"]) for cid in cheaper})

    def savings(cid):
        cost = sum(price(new, cid).values())
        return f" 的实际费用从 {cost + 1} 枚降至 {cost} 枚"

    return f"新购的{COLOR_NAMES[color]}卡牌让 {len(cheaper)} 张明牌各少付 1 枚，" + _explain_cards(targets, savings)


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
    blocked = {
        cid: -_gain(rival, cid, nobles)[0]
        for cid in cards
        if not affordable(rival, cid) and _one_take(rival, cid, old_takes) and not _one_take(rival, cid, new_takes)
    }
    targets = _best_cards(blocked) if blocked else []
    if targets:
        needs = [price(rival, target) for target in targets]
        depleted = [c for c in depleted if any(need[c] > rival["tokens"][c] for need in needs)] or depleted
    changes = []
    for color, name in COLOR_NAMES.items():
        if color in depleted:
            limit = "无库存" if not bank[color] else "不能再双取"
            changes.append(f"{name} {original[color]}→{bank[color]} 枚（{limit}）")
    text = "、".join(changes)
    if targets:
        text += f"，对手原可一次拿齐 {_cards(targets)} 的缺币，现在一次普通拿币无法补齐"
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


def _return_tradeoff(hand, returned, cards, nobles):
    """Compare one legal substitution at a time, keeping the rest of the return unchanged."""
    held = hand["tokens"]
    alternatives = []
    for paid in TOKEN_COLORS:
        if not returned.get(paid):
            continue
        for kept in TOKEN_COLORS:
            if paid == kept or not held[kept]:
                continue
            tokens = held.copy()
            tokens[paid] += 1
            tokens[kept] -= 1
            alternatives.append((paid, kept, dict(hand, tokens=tokens)))

    # Prefer an immediate purchase, then the most valuable card at the same distance.
    options = sorted((_shortfall(hand, cid), -_gain(hand, cid, nobles)[0], cid) for cid in cards)
    swaps = {}
    best = None
    for gap, points, cid in options:
        if best is not None and (gap, points) != best:
            break
        for paid, kept, other in alternatives:
            other_gap = _shortfall(other, cid)
            if other_gap <= gap:
                continue
            best = gap, points
            swap = f"若将归还的 1 枚{COLOR_NAMES[paid]}换成 1 枚{COLOR_NAMES[kept]}"
            swaps[cid] = (f" 还差 {gap} 枚" if gap else "") + f"，{swap}，则需再补 {other_gap} 枚"
            break
    if best is not None:
        prefix = "归还后购买 " if best[0] else "归还后仍能购买 "
        targets = sorted(swaps)
        return prefix + _explain_cards(targets, lambda cid: swaps[cid]), targets

    if options:
        gap, points, _ = options[0]
        targets = [c for distance, value, c in options if (distance, value) == (gap, points)]
        if not gap:
            count = sum(distance == 0 for distance, _, _ in options)
            if count == len(targets):
                return f"归还后仍能购买 {_cards(targets)}", targets
            return f"归还后仍有 {count} 张明牌可供购买，单次购买声望最高的是 {_cards(targets)}", targets
        return f"归还后距离买得起 {_cards(targets)} 还差 {gap} 枚（已计黄金）", targets
    return f"归还后手中保留 {held['gold']} 枚黄金", ()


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
    nobles = sorted(after["nobles"])
    effects = []

    def add(label, text):
        if text:
            effects.append(f"{label} · {text}")

    if stats and stats.get("forced_win"):
        depth = stats.get("checkmate_depth") or 1
        add("必胜", f"含本手在内，已证明本方可在 {depth} 手内获胜")
    if after["phase"] != "action" or after["final_round"]:
        return effects
    returned = action.get("tokens") if kind == "return_tokens" else action.get("return_tokens")
    if returned and any(returned.values()):
        if kind == "take" and old["tokens"] == new["tokens"]:
            add("退币取舍", "拿取的宝石已全部原样归还，手中宝石和库存均未改变")
        else:
            # A market refill is visible for the return decision, but not for the reservation.
            detail, targets = _return_tradeoff(new, returned, remaining + new["public"], nobles)
            add("退币取舍", detail)
            ours = [cid for cid in ours if cid not in targets]
    add("防守", _denial(rival, target, market, remaining, sorted(before["nobles"]), nobles))
    if kind == "buy":
        if old["slots"] == 3 and new["slots"] == 2:
            add("恢复预留", "买下预留牌后，预留从 3 张减至 2 张，下一回合可再预留 1 张市场牌或盲抽")
        add("支付", _payment(old, new, rival, action, theirs, nobles, after["bank"]))
    add("进攻", _opportunity(old, new, rival, ours, nobles))
    if kind == "buy":
        color = CARDS[target]["bonus"]
        add("贵族", _noble_progress(new, rival, nobles, color, ours))
        add("发展", _discount(old, new, color, ours))
    if kind == "take":
        add("控币", _supply(rival, theirs, nobles, before["bank"], after["bank"]))
    return effects[:3]
