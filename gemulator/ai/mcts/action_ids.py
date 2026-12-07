"""Stable policy indices for complete Gemulator turns."""

from gemulator.catalog import COLORS, TOKEN_COLORS
from gemulator.compat import combinations
from gemulator.engine import default_payment


def _counts(indices, size):
    counts = [0] * size
    for index in indices:
        counts[index] += 1
    return tuple(counts)


def _distributions(colors, count):
    return tuple(
        _counts((index - offset for offset, index in enumerate(indices)), colors)
        for indices in combinations(range(colors + count - 1), count)
    )


_COLORS, _TOKENS = len(COLORS), len(TOKEN_COLORS)
_NOBLE_CHOICES = 4  # No explicit choice, or one of the three initial noble slots.
_BUY_SLOTS = tuple(range(12)) + (27, 28, 29)
_BUY_SLOT = {target: slot for slot, target in enumerate(_BUY_SLOTS)}
_PAYMENTS = tuple(vector for gold in range(6) for vector in _distributions(_COLORS, gold))
_PAYMENT_ID = {bytes(vector): index for index, vector in enumerate(_PAYMENTS)}
_PAYMENT_COUNT = len(_PAYMENTS)
_RESERVE_VARIANTS = 1 + _TOKENS  # No discard, or one token of a specific color.

_PICKUPS = tuple(_counts(indices, _TOKENS) for count in range(1, 4) for indices in combinations(range(_COLORS), count))
_PICKUPS += tuple(_counts((color, color), _TOKENS) for color in range(_COLORS))
_RETURNS_BY_COUNT = tuple(_distributions(_TOKENS, count) for count in range(4))
_EXCHANGES = tuple(
    sorted(
        {
            tuple(a - b for a, b in zip(pickup, returned))
            for pickup in _PICKUPS
            for count in range(sum(pickup) + 1)
            for returned in _RETURNS_BY_COUNT[count]
        }
    )
)
_EXCHANGE_ID = {bytes(n + 3 for n in vector): index for index, vector in enumerate(_EXCHANGES)}
_RETURNS = tuple(vector for batch in _RETURNS_BY_COUNT[1:] for vector in batch)
_RETURN_ID = {bytes(vector): index for index, vector in enumerate(_RETURNS)}

_RESERVE = len(_BUY_SLOTS) * _PAYMENT_COUNT
_TAKE = _RESERVE + 15 * _RESERVE_VARIANTS
_RETURN = _TAKE + len(_EXCHANGES)
_PASS = _RETURN + len(_RETURNS)
_CHOOSE_NOBLE = (_PASS + 1) * _NOBLE_CHOICES
INDEXED_ACTIONS = _CHOOSE_NOBLE + 3
ACTION_ENCODING = "gemulator-turns-v1"
# Order of the checkpoint's noble rows, expressed in BGA IDs.
_NOBLE_ORDER = {nid: index for index, nid in enumerate(("n04", "n02", "n00", "n01", "n03", "n07", "n09", "n08", "n06", "n10"))}


def noble_slots(game, order=None):
    if order is None:
        active = list(game["nobles"]) + [n for player in game["players"] for n in player["nobles"]]
        order = sorted(active, key=_NOBLE_ORDER.__getitem__)
    return {noble: slot for slot, noble in enumerate(order)}


def action_indices(game, moves, nobles):
    """Convert legal plans to unique action IDs before the policy is evaluated."""
    player = game["players"][game["current_player"]]
    market = {
        card: 4 * level + slot for level, tier in enumerate(("1", "2", "3")) for slot, card in enumerate(game["market"][tier])
    }
    reserved = {card: 12 + slot for slot, card in enumerate(player["reserved"])}
    defaults = {}
    result = []
    for move in moves:
        kind = move["action"]
        if kind == "choose_noble":
            result.append(_CHOOSE_NOBLE + nobles[move["noble_id"]])
            continue
        explicit = next((step["noble_id"] for step in move.get("followups", ()) if step["action"] == "choose_noble"), None)
        noble = 0 if explicit is None else 1 + nobles[explicit]
        if kind == "buy":
            card = move["card_id"]
            slot = reserved[card] if card in reserved else market[card]
            variant = 0
            if "payment" in move:
                if card not in defaults:
                    defaults[card] = default_payment(player, card)
                payment = move["payment"]
                replaced = bytes(defaults[card][color] - payment.get(color, 0) for color in COLORS)
                variant = _PAYMENT_ID[replaced]
            base = slot * _PAYMENT_COUNT + variant
        elif kind == "reserve":
            slot = 11 + move["level"] if "level" in move else market[move["card_id"]]
            returned = move.get("return_tokens", {})
            variant = next((i for i, color in enumerate(TOKEN_COLORS, 1) if returned.get(color)), 0)
            base = _RESERVE + slot * _RESERVE_VARIANTS + variant
        elif kind == "take":
            taken, returned = move["tokens"], move.get("return_tokens", {})
            vector = bytes(3 + taken.get(color, 0) - returned.get(color, 0) for color in TOKEN_COLORS)
            base = _TAKE + _EXCHANGE_ID[vector]
        elif kind == "return_tokens":
            vector = bytes(move["tokens"].get(color, 0) for color in TOKEN_COLORS)
            base = _RETURN + _RETURN_ID[vector]
        elif kind == "pass":
            base = _PASS
        else:
            raise ValueError(f"Cannot index MCTS action {kind}.")
        result.append(base * _NOBLE_CHOICES + noble)
    return tuple(result)


def permute_action_indices(actions, slots):
    if not slots:
        return actions
    result = []
    for action in actions:
        base, noble = divmod(action, _NOBLE_CHOICES)
        if base < _RESERVE:
            slot, variant = divmod(base, _PAYMENT_COUNT)
            original = _BUY_SLOTS[slot]
            base = _BUY_SLOT[slots.get(original, original)] * _PAYMENT_COUNT + variant
        elif base < _TAKE:
            slot, variant = divmod(base - _RESERVE, _RESERVE_VARIANTS)
            base = _RESERVE + (slots.get(12 + slot, 12 + slot) - 12) * _RESERVE_VARIANTS + variant
        result.append(base * _NOBLE_CHOICES + noble)
    return tuple(result)
