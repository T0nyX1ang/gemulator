"""Input features for the shared, hierarchical action policy."""

from gemulator.ai.mcts import action_ids as ids
from gemulator.ai.mcts.board import COLUMNS
from gemulator.compat import IS_MICROPYTHON, lru_cache

_BUY, _RESERVE, _TAKE, _OTHER = range(4)
_RESERVE_TARGET = len(ids._BUY_SLOTS)
_TAKE_TARGET = _RESERVE_TARGET + 15
_MAIN_TARGETS = _TAKE_TARGET + len(ids._EXCHANGES)
_RETURN_TARGET, _PASS_TARGET, _NOBLE_TARGET = range(_MAIN_TARGETS, _MAIN_TARGETS + 3)
_NO_TOKENS = (0,) * COLUMNS
_NO_DELTA = _NO_TOKENS[:6]
_EMPTY_CARD = (0,) * (2 * COLUMNS)
_TARGET_FEATURES = len(_EMPTY_CARD) + 3 + 3 + 1 + 12
_VARIANT_FEATURES = 6 + COLUMNS
_HIDDEN = 32
_POLICY_STRUCTURE = "type-target-variant-v1"


def _action_parts(index):
    """Split a replay ID into type, target, resource offset, and noble slot."""
    if index >= ids._CHOOSE_NOBLE:
        return _OTHER, _NOBLE_TARGET, _NO_DELTA, index - ids._CHOOSE_NOBLE
    base, noble = divmod(index, ids._NOBLE_CHOICES)
    noble -= 1
    if base < ids._RESERVE:
        slot, payment = divmod(base, ids._PAYMENT_COUNT)
        replaced = ids._PAYMENTS[payment]
        return _BUY, slot, replaced + (-sum(replaced),), noble
    if base < ids._TAKE:
        slot, returned = divmod(base - ids._RESERVE, ids._RESERVE_VARIANTS)
        delta = tuple(-int(color == returned) for color in range(1, 7))
        return _RESERVE, _RESERVE_TARGET + slot, delta, noble
    if base < ids._RETURN:
        return _TAKE, _TAKE_TARGET + base - ids._TAKE, _NO_DELTA, noble
    if base < ids._PASS:
        return _OTHER, _RETURN_TARGET, tuple(-n for n in ids._RETURNS[base - ids._RETURN]), noble
    return _OTHER, _PASS_TARGET, _NO_DELTA, noble


_ACTION_PARTS = None if IS_MICROPYTHON else tuple(_action_parts(i) for i in range(ids.INDEXED_ACTIONS))


def _parts(index):
    return _action_parts(index) if _ACTION_PARTS is None else _ACTION_PARTS[index]


@lru_cache(maxsize=2048)
def _layout(actions):
    if (
        not actions
        or len(set(actions)) != len(actions)
        or any(type(index) is not int or not 0 <= index < ids.INDEXED_ACTIONS for index in actions)
    ):
        raise ValueError("Hierarchical MCTS needs distinct legal complete-action IDs.")
    kinds = ({}, {}, {}, {})
    for column, index in enumerate(actions):
        kind, target, _, _ = _parts(index)
        kinds[kind].setdefault(target, []).append(column)
    if kinds[_OTHER] and (any(kinds[:_OTHER]) or len(kinds[_OTHER]) != 1):
        raise ValueError("MCTS cannot mix main actions and mandatory phases in one position.")
    groups = tuple(
        (kind, tuple((target, tuple(leaves)) for target, leaves in sorted(slots.items())))
        for kind, slots in enumerate(kinds)
        if slots
    )
    variants = tuple(
        (min(kind, _TAKE), target, leaves) for kind, slots in groups for target, leaves in slots if len(leaves) > 1
    )
    return groups, variants


def _target_features(board, target):
    """Describe the target and holdings after its default resource exchange."""
    held = board[34 * COLUMNS : 34 * COLUMNS + 6]
    bank = board[:6]
    buying = target < _RESERVE_TARGET
    reserving = _RESERVE_TARGET <= target < _TAKE_TARGET
    card, tier, remaining = _EMPTY_CARD, 0, 0
    source = (0, 0, 0)
    delta = _NO_DELTA
    if buying or reserving:
        slot = target if buying else target - _RESERVE_TARGET
        if slot < 12:
            offset = (1 + 2 * slot) * COLUMNS
            card = board[offset : offset + 2 * COLUMNS]
            tier = 1 + slot // 4
            source = (1, 0, 0)
        elif buying:
            offset = (44 + 2 * (slot - 12)) * COLUMNS
            card = board[offset : offset + 2 * COLUMNS]
            source = (0, 1, 0)
        else:
            tier = slot - 11
            offset = (25 + 2 * (tier - 1)) * COLUMNS
            remaining = sum(board[offset : offset + 5])
            source = (0, 0, 1)
        if buying:
            discounts = board[42 * COLUMNS : 42 * COLUMNS + 5]
            cost = tuple(max(0, price - bonus) for price, bonus in zip(card[:5], discounts))
            paid = tuple(min(price, count) for price, count in zip(cost, held[:5]))
            delta = tuple(-n for n in paid) + (sum(paid) - sum(cost),)
        else:
            delta = (0, 0, 0, 0, 0, int(bank[-1] > 0))
    elif _TAKE_TARGET <= target < _MAIN_TARGETS:
        delta = ids._EXCHANGES[target - _TAKE_TARGET]
    actor_after = tuple(n + change for n, change in zip(held, delta))
    bank_after = tuple(n - change for n, change in zip(bank, delta))
    return tuple(card) + source + tuple(int(tier == level) for level in (1, 2, 3)) + (remaining,) + actor_after + bank_after


def _variant_features(board, action):
    _, _, delta, noble = _parts(action)
    if noble < 0:
        return delta + _NO_TOKENS
    offset = (31 + noble) * COLUMNS
    return delta + tuple(board[offset : offset + 5]) + (board[offset + 6], 1)
