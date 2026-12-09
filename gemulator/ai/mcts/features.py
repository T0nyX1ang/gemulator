"""Input features for the shared, hierarchical action policy."""

from gemulator.ai.mcts import action_ids as ids
from gemulator.ai.mcts.board import (
    COLOR_ENTITY,
    DECK_ENTITY,
    GLOBAL_ENTITY,
    MARKET_ENTITY,
    RESERVED_ENTITY,
)
from gemulator.compat import IS_MICROPYTHON, lru_cache

_BUY, _RESERVE, _TAKE, _OTHER = range(4)
_RESERVE_TARGET = len(ids._BUY_SLOTS)
_TAKE_TARGET = _RESERVE_TARGET + 15
_MAIN_TARGETS = _TAKE_TARGET + len(ids._EXCHANGES)
_RETURN_TARGET, _PASS_TARGET, _NOBLE_TARGET = range(_MAIN_TARGETS, _MAIN_TARGETS + 3)
_NO_DELTA = (0,) * ids._TOKENS
_HIDDEN = 32
ACTION_WIDTH = 32
ENTITY_TARGET_FEATURES = ACTION_WIDTH + len(_NO_DELTA)
ENTITY_VARIANT_FEATURES = 2 * ACTION_WIDTH + len(_NO_DELTA)
ENTITY_POLICY_STRUCTURE = "entity-type-target-variant-v2"
_RESOURCE_ENTITIES = (COLOR_ENTITY, COLOR_ENTITY + 1, COLOR_ENTITY + 2, COLOR_ENTITY + 3, COLOR_ENTITY + 4, GLOBAL_ENTITY)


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


def target_entity(target):
    """Route a legal target to its card, deck, or net resource exchange."""
    if target < _RESERVE_TARGET:
        entity = MARKET_ENTITY + target if target < 12 else RESERVED_ENTITY + target - 12
        return entity, _NO_DELTA
    if target < _TAKE_TARGET:
        slot = target - _RESERVE_TARGET
        entity = MARKET_ENTITY + slot if slot < 12 else DECK_ENTITY + slot - 12
        return entity, _NO_DELTA
    if target < _MAIN_TARGETS:
        return -1, ids._EXCHANGES[target - _TAKE_TARGET]
    return -1, _NO_DELTA


def variant_entity(action, noble_rows):
    """Route a legal variant to its resource effects and optional noble."""
    _, _, delta, slot = _parts(action)
    noble = -1 if slot < 0 else noble_rows[slot]
    if slot >= 0 and noble < 0:
        raise ValueError("The selected noble has no available entity.")
    return noble, delta


def _entity_components(vectors, rows, refs, deltas):
    selected = vectors[rows, refs] * (refs >= 0)[:, None]
    colors = vectors[:, _RESOURCE_ENTITIES][rows]
    exchange = (deltas[:, None, :] @ colors)[:, 0, :]
    return selected, exchange


def entity_target_features(vectors, rows, refs, deltas, xp):
    selected, exchange = _entity_components(vectors, rows, refs, deltas)
    return xp.concatenate((selected + exchange, deltas), axis=-1)


def entity_variant_features(vectors, rows, refs, deltas, xp):
    selected, exchange = _entity_components(vectors, rows, refs, deltas)
    return xp.concatenate((selected, exchange, deltas), axis=-1)
