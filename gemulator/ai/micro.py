"""MicroPython state-key memoization and reduced preparation overhead."""
from ..catalog import TOKEN_COLORS
from ..compat.bounded_cache import _micro_key as cache_key
from ..compat.bounded_cache import _micro_key_value as cache_key_value
from .keys import exchange_key as logical_exchange
from .keys import position_key as logical_position

__all__ = ("cache_key", "cache_key_value", "position_key", "search_key", "exchange_key", "root_moves", "parallel_candidate", "sort_by")

# A sampled future usually survives thousands of quiet exchanges unchanged.
# Intern immutable deck tuples, not mutable game/list identities: copying,
# mutation and object-ID reuse cannot leave a stale search identity behind.
_deck_keys = {}


def _deck_key(decks):
    entry = _deck_keys.get(decks)
    if entry is None:
        entry = decks, hash(repr(decks))
        if len(_deck_keys) >= 128:
            _deck_keys.clear()
        _deck_keys[decks] = entry
    return entry


def _position_stamp(game, position):
    # Quiet children inherit the material hash directly. A global dict keyed
    # by nested card tuples would collide when purchases merely redistribute
    # the same cards between market and hands on MicroPython.
    players = position[6]
    entry = game.get("_ai_material")
    if entry is None or entry[0] != position[3]:
        material = position[3:5] + tuple(player[:3] for player in players)
        entry = game["_ai_material"] = position[3], hash(repr(material))
    # Real resource counts are tiny; preserve the general identity fallback
    # for artificial inputs outside the byte range as well.
    try:
        resources = bytes(position[5] + players[0][3] + players[1][3])
    except ValueError:
        return position
    return position[:3], entry[1], resources


def sort_by(values, *, key, reverse=False):
    """Sort native comparable records, evaluating Python keys only once.

    MicroPython calls key callbacks repeatedly during quicksort. Decorating
    also removes those callbacks from comparisons; a unique index avoids
    comparing mutable payloads and matches CPython's stable tie ordering.
    """
    direction = -1 if reverse else 1
    decorated = [(key(value), direction * index, value) for index, value in enumerate(values)]
    decorated.sort(reverse=reverse)
    return [record[2] for record in decorated]


def position_key(game):
    cached = game.get("_ai_keys")
    if cached is None:
        cached = game["_ai_keys"] = [logical_position(game), None]
    return cached[0]


def search_key(game):
    position = position_key(game)
    cached = game["_ai_keys"]
    if cached[1] is None:
        future = game.get("_ai_decks")
        if future is None:
            decks = tuple(tuple(deck) for deck in game["decks"].values())
            future = game["_ai_decks"] = _deck_key(decks)
        decks, stamp = future
        public = tuple(tuple(player.get("public_reserved", ())) for player in game["players"])
        # Only the distribution stamp omits the long deck text. Equality still
        # compares the full ordered private future, including on stamp clashes.
        stamp = cache_key((_position_stamp(game, position), stamp, public, game["turn"]))[0]
        cached[1] = stamp, (position, decks, public, game["turn"])
    return cached[1]


def exchange_key(move):
    # Six signed differences fit losslessly in 18 bits for a legal take/return.
    # Different color allocations then have distinct integer hashes even when
    # every allocation has the same total. Out-of-range inputs retain full keys.
    taken, returned, packed = move["tokens"], move.get("return_tokens", {}), 0
    for color in TOKEN_COLORS:
        value = taken.get(color, 0) - returned.get(color, 0) + 3
        if not 0 <= value < 7:
            return cache_key(logical_exchange(move))
        packed = (packed << 3) | value
    return packed, tuple(followup.get("noble_id") for followup in move.get("followups", ()))


def root_moves(search, worlds, moves, all_roots, phase, exchange_key):
    if not search.full_width or all_roots or phase != "action":
        return moves
    # Keep the same tie winner among descriptions of an identical exchange.
    distinct, exchanges = [], {}
    for move in moves:
        if move["action"] != "take":
            distinct.append(move)
            continue
        key = exchange_key(move)
        if key not in exchanges:
            exchanges[key] = len(distinct)
            distinct.append(move)
        else:
            index = exchanges[key]
            if search.tie_key(worlds, move) > search.tie_key(worlds, distinct[index]):
                distinct[index] = move
    return distinct


def parallel_candidate(depth, world_count, root_count, view):
    return depth >= 2 and (root_count >= 2 or (root_count == 1 and world_count > 1))
