"""MicroPython state-key memoization and reduced preparation overhead."""
from ..catalog import TOKEN_COLORS
from ..compat.bounded_cache import _micro_key as cache_key
from ..compat.bounded_cache import _micro_key_value as cache_key_value
from .keys import exchange_key as logical_exchange
from .keys import position_key as logical_position
from .keys import search_key as logical_search

__all__ = ("cache_key", "cache_key_value", "position_key", "search_key", "exchange_key", "root_moves", "parallel_candidate", "sort_by")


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
        cached[1] = cache_key(logical_search(game, position))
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
