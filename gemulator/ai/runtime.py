"""Select cache and preparation adapters without loading process transports."""
from ..compat import IS_MICROPYTHON, cache_key, cache_key_value
from .keys import exchange_key, position_key, search_key

__all__ = ("cache_key", "cache_key_value", "position_key", "search_key", "exchange_key", "root_moves", "process_candidate",
           "sort_by", "BATCH_PLAYER_EVALUATION", "COMPACT_SEARCH_CACHES")

# Native sorting already computes each key once. The browser adapter preserves
# its interpreter's ordering while avoiding repeated expensive key callbacks.
sort_by = sorted
BATCH_PLAYER_EVALUATION = IS_MICROPYTHON
COMPACT_SEARCH_CACHES = IS_MICROPYTHON


def root_moves(search, worlds, moves, all_roots, phase, exchange_key):
    return moves


def process_candidate(depth, world_count, root_count, view):
    enough_work = root_count >= 12 or (depth >= 4 and world_count >= 12 and world_count * root_count >= 24)
    # A small root can still have hundreds of opponent take/return replies.
    # Keep cheap opening two-ply turns serial to avoid process startup costs.
    pressured_reply = root_count >= 12 and "players" in view and sum(
        view["players"][1 - view["current_player"]]["tokens"].values()) >= 8
    many_samples = world_count >= 12 and ((depth >= 3 and root_count >= 2)
                                         or (depth == 2 and (root_count >= 64 or pressured_reply)))
    return (((depth >= 4 or (depth >= 3 and root_count >= 100)) and world_count >= 3 and enough_work) or many_samples) \
        and view["phase"] == "action" and not view["final_round"]


if IS_MICROPYTHON:
    from .micro import cache_key, cache_key_value, exchange_key, position_key, root_moves, search_key, sort_by
