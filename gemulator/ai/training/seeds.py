"""Reproducible integer seeds for independent training tasks."""

from enum import IntEnum

from gemulator.compat import make_rng


def run_seed(seed, saved=None):
    if seed is None:
        seed = saved
    if seed is None:
        return make_rng().getrandbits(64)
    if type(seed) is not int or seed < 0:
        raise ValueError("Training seeds must be nonnegative integers.")
    return seed


class SeedStream(IntEnum):
    # Keep IDs stable when adding new streams so existing runs remain reproducible.
    DISTILL = 1
    DEEP = 2
    REPLAY = 3
    ADAPTER = 4
    ARENA_PLAYER = 5
    SELFPLAY_PLAYER = 6
    ROUND_GAMES = 7
    ROUND_FIT = 8
    ROUND_ARENA = 9

    def derive(self, seed, index=0):
        """Pack the parent seed, 32-bit seat or round index, and 8-bit stream ID."""
        if type(seed) is not int or seed < 0 or type(index) is not int or not 0 <= index < 2**32:
            raise ValueError("Invalid parent seed or stream index.")
        return (seed << 40) | (index << 8) | self.value
