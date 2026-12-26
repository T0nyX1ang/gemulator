"""Standard-library selection for CPython and MicroPython."""

import sys

IS_MICROPYTHON = getattr(sys.implementation, "name", "") == "micropython"
__all__ = (
    "IS_MICROPYTHON",
    "Event",
    "Lock",
    "OrderedDict",
    "combinations",
    "deepcopy",
    "is_relative_to",
    "lru_cache",
    "make_rng",
    "merge_maps",
    "perf_counter",
    "random",
    "read_bytes",
    "uuid4",
    "zip",
)

if IS_MICROPYTHON:
    from gemulator.compat.micro_stdlib import (
        Event,
        Lock,
        OrderedDict,
        combinations,
        deepcopy,
        lru_cache,
        perf_counter,
        random,
        uuid4,
        zip,
    )
else:
    import random
    from builtins import zip
    from collections import OrderedDict
    from copy import deepcopy
    from functools import lru_cache
    from itertools import combinations
    from threading import Event, Lock
    from time import perf_counter
    from uuid import uuid4


def make_rng(seed=None):
    """Use system entropy unless an explicit integer selects a reproducible stream."""
    if seed is None:
        return random.SystemRandom()
    if type(seed) is not int:
        raise TypeError("Expected an integer seed or None.")
    return random.Random(seed)


def merge_maps(*parts):
    result = {}
    for part in parts:
        result.update(part)
    return result


def read_bytes(path):
    with path.open("rb") as stream:
        return stream.read()


def is_relative_to(path, directory):
    return path.is_relative_to(directory)
