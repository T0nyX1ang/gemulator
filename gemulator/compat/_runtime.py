"""Runtime and standard-library selection for CPython 3.10+ and MicroPython."""
import sys

IS_MICROPYTHON = getattr(sys.implementation, "name", "") == "micropython"
INF = float("inf")

__all__ = (
    "INF", "IS_MICROPYTHON", "Counter", "OrderedDict", "deque", "deepcopy",
    "combinations", "lru_cache", "random", "json", "hashlib", "uuid4", "Event",
    "Lock", "Mapping", "perf_counter", "set_attribute", "merge_maps",
    "read_text", "read_bytes", "is_relative_to", "cache_key", "cache_key_value", "expose_cache",
)


def merge_maps(*parts):
    result = {}
    for part in parts:
        result.update(part)
    return result


if IS_MICROPYTHON:
    from .micro_stdlib import (Counter, OrderedDict, deque, deepcopy, combinations,
                               lru_cache, random, json, hashlib, uuid4, Event,
                               Lock, Mapping, perf_counter, set_attribute)
    from .bounded_cache import _micro_key as cache_key, _micro_key_value as cache_key_value
else:
    from collections import Counter, OrderedDict, deque
    from collections.abc import Mapping
    from copy import deepcopy
    from functools import lru_cache
    from itertools import combinations
    from threading import Event, Lock
    from time import perf_counter
    from uuid import uuid4
    import hashlib
    import json
    import random
    set_attribute = object.__setattr__

    def cache_key(value):
        return value

    cache_key_value = cache_key


def read_text(path, encoding="utf-8"):
    with path.open("r", encoding=encoding) as stream:
        return stream.read()


def expose_cache(function, cached):
    # MicroPython functions do not expose writable attributes. Preserve the
    # same callable there; native callers can also inspect/clear its cache.
    if not IS_MICROPYTHON:
        function.cache_clear = cached.cache_clear
        function.cache_info = cached.cache_info
    return function


def read_bytes(path):
    with path.open("rb") as stream:
        return stream.read()


def is_relative_to(path, directory):
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False
