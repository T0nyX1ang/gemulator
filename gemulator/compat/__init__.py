"""Shared compatibility API for native Python and the MicroPython browser."""
from ._runtime import (
    INF, IS_MICROPYTHON, Counter, OrderedDict, deque, deepcopy, combinations,
    lru_cache, random, json, hashlib, uuid4, Event, Lock, Mapping, perf_counter,
    set_attribute, merge_maps, read_text, read_bytes, is_relative_to, cache_key, cache_key_value, expose_cache,
)
from .records import asdict, dataclass, field, fields, replace, FrozenInstanceError
from .bounded_cache import compact_cache

__all__ = (
    "INF", "IS_MICROPYTHON", "Counter", "OrderedDict", "deque", "deepcopy",
    "combinations", "lru_cache", "random", "json", "hashlib", "uuid4", "Event",
    "Lock", "Mapping", "perf_counter", "set_attribute", "merge_maps",
    "read_text", "read_bytes", "is_relative_to", "asdict", "dataclass",
    "field", "fields", "replace", "FrozenInstanceError", "cache_key", "cache_key_value", "expose_cache", "compact_cache",
)
