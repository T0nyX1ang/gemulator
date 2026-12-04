"""Compatibility API shared by native Python and the browser."""
from ._runtime import (
    IS_MICROPYTHON,
    Event,
    Lock,
    OrderedDict,
    combinations,
    deepcopy,
    is_relative_to,
    lru_cache,
    merge_maps,
    perf_counter,
    random,
    read_bytes,
    uuid4,
)
from .records import asdict, dataclass

__all__ = (
    "IS_MICROPYTHON", "Event", "Lock", "OrderedDict", "combinations", "deepcopy", "is_relative_to",
    "lru_cache", "merge_maps", "perf_counter", "random", "read_bytes", "uuid4", "asdict", "dataclass",
)
