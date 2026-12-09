"""Compatibility API shared by native Python and the browser."""

from gemulator.compat._runtime import (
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
    zip,
)
from gemulator.compat.records import asdict, dataclass

__all__ = (
    "IS_MICROPYTHON",
    "Event",
    "Lock",
    "OrderedDict",
    "combinations",
    "deepcopy",
    "is_relative_to",
    "lru_cache",
    "merge_maps",
    "perf_counter",
    "random",
    "read_bytes",
    "uuid4",
    "zip",
    "asdict",
    "dataclass",
)
