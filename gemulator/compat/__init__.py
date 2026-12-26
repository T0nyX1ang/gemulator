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
    make_rng,
    merge_maps,
    perf_counter,
    random,
    read_bytes,
    uuid4,
    zip,
)
from gemulator.compat.records import Record, asdict, dataclass

__all__ = (
    "IS_MICROPYTHON",
    "Event",
    "Lock",
    "OrderedDict",
    "Record",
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
    "asdict",
    "dataclass",
)
