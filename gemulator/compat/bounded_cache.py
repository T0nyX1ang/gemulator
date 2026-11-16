"""Bounded memoization fallback for MicroPython.

FIFO eviction affects reuse only: stored functions are pure, so search scores
and the set of searched actions remain unchanged. Hits never take a lock.
"""
import sys
from collections import namedtuple

_CacheInfo = namedtuple("CacheInfo", ("hits", "misses", "maxsize", "currsize"))
_MICRO = getattr(sys.implementation, "name", "") == "micropython"


def _micro_key(key):
    """Spread conserved resource/state tuples across MicroPython map buckets.

    MicroPython adds tuple-component hashes, so different allocations with
    equal totals collide. The order-sensitive stamp uses its native string
    hash; keeping the complete original key still disambiguates collisions.
    Store only the stamp, avoiding a second retained copy of the state text.
    Policies already have an immutable fingerprint, avoiding their large repr.
    """
    return (hash(_micro_key_text(key)), key)


def _micro_key_text(key):
    fingerprint = getattr(key[-1], "_fingerprint", None) if key else None
    return repr(key[:-1]) + fingerprint if fingerprint is not None else repr(key)


def _micro_key_value(key):
    return key[1]


def compact_cache(cache):
    """Rebuild live entries after sustained MicroPython map deletion churn.

    Keep the dictionary's identity and every cached value. Reusing only its
    live entries removes accumulated deleted slots without a cold-cache flush.
    Native dictionaries already handle this themselves.
    """
    if _MICRO:
        entries = list(cache.items())
        cache.clear()
        cache.update(entries)


class _CallableCache:
    def __init__(self, call, clear, info):
        self._call, self.cache_clear, self.cache_info = call, clear, info

    def __call__(self, *args, **kwargs):
        return self._call(*args, **kwargs)


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


if getattr(sys.implementation, "name", "") == "micropython":
    _Lock = _NoLock
else:
    from threading import Lock as _Lock


def _micro_cache(maxsize, typed):
    """Hash native text once; retain exact logical equality in collision chains."""
    def decorate(function):
        cache, queue = {}, []
        cursor = 0
        marker = object()
        hits, misses = 0, 0
        lock = _Lock()

        def wrapped(*args, **kwargs):
            nonlocal hits, misses, cursor
            key = args
            if kwargs:
                key += (marker,) + tuple(sorted(kwargs.items()))
            if typed:
                key += tuple(type(arg) for arg in args)
            text = _micro_key_text(key)
            entry = cache.get(text)
            while entry is not None:
                if entry[0] == key:
                    hits += 1
                    return entry[1]
                entry = entry[2]
            misses += 1
            value = function(*args, **kwargs)
            if maxsize == 0:
                return value
            with lock:
                entry = cache.get(text)
                while entry is not None:
                    if entry[0] == key:
                        return value
                    entry = entry[2]
                if maxsize is None or len(queue) < maxsize:
                    queue.append((text, key))
                else:
                    old_text, old_key = queue[cursor]
                    prior = cache[old_text]
                    if prior[0] == old_key:
                        if prior[2] is None:
                            del cache[old_text]
                        else:
                            cache[old_text] = prior[2]
                    else:
                        kept = []
                        while prior is not None:
                            if prior[0] != old_key:
                                kept.append(prior[:2])
                            prior = prior[2]
                        rebuilt = None
                        for candidate, item in reversed(kept):
                            rebuilt = (candidate, item, rebuilt)
                        cache[old_text] = rebuilt
                    queue[cursor] = (text, key)
                    cursor = (cursor + 1) % maxsize
                cache[text] = (key, value, cache.get(text))
                if maxsize is not None and len(queue) == maxsize and cursor == 0:
                    compact_cache(cache)
            return value

        def clear():
            nonlocal hits, misses, cursor
            with lock:
                cache.clear()
                del queue[:]
                hits, misses, cursor = 0, 0, 0

        info = lambda: _CacheInfo(hits, misses, maxsize, len(queue))
        return _CallableCache(wrapped, clear, info)
    return decorate


def lru_cache(maxsize=128, typed=False):
    if _MICRO:
        return _micro_cache(min(maxsize, 8192) if maxsize is not None else None, typed)
    def decorate(function):
        cache, queue = {}, []
        cursor = 0
        lock = _Lock()
        marker, missing = object(), object()
        hits, misses = 0, 0

        def wrapped(*args, **kwargs):
            nonlocal hits, misses, cursor
            key = args
            if kwargs:
                key += (marker,) + tuple(sorted(kwargs.items()))
            if typed:
                key += tuple(type(arg) for arg in args)
            value = cache.get(key, missing)
            if value is not missing:
                hits += 1
                return value
            misses += 1
            value = function(*args, **kwargs)
            if maxsize == 0:
                return value
            with lock:
                if key not in cache:
                    if maxsize is None or len(queue) < maxsize:
                        queue.append(key)
                    else:
                        cache.pop(queue[cursor], None)
                        queue[cursor] = key
                        cursor = (cursor + 1) % maxsize
                    cache[key] = value
            return value

        def clear():
            nonlocal hits, misses, cursor
            with lock:
                cache.clear()
                del queue[:]
                hits, misses, cursor = 0, 0, 0

        info = lambda: _CacheInfo(hits, misses, maxsize, len(cache))
        wrapped.cache_clear = clear
        wrapped.cache_info = info
        wrapped.__wrapped__ = function
        return wrapped
    return decorate
