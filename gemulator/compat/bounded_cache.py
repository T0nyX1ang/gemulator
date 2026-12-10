"""Bounded memoization for MicroPython's single-threaded workers."""


def lru_cache(maxsize):
    def decorate(function):
        cache, queue = {}, []
        cursor = 0

        def wrapped(*args, **kwargs):
            nonlocal cursor
            key = args if not kwargs else (args, tuple(sorted(kwargs.items())))
            # Ordered text spreads equal-sum resource tuples across map buckets.
            stamp = repr(key)
            entry = cache.get(stamp)
            if entry is not None and entry[0] == key:
                return entry[1]
            value = function(*args, **kwargs)
            if entry is None:
                if len(queue) < maxsize:
                    queue.append(stamp)
                else:
                    del cache[queue[cursor]]
                    queue[cursor] = stamp
                    cursor = (cursor + 1) % maxsize
            cache[stamp] = (key, value)
            return value

        return wrapped

    return decorate
