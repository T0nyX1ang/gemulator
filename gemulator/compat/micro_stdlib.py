"""MicroPython replacements for the standard-library subset used by the game.

The MT19937 integer seeds, bit generation, shuffle and sample algorithms match
CPython. Real, unseeded deals use Web Crypto rather than this deterministic RNG.
"""

import math
import time
from builtins import zip as _builtin_zip
from collections import OrderedDict as OrderedDict
from copy import deepcopy as deepcopy

from gemulator.compat.bounded_cache import lru_cache as lru_cache


def perf_counter():
    return time.ticks_ms() / 1000.0


def zip(*iterables, strict=False):
    """Support strict zip on the browser runtime."""
    if strict and len(iterables) > 1:
        # Equal-length tuples can use the native iterator after a single check.
        first = iterables[0]
        size = len(first) if type(first) is tuple else -1
        for values in iterables:
            if type(values) is not tuple or len(values) != size:
                return _strict_zip(*map(iter, iterables))
    return _builtin_zip(*iterables)  # noqa: B905 - MicroPython's builtin accepts positional arguments only.


def _strict_zip(first, *others):
    missing = object()
    while True:
        item = next(first, missing)
        if item is missing:
            break
        row = [item]
        for iterator in others:
            value = next(iterator, missing)
            if value is missing:
                raise ValueError("zip() arguments must have the same length")
            row.append(value)
        yield tuple(row)
    if any(next(iterator, missing) is not missing for iterator in others):
        raise ValueError("zip() arguments must have the same length")


def combinations(iterable, r):
    pool = tuple(iterable)
    n = len(pool)
    if r < 0:
        raise ValueError("r must be nonnegative")
    if r > n:
        return
    indices = list(range(r))
    yield tuple(pool[index] for index in indices)
    while r:
        for i in range(r - 1, -1, -1):
            if indices[i] != i + n - r:
                break
        else:
            return
        indices[i] += 1
        for j in range(i + 1, r):
            indices[j] = indices[j - 1] + 1
        yield tuple(pool[index] for index in indices)


class Lock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class Event:
    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def clear(self):
        self._set = False

    def is_set(self):
        return self._set

    def wait(self, timeout=None):
        if not self._set:
            raise RuntimeError("Use asynchronous browser RPC instead of waiting in a worker")
        return True


class Random:
    def __init__(self, seed=0):
        self.seed(seed)

    def seed(self, seed):
        if type(seed) is not int:
            raise TypeError("Expected an integer seed.")
        seed = abs(seed)
        key = []
        while seed:
            key.append(seed & 4294967295)
            seed >>= 32
        if not key:
            key = [0]
        state = [19650218]
        for i in range(1, 624):
            previous = state[-1]
            state.append((1812433253 * (previous ^ (previous >> 30)) + i) & 4294967295)
        i, j = 1, 0
        for _ in range(max(624, len(key))):
            state[i] = ((state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)) * 1664525)) + key[j] + j) & 4294967295
            i, j = i + 1, j + 1
            if i >= 624:
                state[0], i = state[623], 1
            if j >= len(key):
                j = 0
        for _ in range(623):
            state[i] = ((state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)) * 1566083941)) - i) & 4294967295
            i += 1
            if i >= 624:
                state[0], i = state[623], 1
        state[0] = 2147483648
        self._state, self._index = state, 624

    def _word(self):
        state = self._state
        if self._index >= 624:
            for i in range(624):
                value = (state[i] & 2147483648) | (state[(i + 1) % 624] & 2147483647)
                state[i] = state[(i + 397) % 624] ^ (value >> 1) ^ (2567483615 if value & 1 else 0)
            self._index = 0
        value = state[self._index]
        self._index += 1
        value ^= value >> 11
        value ^= (value << 7) & 2636928640
        value ^= (value << 15) & 4022730752
        return (value ^ (value >> 18)) & 4294967295

    def getrandbits(self, bits):
        if bits < 0:
            raise ValueError("number of bits must be non-negative")
        value, shift = 0, 0
        while bits:
            take = min(32, bits)
            value |= (self._word() >> (32 - take)) << shift
            shift += 32
            bits -= take
        return value

    def _randbelow(self, n):
        if n <= 0:
            raise ValueError("empty random range")
        bits, remaining = 0, n
        while remaining:
            bits += 1
            remaining >>= 1
        value = self.getrandbits(bits)
        while value >= n:
            value = self.getrandbits(bits)
        return value

    def random(self):
        return ((self._word() >> 5) * 67108864.0 + (self._word() >> 6)) / 9007199254740992.0

    def gammavariate(self, alpha, beta):
        """Sample Gamma(shape=alpha, scale=beta) in CPython's draw order."""
        if not (alpha > 0 and beta > 0):
            raise ValueError("gammavariate: alpha and beta must be > 0.0")
        draw = self.random
        if alpha > 1.0:
            ainv = math.sqrt(2.0 * alpha - 1.0)
            bbb = alpha - math.log(4.0)
            ccc = alpha + ainv
            magic = 1.0 + math.log(4.5)
            while True:
                u1 = draw()
                if not 1e-7 < u1 < 0.9999999:
                    continue
                u2 = 1.0 - draw()
                v = math.log(u1 / (1.0 - u1)) / ainv
                x = alpha * math.exp(v)
                z = u1 * u1 * u2
                r = bbb + ccc * v - x
                if r + magic - 4.5 * z >= 0.0 or r >= math.log(z):
                    return x * beta
        if alpha == 1.0:
            return -math.log(1.0 - draw()) * beta
        e = math.exp(1.0)
        b = (e + alpha) / e
        while True:
            p = b * draw()
            if p <= 1.0:
                x = p ** (1.0 / alpha)
                if draw() <= math.exp(-x):
                    return x * beta
            elif p < b:
                x = -math.log((b - p) / alpha)
                if draw() <= x ** (alpha - 1.0):
                    return x * beta

    def randrange(self, start, stop=None, step=1):
        if stop is None:
            start, stop = 0, start
        count = len(range(start, stop, step))
        if not count:
            raise ValueError("empty range")
        return start + step * self._randbelow(count)

    def randint(self, a, b):
        return self.randrange(a, b + 1)

    def choice(self, sequence):
        return sequence[self._randbelow(len(sequence))]

    def shuffle(self, values):
        for index in range(len(values) - 1, 0, -1):
            other = self._randbelow(index + 1)
            values[index], values[other] = values[other], values[index]

    def sample(self, population, count):
        n = len(population)
        if not 0 <= count <= n:
            raise ValueError("sample larger than population or negative")
        result = [None] * count
        setsize = 21
        if count > 5:
            setsize += 4 ** int(math.ceil(math.log(count * 3, 4)))
        if n <= setsize:
            pool = list(population)
            for index in range(count):
                other = self._randbelow(n - index)
                result[index], pool[other] = pool[other], pool[n - index - 1]
        else:
            selected = set()
            for index in range(count):
                other = self._randbelow(n)
                while other in selected:
                    other = self._randbelow(n)
                selected.add(other)
                result[index] = population[other]
        return result


class SystemRandom(Random):
    def __init__(self):
        pass

    def getrandbits(self, bits):
        import js  # pyright: ignore[reportMissingImports]

        count = (bits + 31) // 32
        values = js.Uint32Array.new(count)
        js.crypto.getRandomValues(values)
        result = 0
        for index in range(count):
            result |= int(values[index]) << (32 * index)
        return result & ((1 << bits) - 1)

    def random(self):
        return self.getrandbits(53) / 9007199254740992.0


class random:
    Random = Random
    SystemRandom = SystemRandom


class _UUID:
    def __init__(self):
        self.hex = f"{SystemRandom().getrandbits(128):032x}"


def uuid4():
    return _UUID()
