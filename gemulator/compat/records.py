"""The record operations used by shared search code."""

from gemulator.compat._runtime import IS_MICROPYTHON

if not IS_MICROPYTHON:
    from dataclasses import asdict as _asdict
    from dataclasses import dataclass as _dataclass


class Record:
    """MicroPython initializer. CPython's dataclass generates its own on each subclass."""

    __slots__ = ()

    def __init__(self, *args, **kwargs):
        record = type(self)
        fields = record.__annotations__
        if len(args) > len(fields):
            raise TypeError("Too many positional arguments")
        for index, name in enumerate(fields):
            if index < len(args):
                value = args[index]
            elif name in kwargs:
                value = kwargs.pop(name)
            elif hasattr(record, name):
                value = getattr(record, name)
            else:
                raise TypeError("Missing required field: " + name)
            object.__setattr__(self, name, value)
        if kwargs:
            raise TypeError("Unexpected or duplicate field: " + next(iter(kwargs)))
        if hasattr(self, "__post_init__"):
            self.__post_init__()


def _frozen(self, name, value):
    raise AttributeError("Cannot assign to field " + name)


def dataclass(cls=None, **options):
    def decorate(record):
        if not IS_MICROPYTHON:
            return _dataclass(record, **options)
        if options.get("frozen"):
            record.__setattr__ = _frozen
        return record

    return decorate(cls) if cls is not None else decorate


def asdict(value):
    if not IS_MICROPYTHON:
        return _asdict(value)
    return {name: getattr(value, name) for name in type(value).__annotations__}
