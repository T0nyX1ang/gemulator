"""Native CPython dataclasses and the lightweight MicroPython replacement."""
from ._runtime import IS_MICROPYTHON

if not IS_MICROPYTHON:
    from dataclasses import dataclass, field, fields, asdict, replace, FrozenInstanceError
else:
    from ._runtime import deepcopy, set_attribute

    class FrozenInstanceError(AttributeError):
        pass

    _MISSING = object()

    class _Field:
        def __init__(self, default=_MISSING, default_factory=_MISSING, init=True, repr=True, compare=True):
            self.default = default
            self.default_factory = default_factory
            self.init = init
            self.repr = repr
            self.compare = compare

    def field(**options):
        return _Field(**options)

    def fields(value):
        cls = value if isinstance(value, type) else type(value)
        return tuple(cls.__dataclass_fields__[name] for name in cls._record_fields)

    def dataclass(cls=None, **options):
        def decorate(cls):
            metadata = {}
            for name in cls._record_fields:
                default = getattr(cls, name, _MISSING)
                item = default if isinstance(default, _Field) else _Field(default=default)
                item.name = name
                item.type = cls.__annotations__[name]
                metadata[name] = item
            cls.__dataclass_fields__ = metadata
            ordered = fields(cls)
            inputs = tuple(item for item in ordered if item.init)

            def initialize(self, *args, **kwargs):
                if len(args) > len(inputs):
                    raise TypeError("Too many positional record fields")
                for index, item in enumerate(inputs):
                    if index < len(args):
                        if item.name in kwargs:
                            raise TypeError("Duplicate record field: " + item.name)
                        value = args[index]
                    elif item.name in kwargs:
                        value = kwargs.pop(item.name)
                    elif item.default_factory is not _MISSING:
                        value = item.default_factory()
                    elif item.default is not _MISSING:
                        value = item.default
                    else:
                        raise TypeError("Missing record field: " + item.name)
                    set_attribute(self, item.name, value)
                if kwargs:
                    raise TypeError("Unknown record fields: " + ", ".join(kwargs))
                post = getattr(self, "__post_init__", None)
                if post is not None:
                    post()

            def equal(self, other):
                if self is other:
                    return True
                return type(self) is type(other) and all(getattr(self, item.name) == getattr(other, item.name)
                                                        for item in ordered if item.compare)

            def represent(self):
                return cls.__name__ + "(" + ", ".join(item.name + "=" + repr(getattr(self, item.name))
                                                       for item in ordered if item.repr) + ")"

            def frozen_set(self, name, value):
                raise FrozenInstanceError("cannot assign to field '" + name + "'")

            def frozen_delete(self, name):
                raise FrozenInstanceError("cannot delete field '" + name + "'")

            custom_hash = "__hash__" in cls.__dict__
            cls.__init__ = initialize
            cls.__eq__ = equal
            cls.__repr__ = represent
            if options.get("frozen"):
                cls.__setattr__ = frozen_set
                cls.__delattr__ = frozen_delete
                if not custom_hash:
                    cls.__hash__ = lambda self: hash(tuple(getattr(self, item.name) for item in ordered if item.compare))
            elif not custom_hash:
                cls.__hash__ = None
            return cls
        return decorate(cls) if cls is not None else decorate

    def asdict(value):
        if hasattr(type(value), "__dataclass_fields__"):
            return {item.name: asdict(getattr(value, item.name)) for item in fields(value)}
        if isinstance(value, dict):
            return {key: asdict(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(asdict(item) for item in value)
        return deepcopy(value)

    def replace(value, **changes):
        inputs = {item.name: changes.pop(item.name, getattr(value, item.name)) for item in fields(value) if item.init}
        if changes:
            raise TypeError("Unknown record fields")
        return type(value)(**inputs)
