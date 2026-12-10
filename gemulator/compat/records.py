"""The record operations used by shared search code."""

from gemulator.compat._runtime import IS_MICROPYTHON, zip

if not IS_MICROPYTHON:
    from dataclasses import asdict, dataclass
else:

    def _micro_dataclass(cls=None, **options):
        def decorate(record):
            fields = record._record_fields

            def initialize(self, *args, **kwargs):
                values = dict(zip(fields, args, strict=False))
                if len(args) > len(fields) or any(k not in fields or k in values for k in kwargs):
                    raise TypeError("Invalid record fields")
                values.update(kwargs)
                for name in fields:
                    value = values[name] if name in values else getattr(record, name)
                    object.__setattr__(self, name, value)
                if hasattr(self, "__post_init__"):
                    self.__post_init__()

            def frozen(self, name, value):
                raise AttributeError("Cannot assign to field " + name)

            record.__init__ = initialize
            if options.get("frozen"):
                record.__setattr__ = frozen
            return record

        return decorate(cls) if cls is not None else decorate

    def _micro_asdict(value):
        return {name: getattr(value, name) for name in value._record_fields}

    dataclass = _micro_dataclass
    asdict = _micro_asdict
