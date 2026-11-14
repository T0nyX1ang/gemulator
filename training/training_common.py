"""Small standard-library helpers shared by the offline trainer and workers."""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

_REPLACE_TIMEOUT = 5.0
_RETRYABLE_WINERRORS = (5, 32, 33)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _replace_with_retry(source, destination):
    """Readers/scanners can briefly deny Windows FILE_SHARE_DELETE."""
    deadline, delay = monotonic() + _REPLACE_TIMEOUT, 0.01
    while True:
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            remaining = deadline - monotonic()
            if getattr(exc, "winerror", None) not in _RETRYABLE_WINERRORS or remaining <= 0:
                raise
            sleep(min(delay, remaining))
            delay = min(0.2, delay * 2)


def atomic_write_bytes(path, data):
    """Keep the old target until replacement; retain a complete failed temp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    complete = False
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        complete = True
        _replace_with_retry(temporary, path)
    finally:
        # A failed replace leaves both the valid old checkpoint and the fully
        # written new temp for recovery. Never mask the original I/O exception.
        if not complete:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def write_json(path, value):
    """Serialize before touching disk, then atomically save with bounded retry."""
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write_bytes(path, data)


def tuples(value):
    return tuple(tuples(item) for item in value) if isinstance(value, list) else value
