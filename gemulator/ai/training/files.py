"""Small standard-library helpers shared by the offline trainer and workers."""

import hashlib
import json
import os
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

_REPLACE_TIMEOUT = 5.0
_RETRYABLE_WINERRORS = (5, 32, 33)


def checkpoint_format(args, saved):
    requested = getattr(args, "checkpoint_format", None)
    if saved is None:
        return requested or "bin.gz"
    # Runs predating the format setting always saved JSON checkpoints.
    existing = saved.setdefault("checkpoint_format", "json.gz")
    if requested is not None and requested != existing:
        raise ValueError(f"Resume uses the saved checkpoint format ({existing}). Omit --checkpoint-format to continue.")
    return existing


def run_checkpoint(run):
    json_path = run / "checkpoint.json.gz"
    binary_path = run / "checkpoint.bin.gz"
    if json_path.exists() and binary_path.exists():
        raise ValueError(
            f"Both checkpoint formats exist in {run}. Specify --checkpoint explicitly for arena or use a new run directory."
        )
    return binary_path if not json_path.exists() and binary_path.exists() else json_path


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
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def write_json(path, value):
    """Serialize before touching disk, then atomically save with bounded retry."""
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write_bytes(path, data)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def run_lock(path):
    """Prevent concurrent writers. The OS releases the lock on process exit."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"Another process is using {path}.") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another process is using {path}.") from error
        yield
