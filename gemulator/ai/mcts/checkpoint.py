"""Native checkpoints shared by the game and the trainer."""

import gzip
import json
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "config" / "expert-30u.json.gz"


def read_state(path):
    path = Path(path)
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("Expected a .json or .json.gz Gemulator checkpoint.")


def state_bytes(state):
    data = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return gzip.compress(data.encode("utf-8"), compresslevel=1, mtime=0)
