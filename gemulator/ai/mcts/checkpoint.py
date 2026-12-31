"""Native checkpoints shared by the game and the trainer."""

import gzip
import json
import re
import sys
from array import array
from hashlib import sha256
from math import prod
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

from gemulator.ai.mcts.model import AFFINES, EMBEDDINGS, ENTITY_SCHEMA, NORMS, POLICY_AFFINES, WIDTH, ModelWeights

MODEL_FILENAME = "entity-v3.bin.gz"
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / MODEL_FILENAME
_BINARY_VERSION = -3


def _binary_layout():
    for section, affines in (("entity", AFFINES), ("state", POLICY_AFFINES)):
        for name, (inputs, outputs) in affines.items():
            yield section, name + ".weight", (outputs, inputs), (inputs, outputs)
            yield section, name + ".bias", (outputs,) if section == "entity" else (1, outputs), ()
        if section == "entity":
            for name in NORMS:
                yield section, name + ".weight", (WIDTH,), ()
                yield section, name + ".bias", (WIDTH,), ()
            for name, shape in EMBEDDINGS.items():
                yield section, name, shape, ()


def binary_model_bytes(model):
    return _binary_bytes(model.to_dict())


def _binary_bytes(state):
    packed = array("f", [_BINARY_VERSION])
    for section, name, shape, dimensions in _binary_layout():
        packed.extend(dimensions)
        tensor = state[section][name]
        if len(shape) == 2:
            for row in tensor:
                packed.extend(row)
        else:
            packed.extend(tensor)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _binary_state(data):
    packed = array("f")
    packed.frombytes(data)
    if sys.byteorder != "little":
        packed.byteswap()
    if not packed or packed[0] != _BINARY_VERSION:
        raise ValueError(f"Expected a {ENTITY_SCHEMA} FP32 checkpoint.")
    state = ModelWeights({}, {}).to_dict()
    offset = 1
    for section, name, shape, dimensions in _binary_layout():
        start = offset + len(dimensions)
        end = start + prod(shape)
        if end > len(packed) or tuple(packed[offset:start]) != dimensions:
            raise ValueError(f"Invalid FP32 checkpoint tensor {name}.")
        values = packed[start:end].tolist()
        state[section][name] = (
            [values[i : i + shape[-1]] for i in range(0, len(values), shape[-1])] if len(shape) == 2 else values
        )
        offset = end
    if offset != len(packed):
        raise ValueError("Unexpected extra data in FP32 checkpoint.")
    return state


def checkpoint_bytes(path):
    """Resolve the official model from its pinned release. Bundles and custom paths stay offline."""
    path = Path(path)
    if getattr(sys, "frozen", False) or path.resolve() != DEFAULT_MODEL:
        return path.read_bytes()

    manifest = DEFAULT_MODEL.with_name("config.json")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise ValueError(f"Expected a model manifest in {manifest}")
    expected = info.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError(f"Invalid SHA-256 in {manifest}")
    version = info.get("version")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Expected a model version like 0.3.1 without the 'v' prefix in {manifest}")
    if path.is_file():
        data = path.read_bytes()
        if sha256(data).hexdigest() == expected:
            return data

    url = f"https://github.com/T0nyX1ang/gemulator/releases/download/v{version}/{MODEL_FILENAME}"
    try:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    except OSError as error:
        raise OSError(f"Could not download {url}. Save the release asset to {path} for offline use. {error}") from error
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Model SHA-256 mismatch for {url}")
    # Never replace the previous cache with a corrupt or incompatible release.
    ModelWeights.from_dict(_binary_state(gzip.decompress(data)))
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return data


def read_state(path):
    path = Path(path)
    if path.name.endswith(".bin.gz"):
        return _binary_state(gzip.decompress(checkpoint_bytes(path)))
    if path.suffix == ".bin":
        return _binary_state(path.read_bytes())
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("Expected a .bin, .bin.gz, .json or .json.gz Gemulator checkpoint.")


def deployment_bytes(path):
    """Use one gzip-compressed FP32 artifact for both runtime packages."""
    if path.name.endswith(".bin.gz"):
        data = checkpoint_bytes(path)
        ModelWeights.from_dict(_binary_state(gzip.decompress(data)))
        return data
    return state_bytes(ModelWeights.from_dict(read_state(path)).to_dict(), file_format="bin.gz")


def state_bytes(state, *, file_format="json.gz"):
    if file_format == "bin.gz":
        return gzip.compress(_binary_bytes(state), compresslevel=9, mtime=0)
    if file_format != "json.gz":
        raise ValueError("Checkpoint format must be json.gz or bin.gz.")
    data = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return gzip.compress(data.encode("utf-8"), compresslevel=1, mtime=0)
