"""Native checkpoints shared by the game and the trainer."""

import gzip
import json
import sys
from array import array
from math import prod
from pathlib import Path

MODEL_FILENAME = "entity-v3.bin.gz"
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "config" / MODEL_FILENAME
_BINARY_VERSION = -3


def _binary_layout():
    from gemulator.ai.mcts.entity import AFFINES, EMBEDDINGS, NORMS, POLICY_AFFINES, WIDTH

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
    from gemulator.ai.mcts.entity import EntityModel

    packed = array("f")
    packed.frombytes(data)
    if sys.byteorder != "little":
        packed.byteswap()
    if not packed or packed[0] != _BINARY_VERSION:
        raise ValueError("Expected a gemulator-entity-3 FP32 checkpoint.")
    state = EntityModel({}, {}).to_dict()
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


def read_state(path):
    path = Path(path)
    if path.name.endswith(".bin.gz"):
        return _binary_state(gzip.decompress(path.read_bytes()))
    if path.suffix == ".bin":
        return _binary_state(path.read_bytes())
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("Expected a .bin, .bin.gz, .json or .json.gz Gemulator checkpoint.")


def load_model(path):
    from gemulator.ai.mcts.entity import EntityModel

    return EntityModel.from_dict(read_state(path))


def deployment_bytes(path):
    """Use one gzip-compressed FP32 artifact for both runtime packages."""
    if path.name.endswith(".bin.gz"):
        from gemulator.ai.mcts.entity import EntityModel

        data = path.read_bytes()
        EntityModel.from_dict(_binary_state(gzip.decompress(data)))
        return data
    return state_bytes(load_model(path).to_dict(), file_format="bin.gz")


def state_bytes(state, *, file_format="json.gz"):
    if file_format == "bin.gz":
        return gzip.compress(_binary_bytes(state), compresslevel=9, mtime=0)
    if file_format != "json.gz":
        raise ValueError("Checkpoint format must be json.gz or bin.gz.")
    data = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return gzip.compress(data.encode("utf-8"), compresslevel=1, mtime=0)
