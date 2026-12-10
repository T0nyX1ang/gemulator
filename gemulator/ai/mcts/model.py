"""Entity model dimensions and weight validation."""

from math import isfinite

from gemulator.ai.mcts import action_ids
from gemulator.ai.mcts.features import (
    _HIDDEN,
    _MAIN_TARGETS,
    ACTION_WIDTH,
    ENTITY_POLICY_STRUCTURE,
    ENTITY_TARGET_FEATURES,
    ENTITY_VARIANT_FEATURES,
)

ENCODERS = {"color": 50, "card": 8, "noble": 6, "deck": 29, "global": 11}
WIDTH, HEADS, BLOCKS = 96, 4, 3
_HEAD_WIDTH = WIDTH // HEADS
AFFINES = {}
for _name, _inputs in ENCODERS.items():
    AFFINES[f"{_name}.in"] = (_inputs, WIDTH)
    AFFINES[f"{_name}.out"] = (WIDTH, WIDTH)
for _name in ("card_cost", "card_bonus", "noble_requirement"):
    AFFINES[_name] = (WIDTH, WIDTH)
for _block in range(BLOCKS):
    for _name, _shape in {
        "qkv": (WIDTH, 3 * WIDTH),
        "project": (WIDTH, WIDTH),
        "expand": (WIDTH, 3 * WIDTH),
        "contract": (3 * WIDTH, WIDTH),
    }.items():
        AFFINES[f"attention.{_block}.{_name}"] = _shape
AFFINES.update(value_in=(WIDTH, WIDTH), value_hidden=(WIDTH, WIDTH // 2), value_out=(WIDTH // 2, 2))
AFFINES.update(policy_entities=(WIDTH, ACTION_WIDTH), policy_entity_targets=(ENTITY_TARGET_FEATURES, 3))
NORMS = (
    ("color.norm", "card.norm", "noble.norm")
    + tuple(f"attention.{block}.{part}" for block in range(BLOCKS) for part in ("norm1", "norm2"))
    + ("attention.norm", "value.norm")
)
EMBEDDINGS = {"card_zone": (3, WIDTH), "deck_level": (3, WIDTH), "global_token": (1, WIDTH)}


def _tensor_shapes(affines):
    shapes = {
        key: shape
        for name, (inputs, outputs) in affines.items()
        for key, shape in ((name + ".weight", (outputs, inputs)), (name + ".bias", (outputs,)))
    }
    shapes.update({name + suffix: (WIDTH,) for name in NORMS for suffix in (".weight", ".bias")})
    shapes.update(EMBEDDINGS)
    return shapes


TENSOR_SHAPES = _tensor_shapes(AFFINES)


POLICY_WIDTH = WIDTH
POLICY_AFFINES = {"output_layers_PI.4": (POLICY_WIDTH, 3), "policy_targets": (POLICY_WIDTH, _MAIN_TARGETS)}
for _kind in ("buy", "reserve", "take"):
    POLICY_AFFINES.update(
        {
            f"policy_variants.{_kind}.context": (POLICY_WIDTH + ENTITY_TARGET_FEATURES, _HIDDEN),
            f"policy_variants.{_kind}.hidden": (_HIDDEN + ENTITY_VARIANT_FEATURES, _HIDDEN),
            f"policy_variants.{_kind}.output": (_HIDDEN, 1),
        }
    )


def _validate_tensors(tensors, shapes):
    if not isinstance(tensors, dict) or tensors.keys() != shapes.keys():
        raise ValueError("Unexpected or missing entity-model tensors.")
    for name, shape in shapes.items():
        data = tensors[name]
        rows = (data,) if len(shape) == 1 else data
        expected_rows = 1 if len(shape) == 1 else shape[0]
        if (
            not isinstance(data, list)
            or len(rows) != expected_rows
            or any(
                not isinstance(row, list)
                or len(row) != shape[-1]
                or any(type(value) not in (int, float) or not isfinite(value) for value in row)
                for row in rows
            )
        ):
            raise ValueError(f"Invalid entity tensor {name}.")


class ModelWeights:
    """Entity model weights and checkpoint validation."""

    schema = "gemulator-entity-3"

    def __init__(self, entity, state):
        self.entity = entity
        self.state = state

    @classmethod
    def from_dict(cls, state):
        data = state.get("model", state) if isinstance(state, dict) else None
        if (
            not isinstance(data, dict)
            or data.get("schema") != cls.schema
            or data.get("action_encoding") != action_ids.ACTION_ENCODING
            or data.get("policy_structure") != ENTITY_POLICY_STRUCTURE
        ):
            raise ValueError(f"Expected a {cls.schema} checkpoint.")
        _validate_tensors(data.get("entity"), TENSOR_SHAPES)
        policy_shapes = {
            key: shape
            for name, (inputs, outputs) in POLICY_AFFINES.items()
            for key, shape in ((name + ".weight", (outputs, inputs)), (name + ".bias", (1, outputs)))
        }
        _validate_tensors(data.get("state"), policy_shapes)
        return cls(data["entity"], data["state"])

    def to_dict(self):
        return {
            "schema": self.schema,
            "policy_structure": ENTITY_POLICY_STRUCTURE,
            "action_encoding": action_ids.ACTION_ENCODING,
            "entity": self.entity,
            "state": self.state,
        }
