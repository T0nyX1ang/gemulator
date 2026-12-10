"""The entity model and shared forward equations for inference and training."""

from functools import lru_cache
from math import isfinite

from gemulator.ai.backend._numpy.inference import load_numpy
from gemulator.ai.mcts import action_ids
from gemulator.ai.mcts.board import encode_entity_board, entity_inputs, noble_entities
from gemulator.ai.mcts.features import (
    _HIDDEN,
    _MAIN_TARGETS,
    ACTION_WIDTH,
    ENTITY_POLICY_STRUCTURE,
    ENTITY_TARGET_FEATURES,
    ENTITY_VARIANT_FEATURES,
    _layout,
    entity_target_features,
    entity_variant_features,
    target_entity,
    variant_entity,
)
from gemulator.ai.mcts.policy import _action_probabilities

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


def affine(x, weights, name):
    result = x @ weights[name + ".weight"].T
    result += weights[name + ".bias"]
    return result


def _relu(x, xp):
    return xp.where(x > 0, x, 0.0)


def target_adjustments(features, kinds, weights):
    return (features * weights["policy_entity_targets.weight"][kinds]).sum(axis=-1) + weights["policy_entity_targets.bias"][
        kinds
    ]


def variant_logits(context, targets, variants, owners, weights, kind, xp, *, linear=affine, relu=_relu):
    prefix = f"policy_variants.{kind}."
    conditioned = relu(linear(xp.concatenate((context, targets), axis=-1), weights, prefix + "context"), xp)
    hidden = relu(linear(xp.concatenate((conditioned[owners], variants), axis=-1), weights, prefix + "hidden"), xp)
    return linear(hidden, weights, prefix + "output")[:, 0]


def _norm(x, weights, name, xp):
    centered = x - x.mean(axis=-1, keepdims=True)
    scale = xp.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
    centered /= scale
    centered *= weights[name + ".weight"]
    centered += weights[name + ".bias"]
    return centered


def _gelu(x, xp):
    # Reuse the buffer without changing the FP32 operation order.
    gate = 0.044715 * x
    gate *= x
    gate *= x
    gate += x
    gate *= 0.7978845608028654
    xp.tanh(gate, out=gate)
    gate += 1.0
    gate *= 0.5 * x
    return gate


def attention_probabilities(q, k, mask, xp):
    probability = q @ k.swapaxes(-1, -2)
    probability *= _HEAD_WIDTH**-0.5
    xp.copyto(probability, -float("inf"), where=~mask)
    probability -= probability.max(axis=-1, keepdims=True)
    xp.exp(probability, out=probability)
    probability /= probability.sum(axis=-1, keepdims=True)
    return probability


def forward_entities(inputs, weights, xp, *, operations=None):
    """Map 30 entities into a global context, two values, and action entity vectors."""
    color, card, costs, bonuses, noble, requirements, decks, principal = inputs

    if operations is None:

        def linear(x, name):
            return affine(x, weights, name)

        def norm(x, name):
            return _norm(x, weights, name, xp)

        def activation(x):
            return _gelu(x, xp)

        def attend(qkv, mask):
            batch, entities, _, _, _ = qkv.shape
            q, k, v = (qkv[:, :, i].swapaxes(1, 2) for i in range(3))
            return (attention_probabilities(q, k, mask, xp) @ v).swapaxes(1, 2).reshape(batch, entities, WIDTH)
    else:

        def linear(x, name):
            return operations.affine(x, weights, name)

        def norm(x, name):
            return operations.norm(x, weights[name + ".weight"], weights[name + ".bias"])

        activation = operations.gelu
        attend = operations.attend

    def encode(x, name):
        return linear(activation(linear(x, name + ".in")), name + ".out")

    hues = norm(encode(color, "color"), "color.norm")
    zones = weights["card_zone"]
    card_vectors = encode(card, "card")
    own = card_vectors[:, :3] + zones[0]
    opponent = card_vectors[:, 3:6] + zones[1]
    market = card_vectors[:, 6:] + zones[2]
    cards = norm(
        xp.concatenate((own, opponent, market), axis=1)
        + linear(costs @ hues, "card_cost")
        + linear(bonuses @ hues, "card_bonus"),
        "card.norm",
    )
    nobles = norm(
        encode(noble, "noble") + linear(requirements @ hues, "noble_requirement"),
        "noble.norm",
    )
    deck_tokens = encode(decks, "deck") + weights["deck_level"]
    global_token = encode(principal, "global") + weights["global_token"]
    x = xp.concatenate((global_token, hues, cards, nobles, deck_tokens), axis=1)
    mask = xp.concatenate(
        (principal[:, :, 0] >= 0, color[:, :, 0] >= 0, card[:, :, 0] > 0, noble[:, :, 0] > 0, decks[:, :, 0] >= 0),
        axis=1,
    )[:, None, None, :]
    batch, entities, _ = x.shape
    for layer in range(BLOCKS):
        name = f"attention.{layer}."
        z = norm(x, name + "norm1")
        qkv = linear(z, name + "qkv").reshape(batch, entities, 3, HEADS, _HEAD_WIDTH)
        attended = attend(qkv, mask)
        x = x + linear(attended, name + "project")
        z = norm(x, name + "norm2")
        x = x + linear(activation(linear(z, name + "expand")), name + "contract")
    normalized = norm(x, "attention.norm")
    summary = normalized[:, 0]
    action_vectors = linear(normalized, "policy_entities")
    value = norm(activation(linear(summary, "value_in")), "value.norm")
    value = activation(linear(value, "value_hidden"))
    return summary, xp.tanh(linear(value, "value_out")), action_vectors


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


@lru_cache(maxsize=512)
def _policy_routes(actions, noble_rows, dtype):
    """Cache the NumPy indices and resource offsets for repeated legal action sets."""
    np = load_numpy()
    groups, layouts = _layout(actions)
    targets = [(kind, target) for kind, slots in groups for target, _ in slots]
    target_rows = {target: row for row, (_, target) in enumerate(targets)}

    def inputs(routes):
        refs, deltas = zip(*routes, strict=True)
        return np.zeros(len(refs), dtype=np.intp), np.asarray(refs), np.asarray(deltas, dtype=dtype)

    target_inputs = inputs(target_entity(target) for _, target in targets)
    kinds, indices = map(np.asarray, zip(*targets, strict=True))
    variants = ([], [], [])
    for kind, target, leaves in layouts:
        variants[kind].append((target_rows[target], leaves))
    routes = []
    for kind, options in zip(("buy", "reserve", "take"), variants, strict=True):
        if options:
            rows = np.asarray([row for row, _ in options])
            leaves = np.asarray([leaf for _, choices in options for leaf in choices])
            owners = np.repeat(np.arange(len(options)), [len(choices) for _, choices in options])
            variant_inputs = inputs(variant_entity(actions[leaf], noble_rows) for leaf in leaves)
            routes.append((kind, rows, leaves, owners, variant_inputs))
    return groups, target_inputs, kinds, indices, tuple(routes)


class EntityModel:
    """An entity trunk with action scores conditioned on its attended tokens."""

    schema = "gemulator-entity-3"
    backend = "numpy"

    def __init__(self, entity, state):
        self.entity = entity
        self.state = state
        self._entity_arrays = self._policy_arrays = None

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

    def predict_position(self, board, actions, slots):
        return self.predict_encoded(encode_entity_board(board), noble_entities(board, slots), actions)

    def predict_encoded(self, state, action_context, actions):
        return self._predict_encoded_batch(((state, action_context, actions),))[0]

    def predict_batch(self, positions):
        return self._predict_encoded_batch(
            tuple((encode_entity_board(board), noble_entities(board, slots), actions) for board, actions, slots in positions)
        )

    def _predict_encoded_batch(self, positions):
        if not positions:
            return ()
        np = load_numpy()
        if self._entity_arrays is None:
            self._entity_arrays = {key: np.asarray(value, dtype=np.float32) for key, value in self.entity.items()}
        matrices = zip(*(entity_inputs(state) for state, _, _ in positions), strict=True)
        inputs = tuple(np.asarray(matrix, dtype=np.float32) for matrix in matrices)
        hidden, values, vectors = forward_entities(inputs, self._entity_arrays, np)
        results = []
        for i, (_, action_context, actions) in enumerate(positions):
            row = slice(i, i + 1)
            priors = (1.0,) if len(actions) == 1 else self._entity_priors(hidden[row], vectors[row], action_context, actions, np)
            results.append((priors, tuple(values[i].tolist())))
        return tuple(results)

    def _entity_priors(self, hidden, vectors, noble_rows, actions, np):
        if self._policy_arrays is None:
            self._policy_arrays = {
                key: np.asarray(rows[0] if key.endswith(".bias") else rows, dtype=np.float32)
                for key, rows in self.state.items()
            }
        weights = self._policy_arrays
        groups, target_inputs, kinds, indices, routes = _policy_routes(actions, tuple(noble_rows), vectors.dtype)
        features = entity_target_features(vectors, *target_inputs, np)
        target_scores = affine(hidden, weights, "policy_targets")[0]
        if groups[0][0] < 3:
            target_scores[indices] += target_adjustments(features, kinds, self._entity_arrays)

        scores = np.zeros(len(actions), dtype=np.float32)
        for kind, rows, leaves, owners, variant_inputs in routes:
            variants_in = entity_variant_features(vectors, *variant_inputs, np)
            contexts = np.broadcast_to(hidden, (len(rows), hidden.shape[1]))
            scores[leaves] = variant_logits(contexts, features[rows], variants_in, owners, weights, kind, np)
        category = affine(hidden, weights, "output_layers_PI.4")[0]
        return _action_probabilities(groups, category, target_scores, scores)
