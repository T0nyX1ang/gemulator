"""Batched entity-network inference using NumPy."""

import os
import sys
from functools import cache, lru_cache

from gemulator.ai.canonical import ordered_actions, restore_priors
from gemulator.ai.mcts.board import (
    _CARD_INPUTS,
    CARD_STARTS,
    COLOR_STARTS,
    GLOBAL_INPUTS,
    LEVEL_STARTS,
    deck_inputs,
    encode_entity_board,
    entity_inputs,
    noble_entities,
)
from gemulator.ai.mcts.features import _NOBLE_TARGET, _RESOURCE_ENTITIES, _layout, target_entity, variant_entity
from gemulator.ai.mcts.model import _HEAD_WIDTH, BLOCKS, HEADS, WIDTH, ModelWeights
from gemulator.ai.mcts.policy import _action_probabilities

ENTITY_COUNT = 30
_CARD_BATCH = 8


@cache
def load_numpy(threads=None):
    if "numpy" not in sys.modules:
        for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            if threads is None:
                os.environ.setdefault(setting, "1")
            else:
                os.environ[setting] = str(threads)
    try:
        import numpy
    except ImportError as error:
        raise ValueError("The NumPy backend requires NumPy. Run uv sync --extra speedup.") from error
    return numpy


@cache
def _input_tables():
    np = load_numpy()
    ids = {card: i for i, card in enumerate(_CARD_INPUTS)}
    cards = tuple(np.asarray(rows, dtype=np.float32) for rows in zip(*_CARD_INPUTS.values(), strict=True))
    starts = COLOR_STARTS + tuple(level + offset for offset in (1, 20, 35) for level in LEVEL_STARTS)
    colors = np.arange(5)[:, None] + starts
    return ids, cards, colors


def _card_indices(positions, np):
    ids = _input_tables()[0]
    return np.asarray([[ids[state[i : i + 8]] for i in CARD_STARTS] for state, _, _ in positions])


def _batch_inputs(positions, np, indices=None):
    """Gather the fixed card rows once per batch, preserving scalar feature rounding."""
    states = [state for state, _, _ in positions]
    if len(states) == 1:
        # predict_encoded also accepts external, non-catalog features.
        return tuple(np.asarray((rows,), dtype=np.float32) for rows in entity_inputs(states[0]))
    _, table, color_indices = _input_tables()
    if indices is None:
        indices = _card_indices(positions, np)
    costs, bonuses, cards = (rows[indices] for rows in table)
    # Subtract the two players' deficits before converting to FP32, just as
    # entity_inputs does in the scalar encoder.
    raw = np.asarray(states, dtype=np.float64)
    nobles = raw[:, 177:195].astype(np.float32).reshape(len(states), 3, 6)
    requirements = np.ascontiguousarray(nobles[:, :, 1:])
    resources = raw[:, color_indices]
    colors = np.empty((len(states), 5, 50), dtype=np.float32)
    colors[:, :, :5] = resources[:, :, :5]
    colors[:, :, 5:23] = costs.swapaxes(1, 2)
    colors[:, :, 23:41] = bonuses.swapaxes(1, 2)
    colors[:, :, 41:44] = requirements.swapaxes(1, 2)
    colors[:, :, 44:47] = resources[:, :, 5:8]
    colors[:, :, 47:] = resources[:, :, 8:11] - resources[:, :, 11:14]
    decks = np.asarray([deck_inputs(state) for state in states], dtype=np.float32)
    principal = np.ascontiguousarray(raw[:, GLOBAL_INPUTS], dtype=np.float32)[:, None, :]
    return colors, cards, costs, bonuses, nobles, requirements, decks, principal


def affine(x, weights, name):
    matrix = weights[name + ".weight"]
    if x.ndim > 2:
        # Share the weight matrix across all entities and leaves in one GEMM.
        result = x.reshape(-1, x.shape[-1]) @ matrix.T
        result = result.reshape(*x.shape[:-1], matrix.shape[0])
    else:
        result = x @ matrix.T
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
    width = x.shape[-1]
    centered = x - x.sum(axis=-1, keepdims=True) / width
    scale = xp.sqrt((centered * centered).sum(axis=-1, keepdims=True) / width + 1e-5)
    centered /= scale
    centered *= weights[name + ".weight"]
    centered += weights[name + ".bias"]
    return centered


def _gelu(x, xp):
    # The input is a private affine result. Keep the FP32 operation order.
    gate = 0.044715 * x
    gate *= x
    gate *= x
    gate += x
    gate *= 0.7978845608028654
    xp.tanh(gate, out=gate)
    gate += 1.0
    x *= 0.5
    gate *= x
    return gate


def attention_probabilities(q, k, mask, xp):
    probability = q @ k.swapaxes(-1, -2)
    probability *= _HEAD_WIDTH**-0.5
    # A missing card or noble is masked for every attention head and query.
    # Write those columns only instead of broadcasting a full boolean mask.
    rows, columns = xp.nonzero(~mask[:, 0, 0, :])
    probability[rows, :, :, columns] = -float("inf")
    probability -= probability.max(axis=-1, keepdims=True)
    xp.exp(probability, out=probability)
    probability /= probability.sum(axis=-1, keepdims=True)
    return probability


def _card_projections(weights, np):
    """Precompute only the fixed part of each catalog card for a full batch."""
    features = _input_tables()[1][2]
    distinct, ids = np.unique(features, axis=0, return_inverse=True)
    # Keep every row in its original GEMM position. BLAS tail kernels can
    # round differently even for identical features in the same matrix.
    shape = (_CARD_BATCH, len(CARD_STARTS))
    slots = np.arange(_CARD_BATCH * len(CARD_STARTS)).reshape(shape)
    projections = np.empty((len(distinct), slots.size, WIDTH), dtype=features.dtype)
    for i, feature in enumerate(distinct):
        cards = np.broadcast_to(feature, (*shape, len(feature))).copy()
        hidden = _gelu(affine(cards, weights, "card.in"), np)
        vectors = affine(hidden, weights, "card.out")
        _add_zones(vectors, weights["card_zone"])
        projections[i] = vectors.reshape(-1, WIDTH)
    return projections, ids.reshape(-1), slots


def _add_zones(vectors, zones):
    vectors[:, :3] += zones[0]
    vectors[:, 3:6] += zones[1]
    vectors[:, 6:] += zones[2]


def forward_entities(inputs, weights, xp, *, operations=None, output_mask=None, projected_cards=None):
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
    if projected_cards is not None:
        card_vectors = projected_cards
    elif operations is None:
        card_vectors = encode(card, "card")
        _add_zones(card_vectors, zones)
    else:
        card_vectors = encode(card, "card")
        own = card_vectors[:, :3] + zones[0]
        opponent = card_vectors[:, 3:6] + zones[1]
        market = card_vectors[:, 6:] + zones[2]
        card_vectors = xp.concatenate((own, opponent, market), axis=1)
    card_vectors += linear(costs @ hues, "card_cost")
    card_vectors += linear(bonuses @ hues, "card_bonus")
    cards = norm(card_vectors, "card.norm")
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
    selected = None
    for layer in range(BLOCKS):
        name = f"attention.{layer}."
        z = norm(x, name + "norm1")
        qkv = linear(z, name + "qkv").reshape(batch, entities, 3, HEADS, _HEAD_WIDTH)
        attended = attend(qkv, mask)
        if layer == BLOCKS - 1 and output_mask is not None and not output_mask.all():
            # All keys and values are available to attention. Only the final
            # residual and feed-forward outputs can be skipped safely.
            selected = xp.nonzero(output_mask)
            x = x[selected]
            attended = attended[selected]
        x += linear(attended, name + "project")
        z = norm(x, name + "norm2")
        x += linear(activation(linear(z, name + "expand")), name + "contract")
    normalized = norm(x, "attention.norm")
    action_vectors = linear(normalized, "policy_entities")
    if selected is None:
        summary = normalized[:, 0]
    else:
        summary = normalized[selected[1] == 0]
        restored = xp.zeros((batch, entities, action_vectors.shape[-1]), dtype=action_vectors.dtype)
        restored[selected] = action_vectors
        action_vectors = restored
    value = norm(activation(linear(summary, "value_in")), "value.norm")
    value = activation(linear(value, "value_hidden"))
    return summary, xp.tanh(linear(value, "value_out")), action_vectors


def _entity_components(vectors, rows, refs, deltas):
    selected = vectors[rows, refs] * (refs >= 0)[:, None]
    colors = vectors[:, _RESOURCE_ENTITIES]
    if len(vectors) > 1:
        colors = colors[rows]
    exchange = (deltas[:, None, :] @ colors)[:, 0, :]
    return selected, exchange


def entity_target_features(vectors, rows, refs, deltas, xp):
    selected, exchange = _entity_components(vectors, rows, refs, deltas)
    return xp.concatenate((selected + exchange, deltas), axis=-1)


def entity_variant_features(vectors, rows, refs, deltas, xp):
    selected, exchange = _entity_components(vectors, rows, refs, deltas)
    return xp.concatenate((selected, exchange, deltas), axis=-1)


@cache
def _target_table(dtype):
    np = load_numpy()
    refs, deltas = zip(*(target_entity(i) for i in range(_NOBLE_TARGET + 1)), strict=True)
    return np.asarray(refs), np.asarray(deltas, dtype=dtype)


@lru_cache(maxsize=1024)
def _policy_routes(actions, noble_rows, dtype):
    """Cache the NumPy indices and resource offsets for repeated legal action sets."""
    np = load_numpy()
    groups, layouts = _layout(actions)
    targets = [target for _, slots in groups for target, _ in slots]

    def inputs(routes):
        refs, deltas = zip(*routes, strict=True)
        return np.zeros(len(refs), dtype=np.intp), np.asarray(refs), np.asarray(deltas, dtype=dtype)

    kinds = np.asarray([kind for kind, slots in groups for _ in slots])
    indices = np.asarray(targets)
    refs, deltas = _target_table(dtype)
    # Sorted buy/reserve targets refer to entities. Only the pickup suffix
    # has resource offsets, so the two contributions never overlap.
    entities = refs[indices]
    entities = entities[entities >= 0]
    target_inputs = entities, deltas[indices]
    variants = ([], [], [])
    if layouts:
        target_rows = {target: row for row, target in enumerate(targets)}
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
    needed = np.zeros(ENTITY_COUNT, dtype=bool)
    needed[list(_RESOURCE_ENTITIES)] = True
    needed[entities] = True
    for _, _, _, _, (_, refs, _) in routes:
        needed[refs[refs >= 0]] = True
    return groups, target_inputs, kinds, indices, tuple(routes), needed


class NumPyModel(ModelWeights):
    """An entity trunk with action scores conditioned on its attended tokens."""

    backend = "numpy"

    def __init__(self, entity, state):
        super().__init__(entity, state)
        self._entity_arrays = self._policy_arrays = None
        self._cached_batch = None
        self._card_table = None

    def enable_batch_cache(self):
        # Runtime checkpoints are fixed. Keep the entire ordered batch as the
        # key: changing the matrix shape can change FP32 rounding and visits.
        self._cached_batch = lru_cache(maxsize=256)(self._predict_encoded_batch)

    def predict_position(self, board, actions, slots):
        return self.predict_encoded(encode_entity_board(board), noble_entities(board, slots), actions)

    def predict_encoded(self, state, action_context, actions):
        canonical, order = ordered_actions(actions)
        predictions = self._predict_encoded_batch(((state, action_context, canonical),))
        if not predictions:
            raise RuntimeError("Expected a prediction for the encoded position.")
        priors, values = predictions[0]
        return restore_priors(priors, order), values

    def predict_batch(self, positions):
        batch, orders = [], []
        for board, actions, slots in positions:
            canonical, order = ordered_actions(actions)
            batch.append((encode_entity_board(board), noble_entities(board, slots), canonical))
            orders.append(order)
        batch = tuple(batch)
        if not batch:
            return ()
        if self._cached_batch is not None and len(batch) <= 8:
            predicted = self._cached_batch(batch)
        else:
            predicted = self._predict_encoded_batch(batch)
        return tuple(
            (restore_priors(priors, order), values) for (priors, values), order in zip(predicted, orders, strict=True)
        )

    def _predict_encoded_batch(self, positions):
        np = load_numpy()
        if self._entity_arrays is None:
            self._entity_arrays = {key: np.asarray(value, dtype=np.float32) for key, value in self.entity.items()}
        indices = projected_cards = None
        if len(positions) == _CARD_BATCH:
            if self._card_table is None:
                self._card_table = _card_projections(self._entity_arrays, np)
            table, ids, slots = self._card_table
            indices = _card_indices(positions, np)
            # Advanced indexing returns a private copy for the dynamic additions.
            projected_cards = table[ids[indices], slots]
        inputs = _batch_inputs(positions, np, indices)
        dtype = inputs[0].dtype
        routing = tuple(
            None if len(actions) == 1 else _policy_routes(actions, tuple(context), dtype) for _, context, actions in positions
        )
        output_mask = np.zeros((len(positions), ENTITY_COUNT), dtype=bool)
        output_mask[:, 0] = True
        for i, route in enumerate(routing):
            if route is not None:
                output_mask[i] = route[-1]
        hidden, values, vectors = forward_entities(
            inputs, self._entity_arrays, np, output_mask=output_mask, projected_cards=projected_cards
        )
        results = []
        for i, ((_, action_context, actions), route) in enumerate(zip(positions, routing, strict=True)):
            row = slice(i, i + 1)
            priors = (
                (1.0,)
                if route is None
                else self._entity_priors(
                    hidden[row],
                    vectors[row],
                    action_context,
                    actions,
                    np,
                    routing=route,
                )
            )
            results.append((priors, tuple(values[i].tolist())))
        return tuple(results)

    def _entity_priors(self, hidden, vectors, noble_rows, actions, np, *, routing=None):
        if self._policy_arrays is None:
            self._policy_arrays = {
                key: np.asarray(rows[0] if key.endswith(".bias") else rows, dtype=np.float32)
                for key, rows in self.state.items()
            }
        weights = self._policy_arrays
        if routing is None:
            routing = _policy_routes(actions, tuple(noble_rows), vectors.dtype)
        groups, target_inputs, kinds, indices, routes, _ = routing
        refs, deltas = target_inputs
        split = len(refs)
        width = vectors.shape[-1]
        features = np.empty((len(indices), width + deltas.shape[1]), dtype=vectors.dtype)
        if split:
            features[:split, :width] = vectors[0, refs]
        if split < len(indices):
            colors = vectors[0, _RESOURCE_ENTITIES]
            features[split:, :width] = (deltas[split:, None, :] @ colors)[:, 0, :]
        features[:, width:] = deltas
        target_scores = affine(hidden, weights, "policy_targets")[0]
        if groups[0][0] < 3:
            target_scores[indices] += target_adjustments(features, kinds, self._entity_arrays)

        scores = np.zeros(len(actions), dtype=np.float32)
        for kind, rows, leaves, owners, variant_inputs in routes:
            variant_rows, variant_refs, variant_tokens = variant_inputs
            variants_in = entity_variant_features(vectors, variant_rows, variant_refs, variant_tokens, np)
            contexts = hidden if len(rows) == 1 else np.broadcast_to(hidden, (len(rows), hidden.shape[1]))
            scores[leaves] = variant_logits(contexts, features[rows], variants_in, owners, weights, kind, np)
        category = affine(hidden, weights, "output_layers_PI.4")[0]
        return _action_probabilities(groups, category, target_scores, scores)
