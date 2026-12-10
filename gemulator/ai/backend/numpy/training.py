"""Batched NumPy and BLAS training for the entity model."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import isfinite, sqrt

import numpy as np

from gemulator.ai.backend.numpy.inference import (
    attention_probabilities,
    entity_target_features,
    entity_variant_features,
    forward_entities,
    target_adjustments,
    variant_logits,
)
from gemulator.ai.mcts.board import entity_inputs
from gemulator.ai.mcts.checkpoint import read_state
from gemulator.ai.mcts.features import _RESOURCE_ENTITIES, _layout, target_entity, variant_entity
from gemulator.ai.mcts.model import AFFINES, EMBEDDINGS, POLICY_AFFINES, TENSOR_SHAPES, ModelWeights

_RESOURCES = np.asarray(_RESOURCE_ENTITIES, dtype=np.intp)


def initialize(seed, checkpoint=None):
    if checkpoint is not None:
        model = ModelWeights.from_dict(read_state(checkpoint))
        weights = {name: np.asarray(value, dtype=np.float32) for name, value in model.entity.items()}
        heads = {
            name: np.asarray(value[0] if name.endswith(".bias") else value, dtype=np.float32)
            for name, value in model.state.items()
        }
        return weights, heads

    rng = np.random.default_rng(seed)
    heads = {}
    for name, (inputs, outputs) in POLICY_AFFINES.items():
        bound = 1 / sqrt(inputs)
        heads[name + ".weight"] = rng.uniform(-bound, bound, (outputs, inputs)).astype(np.float32)
        heads[name + ".bias"] = np.zeros(outputs, dtype=np.float32)
    weights = {}
    for name, shape in TENSOR_SHAPES.items():
        if name in EMBEDDINGS:
            values = rng.standard_normal(shape, dtype=np.float32) * 0.02
        elif name.endswith(".bias"):
            values = np.zeros(shape, dtype=np.float32)
        elif name[:-7] not in AFFINES:
            values = np.ones(shape, dtype=np.float32)
        elif len(shape) == 2:
            _, input_width = shape
            bound = 1 / sqrt(input_width)
            values = rng.uniform(-bound, bound, shape).astype(np.float32)
        else:
            raise ValueError(f"Expected a matrix shape for {name}.")
        weights[name] = values
    return weights, heads


def export_model(weights, heads):
    return ModelWeights(
        {name: value.tolist() for name, value in weights.items()},
        {name: [value.tolist()] if name.endswith(".bias") else value.tolist() for name, value in heads.items()},
    ).to_dict()


class Dataset:
    def __init__(self, count):
        self.count = count
        self.inputs = None
        self.examples = []

    def append(self, state, example):
        matrices = entity_inputs(state)
        if self.inputs is None:
            self.inputs = tuple(np.empty((self.count, len(rows), len(rows[0])), dtype=np.float32) for rows in matrices)
        for values, matrix in zip(self.inputs, matrices, strict=True):
            values[len(self.examples)] = matrix
        self.examples.append(example)

    def batch(self, rows):
        if self.inputs is None:
            raise ValueError("Cannot read a batch from an empty dataset.")
        return tuple(values[rows] for values in self.inputs), [self.examples[row] for row in rows]


class AdamW:
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate
        self.moments = {}

    def step(self, parameters, gradients):
        norm = sqrt(sum(float(np.vdot(gradient, gradient)) for gradient in gradients.values()))
        if not isfinite(norm):
            raise ValueError("Training produced a nonfinite gradient.")
        clip = min(1.0, 3.0 / (norm + 1e-6))
        for name, gradient in gradients.items():
            value = parameters[name]
            if name not in self.moments:
                self.moments[name] = np.zeros_like(value), np.zeros_like(value), 0
            first, second, steps = self.moments[name]
            steps += 1
            if clip != 1.0:
                gradient = gradient * clip
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * np.square(gradient)
            value *= 1.0 - self.learning_rate * 0.0001
            value -= (self.learning_rate / (1.0 - 0.9**steps)) * first / (np.sqrt(second) / sqrt(1.0 - 0.999**steps) + 1e-8)
            self.moments[name] = first, second, steps


def _route(features):
    refs, deltas = zip(*features, strict=True)
    return np.asarray(refs, dtype=np.intp), np.asarray(deltas, dtype=np.float32)


def _policy_batch(tape, examples, context, vectors, weights, heads):
    kind_mask = np.zeros((len(examples), 3), dtype=bool)
    slot_rows, target_ids, target_owners, slot_kinds = [], [], [], []
    target_routes, leaves_to_slot, labels, ranges = [], [], [], []
    variants = ([], [], [])
    group, offset = 0, 0
    for row, (noble_rows, actions, policy, _value) in enumerate(examples):
        groups, variants_layout = _layout(actions)
        slots_for_target = {}
        for kind, slots in groups:
            normalized_kind = min(kind, 2)
            kind_mask[row, normalized_kind] = True
            for target, leaves in slots:
                slot = len(target_ids)
                slots_for_target[target] = slot
                slot_rows.append(row)
                target_ids.append(target if kind < 3 else 0)
                target_owners.append(group)
                slot_kinds.append(normalized_kind)
                target_routes.append(target_entity(target))
                leaves_to_slot.extend((offset + leaf, slot) for leaf in leaves)
            group += 1
        for kind, target, leaves in variants_layout:
            variants[kind].append(
                (
                    row,
                    slots_for_target[target],
                    [(offset + leaf, variant_entity(actions[leaf], noble_rows)) for leaf in leaves],
                )
            )
        labels.extend(policy)
        ranges.append((offset, offset + len(actions)))
        offset += len(actions)

    category = tape.masked_logs(tape.affine(context, heads, "output_layers_PI.4"), kind_mask)
    rows, kinds = np.asarray(slot_rows, dtype=np.intp), np.asarray(slot_kinds, dtype=np.intp)
    target_inputs = tape.routed_features(vectors, rows, *_route(target_routes))
    targets = tape.affine(context, heads, "policy_targets")[rows, np.asarray(target_ids, dtype=np.intp)]
    targets = targets + target_adjustments(target_inputs, kinds, weights)
    conditional = tape.segment_logs(targets, np.asarray(target_owners, dtype=np.intp), group)
    target_log = category[rows, kinds] + conditional
    by_leaf = np.empty(len(labels), dtype=np.intp)
    for leaf, slot in leaves_to_slot:
        by_leaf[leaf] = slot
    output = target_log[by_leaf]
    for kind, batch in zip(("buy", "reserve", "take"), variants, strict=True):
        if not batch:
            continue
        rows, slots, options = zip(*batch, strict=True)
        rows, slots = np.asarray(rows, dtype=np.intp), np.asarray(slots, dtype=np.intp)
        leaves, routes, owners = [], [], []
        for owner, choices in enumerate(options):
            for leaf, route in choices:
                leaves.append(leaf)
                routes.append(route)
                owners.append(owner)
        owners = np.asarray(owners, dtype=np.intp)
        variant_inputs = tape.routed_features(vectors, rows[owners], *_route(routes), variant=True)
        scores = variant_logits(
            context[rows],
            target_inputs[slots],
            variant_inputs,
            owners,
            heads,
            kind,
            tape,
            linear=tape.affine,
            relu=tape.relu,
        )
        output = tape.index_add(output, leaves, tape.segment_logs(scores, owners, len(batch)))
    return output, np.asarray(labels, dtype=np.float32), ranges


def _batch(inputs, examples, weights, heads, gradient_divisor):
    training = bool(gradient_divisor)
    tape = Tape(training)
    parameters = {name: tape.record(value) for name, value in weights.items()}
    policy = {name: tape.record(value) for name, value in heads.items()}
    context, value, vectors = forward_entities(inputs, parameters, tape, operations=tape)
    logs, labels, ranges = _policy_batch(tape, examples, context, vectors, parameters, policy)
    expected = np.asarray([row[-1] for row in examples], dtype=np.float32)
    error = array(value) - np.stack((expected, -expected), axis=1)
    count = len(examples)
    log_probs = array(logs)
    metrics = {
        "policy_cross_entropy": -float(np.dot(labels, log_probs)) / count,
        "value_mse": float(np.mean(error * error)),
    }
    gradients = {}
    if training:
        tape.backward(((logs, -labels / gradient_divisor), (value, error / gradient_divisor)))
        gradients = {name: tensor.grad for name, tensor in (parameters | policy).items() if tensor.grad is not None}
    else:
        entropy = -float(np.dot(labels, np.log(np.maximum(labels, 1e-30)))) / count
        metrics.update(
            policy_kl=metrics["policy_cross_entropy"] - entropy,
            top1=sum(int(log_probs[left:right].argmax() == labels[left:right].argmax()) for left, right in ranges) / count,
            value_mae=float(np.mean(np.abs((array(value)[:, 0] - array(value)[:, 1]) / 2 - expected))),
        )
    return metrics, gradients


class Trainer:
    """Run independent parts of a batch with single-threaded BLAS, then apply one AdamW step."""

    def __init__(self, weights, heads, learning_rate, threads):
        self.weights, self.heads = weights, heads
        self.parameters = weights | heads
        self.optimizer = AdamW(learning_rate)
        self.threads = threads
        self.pool = ThreadPoolExecutor(threads)

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self.pool.shutdown(cancel_futures=True)

    def resume_bytes(self, metadata, best):
        state = {f"weight/{name}": value for name, value in self.parameters.items()}
        for name, (first, second, steps) in self.optimizer.moments.items():
            state[f"first/{name}"] = first
            state[f"second/{name}"] = second
            state[f"step/{name}"] = np.asarray(steps)
        buffer = BytesIO()
        np.savez(
            buffer,
            **state,
            metadata=np.asarray(json.dumps(dict(metadata, rate=self.optimizer.learning_rate), allow_nan=False)),
            best=np.frombuffer(best or b"", dtype=np.uint8),
        )
        return buffer.getvalue()

    def restore(self, state):
        for name, value in self.parameters.items():
            np.copyto(value, state[f"weight/{name}"], casting="no")
            if f"step/{name}" in state:
                self.optimizer.moments[name] = (
                    state[f"first/{name}"],
                    state[f"second/{name}"],
                    state[f"step/{name}"].item(),
                )
        metadata = json.loads(state["metadata"].item())
        self.optimizer.learning_rate = metadata["rate"]
        return metadata, state["best"].tobytes()

    def batch(self, data, rows, *, training):
        count = len(rows)
        # Small shards spend more time building policy routes than running matrix operations.
        jobs = min(self.threads, max(1, count // 16))
        divisor = count if training else 0

        def evaluate(part):
            inputs, examples = data.batch(part)
            metrics, gradients = _batch(inputs, examples, self.weights, self.heads, divisor)
            return len(part), metrics, gradients

        if jobs == 1:
            _, metrics, gradients = evaluate(rows)
        else:
            shards = [rows[i * count // jobs : (i + 1) * count // jobs] for i in range(jobs)]
            metrics = {}
            gradients = {}
            for size, report, partial in self.pool.map(evaluate, shards):
                for name, value in report.items():
                    metrics[name] = metrics.get(name, 0.0) + value * (size / count)
                for name, value in partial.items():
                    if name in gradients:
                        gradients[name] = gradients[name] + value
                    else:
                        gradients[name] = value
        if training:
            self.optimizer.step(self.parameters, gradients)
        return metrics


def read_fit_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(archive["metadata"].item()), dict(archive)


def array(value):
    return value.value if isinstance(value, Tensor) else value


def _accumulate(tensor, gradient):
    if isinstance(tensor, Tensor):
        tensor.grad = gradient if tensor.grad is None else tensor.grad + gradient


def _unbroadcast(gradient, shape):
    if gradient.shape == shape:
        return gradient
    offset = gradient.ndim - len(shape)
    axes = tuple(range(offset)) + tuple(offset + i for i, size in enumerate(shape) if size == 1)
    return gradient.sum(axis=axes, keepdims=True).reshape(shape)


class Tensor:
    """An array with a recorded vector-Jacobian product."""

    __slots__ = ("tape", "value", "grad", "back")
    __array_priority__ = 1000

    def __init__(self, tape, value, back):
        self.tape, self.value, self.back = tape, value, back
        self.grad = None

    @property
    def shape(self):
        return self.value.shape

    def __getitem__(self, index):
        def backward(gradient):
            full = np.zeros_like(self.value)
            parts = index if isinstance(index, tuple) else (index,)
            if any(isinstance(part, np.ndarray) for part in parts):
                np.add.at(full, index, gradient)
            else:
                full[index] = gradient
            _accumulate(self, full)

        return self.tape.record(self.value[index], backward)

    def reshape(self, *shape):
        return self.tape.record(self.value.reshape(*shape), lambda gradient: _accumulate(self, gradient.reshape(self.shape)))

    def __add__(self, other):
        rhs = array(other)

        def backward(gradient):
            _accumulate(self, _unbroadcast(gradient, self.shape))
            if isinstance(other, Tensor):
                _accumulate(other, _unbroadcast(gradient, other.shape))

        return self.tape.record(self.value + rhs, backward)

    __radd__ = __add__

    def __mul__(self, other):
        rhs = array(other)

        def backward(gradient):
            _accumulate(self, _unbroadcast(gradient * rhs, self.shape))
            if isinstance(other, Tensor):
                _accumulate(other, _unbroadcast(gradient * self.value, other.shape))

        return self.tape.record(self.value * rhs, backward)

    def sum(self, axis):
        return self.tape.record(
            self.value.sum(axis=axis),
            lambda gradient: _accumulate(self, np.broadcast_to(np.expand_dims(gradient, axis), self.shape)),
        )

    def __rmatmul__(self, coefficients):
        # Card and noble links are constant, small matrices with one row per entity.
        return self.tape.record(
            coefficients @ self.value,
            lambda gradient: _accumulate(self, coefficients.swapaxes(-1, -2) @ gradient),
        )


class Tape:
    def __init__(self, training):
        self.training = training
        self.nodes = []

    def record(self, value, backward=None):
        if not self.training:
            return value
        node = Tensor(self, value, backward)
        self.nodes.append(node)
        return node

    def backward(self, outputs):
        for tensor, gradient in outputs:
            _accumulate(tensor, gradient)
        # Leaf gradients remain available for the optimizer. Release intermediates as they are used.
        while self.nodes:
            node = self.nodes.pop()
            if node.back is not None:
                backward, node.back = node.back, None
                if node.grad is not None:
                    backward(node.grad)
                    node.grad = None

    def concatenate(self, inputs, axis):
        values = tuple(map(array, inputs))
        output = np.concatenate(values, axis=axis)
        if not self.training or not any(isinstance(x, Tensor) for x in inputs):
            return output

        def backward(gradient):
            start = 0
            for part, data in zip(inputs, values, strict=True):
                end = start + data.shape[axis]
                if isinstance(part, Tensor):
                    index = [slice(None)] * gradient.ndim
                    index[axis] = slice(start, end)
                    _accumulate(part, gradient[tuple(index)])
                start = end

        return self.record(output, backward)

    def affine(self, x, weights, name):
        weight, bias = weights[name + ".weight"], weights[name + ".bias"]
        source, matrix = array(x), array(weight)
        # Flatten the entity axis so BLAS handles the whole batch in one call.
        rows = source.reshape(-1, source.shape[-1])
        output = rows @ matrix.T
        output += array(bias)

        def backward(gradient):
            change = gradient.reshape(-1, matrix.shape[0])
            _accumulate(weight, change.T @ rows)
            _accumulate(bias, change.sum(axis=0))
            if isinstance(x, Tensor):
                _accumulate(x, (change @ matrix).reshape(source.shape))

        return self.record(output.reshape((*source.shape[:-1], matrix.shape[0])), backward)

    def norm(self, x, weight, bias):
        source, gamma = array(x), array(weight)
        normalized = source - source.mean(axis=-1, keepdims=True)
        variance = np.einsum("...i,...i->...", normalized, normalized)[..., None] / source.shape[-1]
        inv_scale = 1 / np.sqrt(variance + 1e-5)
        normalized *= inv_scale

        def backward(gradient):
            rows = gradient.reshape(-1, gradient.shape[-1])
            _accumulate(weight, np.einsum("ij,ij->j", rows, normalized.reshape(rows.shape)))
            _accumulate(bias, rows.sum(axis=0))
            scaled = gradient * gamma
            projection = np.einsum("...i,...i->...", scaled, normalized)[..., None] / source.shape[-1]
            scaled -= scaled.mean(axis=-1, keepdims=True)
            scaled -= projection * normalized
            scaled *= inv_scale
            _accumulate(x, scaled)

        output = normalized * gamma
        output += array(bias)
        return self.record(output, backward)

    def gelu(self, x):
        source = array(x)
        square = source * source
        # (1 + tanh(z))/2 is sigmoid(2z). The exp kernel runs on float32 SIMD.
        factor = 1.5957691216057308
        gate = square * 0.044715
        gate += 1.0
        gate *= source
        gate *= -factor
        np.clip(gate, -80.0, 80.0, out=gate)
        np.exp(gate, out=gate)
        gate += 1.0
        np.reciprocal(gate, out=gate)

        def backward(gradient):
            slope = square * 0.134145
            slope += 1.0
            slope *= source
            slope *= factor
            slope *= 1.0 - gate
            slope *= gate
            slope += gate
            slope *= gradient
            _accumulate(x, slope)

        return self.record(source * gate, backward)

    def relu(self, x, _xp):
        source = array(x)
        return self.record(np.maximum(source, 0), lambda gradient: _accumulate(x, gradient * (source > 0)))

    def tanh(self, x):
        output = np.tanh(array(x))
        return self.record(output, lambda gradient: _accumulate(x, gradient * (1.0 - output * output)))

    def attend(self, qkv, mask):
        source = array(qkv)
        batch, entities, _, heads, width = source.shape
        q, k, v = np.ascontiguousarray(source.transpose(2, 0, 3, 1, 4))
        probabilities = attention_probabilities(q, k, mask, np)
        output = (probabilities @ v).swapaxes(1, 2).reshape(batch, entities, heads * width)

        def backward(gradient):
            change = gradient.reshape(batch, entities, heads, width).swapaxes(1, 2)
            logits_grad = change @ v.swapaxes(-1, -2)
            logits_grad -= (logits_grad * probabilities).sum(axis=-1, keepdims=True)
            logits_grad *= probabilities
            logits_grad *= width**-0.5
            result = np.empty_like(source)
            result[:, :, 0] = (logits_grad @ k).swapaxes(1, 2)
            result[:, :, 1] = (logits_grad.swapaxes(-1, -2) @ q).swapaxes(1, 2)
            result[:, :, 2] = (probabilities.swapaxes(-1, -2) @ change).swapaxes(1, 2)
            _accumulate(qkv, result)

        return self.record(output, backward)

    def routed_features(self, vectors, rows, refs, deltas, *, variant=False):
        source = array(vectors)
        route = entity_variant_features if variant else entity_target_features
        output = route(source, rows, refs, deltas, np)
        width = source.shape[-1]

        def backward(gradient):
            selected = refs >= 0
            changed, colors = deltas.nonzero()
            direct = gradient[:, :width]
            exchange = gradient[:, width : 2 * width] if variant else direct
            result = np.zeros_like(source)
            np.add.at(result, (rows[selected], refs[selected]), direct[selected])
            np.add.at(result, (rows[changed], _RESOURCES[colors]), exchange[changed] * deltas[changed, colors, None])
            _accumulate(vectors, result)

        return self.record(output, backward)

    def masked_logs(self, x, mask):
        logits = np.where(mask, array(x), -np.inf)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        scores = np.exp(shifted)
        mass = scores.sum(axis=-1, keepdims=True)

        def backward(gradient):
            _accumulate(x, gradient - scores / mass * gradient.sum(axis=-1, keepdims=True))

        return self.record(shifted - np.log(mass), backward)

    def segment_logs(self, x, owners, count):
        logits = array(x)
        maxima = np.full(count, -np.inf, dtype=np.float32)
        np.maximum.at(maxima, owners, logits)
        shifted = logits - maxima[owners]
        scores = np.exp(shifted)
        mass = np.bincount(owners, weights=scores, minlength=count).astype(np.float32)[owners]

        def backward(gradient):
            total = np.bincount(owners, weights=gradient, minlength=count).astype(np.float32)[owners]
            _accumulate(x, gradient - scores / mass * total)

        return self.record(shifted - np.log(mass), backward)

    def index_add(self, x, indices, other):
        output = array(x).copy()
        output[indices] += array(other)

        def backward(gradient):
            _accumulate(x, gradient)
            _accumulate(other, gradient[indices])

        return self.record(output, backward)
