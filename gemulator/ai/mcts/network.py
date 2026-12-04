"""Shared two-player MCTS weights and training graph."""

import math
import random
from dataclasses import dataclass
from operator import itemgetter, mul

from .board import COLUMNS, ROWS
from .checkpoint import read_state

_SIZE = ROWS * COLUMNS
_SIGNED = tuple(range(128)) + tuple(range(-128, 0))
_SUMPROD = getattr(math, "sumprod", None)


def _dot(left, right):
    return _SUMPROD(left, right) if _SUMPROD is not None else sum(map(mul, left, right))


def _row_products(left, right):
    if _SUMPROD is not None:
        return [[_SUMPROD(row, column) for column in right] for row in left]
    return [[sum(map(mul, row, column)) for column in right] for row in left]


def _inference_products(left, right):
    """Use shorter dot products for the board input and sparse activations."""
    if len(left) < 32 or len(left[0]) < 32:
        return _row_products(left, right)
    width = len(left[0])
    columns = []
    for column in right:
        zeros = column.count(0)
        if zeros * 3 < width or width - zeros < 2:
            columns.append((None, column))
        else:
            indices = [i for i, value in enumerate(column) if value]
            columns.append((itemgetter(*indices), tuple(column[i] for i in indices)))
    if all(select is None for select, _ in columns):
        return _row_products(left, right)
    return [[_dot(row if select is None else select(row), values) for select, values in columns] for row in left]


def _products_in_order(*pairs):
    return tuple(_row_products(left, right) for left, right in pairs)


class _TrainingTape(list):
    def __init__(self, products, vectorized):
        super().__init__()
        self.products = _products_in_order if products is None else products
        self.vectorized = vectorized


class _Tensor:
    __slots__ = ("backward", "gradient", "rows")

    def __init__(self, rows, tape=None, backward=None):
        self.rows = rows
        self.gradient = None
        self.backward = backward if tape is not None else None
        if tape is not None and backward is not None:
            tape.append(self)

    def add_gradient(self, gradient):
        if self.gradient is None:
            self.gradient = gradient
        elif isinstance(gradient, list):
            self.gradient = [[a + b for a, b in zip(previous, current)]
                             for previous, current in zip(self.gradient, gradient)]
        else:
            self.gradient = self.gradient + gradient


class _Linear:
    def __init__(self, model, name, inputs, outputs, *, bias=True):
        bound = inputs ** -0.5
        draw = model._rng.uniform
        self.weight = model._parameter(name + ".weight", [[draw(-bound, bound) for _ in range(inputs)] for _ in range(outputs)])
        self.bias = model._parameter(name + ".bias", [[draw(-bound, bound) for _ in range(outputs)]]) if bias else None

    def __call__(self, source, tape):
        if tape is not None and tape.vectorized is not None:
            rows, backward = tape.vectorized.linear(self, source)
            return _Tensor(rows, tape, backward)
        x, w = source.rows, self.weight.rows
        columns = list(zip(*x))
        products = None if tape is None else tape.products
        if products is None:
            rows = _inference_products(w, columns)
        else:
            rows, = products((w, columns))
        if self.bias is not None:
            rows = [[value + bias for value in row] for row, bias in zip(rows, self.bias.rows[0])]
        if tape is None:
            return _Tensor(rows)

        def backward(gradient):
            pairs = [(gradient, x)]
            if source.backward is not None:
                pairs.append((list(zip(*w)), list(zip(*gradient))))
            weights, *inputs = products(*pairs)
            self.weight.add_gradient(weights)
            if self.bias is not None:
                self.bias.add_gradient([[sum(row) for row in gradient]])
            if inputs:
                source.add_gradient(inputs[0])

        return _Tensor(rows, tape, backward)


class _Norm:
    def __init__(self, model, name, channels):
        self.weight = model._parameter(name + ".weight", [[1.0] * channels])
        self.bias = model._parameter(name + ".bias", [[0.0] * channels])
        self.mean = model._buffer(name + ".running_mean", [0.0] * channels)
        self.var = model._buffer(name + ".running_var", [1.0] * channels)
        self.batches = model._buffer(name + ".num_batches_tracked", [0])

    def __call__(self, source, tape):
        if tape is not None and tape.vectorized is not None:
            rows, backward = tape.vectorized.normalize(self, source)
            return _Tensor(rows, tape, backward)
        epsilon = 1e-5
        gamma, beta = self.weight.rows[0], self.bias.rows[0]
        mean, var = self.mean, self.var
        if tape is None:
            scales = [g / math.sqrt(v + epsilon) for g, v in zip(gamma, var)]
            offsets = [b - m * scale for b, m, scale in zip(beta, mean, scales)]
            return _Tensor([[p * scale + offset for p in row]
                            for row, scale, offset in zip(source.rows, scales, offsets)])

        width = len(source.rows[0])
        self.batches[0] += 1
        normalized, scales, output = [], [], []
        for i, row in enumerate(source.rows):
            center = sum(row) / width
            centered = [p - center for p in row]
            squares = _dot(centered, centered)
            inv = 1 / math.sqrt(squares / width + epsilon)
            mean[i] = 0.9 * mean[i] + 0.1 * center
            var[i] = 0.9 * var[i] + 0.1 * squares / (width - 1)
            unit = [p * inv for p in centered]
            normalized.append(unit)
            scales.append(gamma[i] * inv)
            output.append([gamma[i] * p + beta[i] for p in unit])

        def backward(gradient):
            dg = [_dot(row, unit) for row, unit in zip(gradient, normalized)]
            db = [sum(row) for row in gradient]
            self.weight.add_gradient([dg])
            self.bias.add_gradient([db])
            source.add_gradient([
                [scale * (p - shift - gain * u) for p, u in zip(row, unit)]
                for row, unit, scale, shift, gain in zip(gradient, normalized, scales,
                                                         (v / width for v in db), (v / width for v in dg))
            ])

        return _Tensor(output, tape, backward)


def _relu(x):
    return x if x > 0 else 0.0


def _hard_sigmoid(x):
    if x <= -3:
        return 0.0
    if x >= 3:
        return 1.0
    return (x + 3) / 6


def _hard_swish(x):
    return x * _hard_sigmoid(x)


_ACTIVATIONS = {
    "relu": (_relu, lambda x: float(x > 0)),
    "leaky": (lambda x: x if x > 0 else x * 0.01, lambda x: 1.0 if x > 0 else 0.01),
    "sigmoid": (_hard_sigmoid, lambda x: 1 / 6 if -3 < x < 3 else 0.0),
    "swish": (_hard_swish, lambda x: 0.0 if x < -3 else 1.0 if x > 3 else x / 3 + 0.5),
}


def _activate(source, name, tape):
    if tape is not None and tape.vectorized is not None:
        rows, backward = tape.vectorized.activate(source, name)
        return _Tensor(rows, tape, backward)
    fn, derivative = _ACTIVATIONS[name]
    rows = [[fn(value) for value in row] for row in source.rows]

    def backward(gradient):
        source.add_gradient([[g * derivative(p) for g, p in zip(diff, row)] for diff, row in zip(gradient, source.rows)])

    return _Tensor(rows, tape, backward)


def _add(left, right, tape):
    def backward(gradient):
        left.add_gradient(gradient)
        right.add_gradient(gradient)

    if tape is not None and tape.vectorized is not None:
        return _Tensor(left.rows + right.rows, tape, backward)
    return _Tensor([[a + b for a, b in zip(lrow, rrow)] for lrow, rrow in zip(left.rows, right.rows)], tape, backward)


def _reorder(source, mapper, inverse, tape):
    return _Tensor(mapper(source.rows), tape, lambda gradient: source.add_gradient(inverse(gradient)))


def _depth_layout(rows):
    if isinstance(rows, list):
        return [[value for row in rows for value in row[i::COLUMNS]] for i in range(COLUMNS)]
    return rows.reshape(len(rows), -1, COLUMNS).transpose(2, 0, 1).reshape(COLUMNS, -1)


def _channel_layout(rows, batch):
    if isinstance(rows, list):
        return [[row[i] for i in range(start, start + batch) for row in rows]
                for start in range(0, len(rows[0]), batch)]
    return rows.reshape(COLUMNS, -1, batch).transpose(1, 2, 0).reshape(-1, batch * COLUMNS)


def _head_layout(rows):
    if isinstance(rows, list):
        return [row[i::COLUMNS] for row in rows for i in range(COLUMNS)]
    return rows.reshape(len(rows), -1, COLUMNS).transpose(0, 2, 1).reshape(len(rows) * COLUMNS, -1)


def _unflatten(rows):
    if isinstance(rows, list):
        return [[value for column in zip(*rows[i:i + COLUMNS]) for value in column]
                for i in range(0, len(rows), COLUMNS)]
    return rows.reshape(-1, COLUMNS, rows.shape[1]).transpose(0, 2, 1).reshape(len(rows) // COLUMNS, -1)


def _pool(source, use_max, tape):
    if tape is not None and tape.vectorized is not None:
        rows, backward = tape.vectorized.pool(source, use_max)
        return _Tensor(rows, tape, backward)
    rows = source.rows
    starts = range(0, len(rows[0]), COLUMNS)
    if tape is None and use_max:
        return _Tensor([[max(row[start:start + COLUMNS]) for start in starts] for row in rows])
    indices = [[max(range(start, start + COLUMNS), key=row.__getitem__) for start in starts]
               for row in rows] if use_max else None
    output = [[row[i] for i in offsets] for row, offsets in zip(rows, indices)] if use_max else [
        [sum(row[start:start + COLUMNS]) / COLUMNS for start in starts] for row in rows
    ]

    def backward(gradient):
        if use_max:
            values = [[0.0] * len(rows[0]) for _ in rows]
            for result, offsets, diff in zip(values, indices, gradient):
                for i, value in zip(offsets, diff):
                    result[i] = value
        else:
            values = [[value / COLUMNS for value in row for _ in range(COLUMNS)] for row in gradient]
        source.add_gradient(values)

    return _Tensor(output, tape, backward)


def _scale(source, gate, tape):
    if tape is not None and tape.vectorized is not None:
        rows, backward = tape.vectorized.scale(source, gate)
        return _Tensor(rows, tape, backward)
    rows = [[value * factors[i // COLUMNS] for i, value in enumerate(row)]
            for row, factors in zip(source.rows, gate.rows)]

    def backward(gradient):
        source.add_gradient([[g * factors[i // COLUMNS] for i, g in enumerate(row)]
                             for row, factors in zip(gradient, gate.rows)])
        starts = range(0, len(rows[0]), COLUMNS)
        gate.add_gradient([[_dot(row[i:i + COLUMNS], diff[i:i + COLUMNS]) for i in starts]
                           for row, diff in zip(source.rows, gradient)])

    return _Tensor(rows, tape, backward)


class _Residual:
    def __init__(self, model, name, *, head):
        expanded = ROWS * 3
        self.use_max = head
        self.activation = "swish" if head else "relu"
        self.expand = _Linear(model, name + ".expand.linear", ROWS, expanded, bias=False)
        self.expand_norm = _Norm(model, name + ".expand.norm", expanded)
        self.depth = _Linear(model, name + ".depthwise.linear", COLUMNS, COLUMNS, bias=False)
        self.depth_norm = _Norm(model, name + ".depthwise.norm", expanded)
        self.squeeze = _Linear(model, name + ".se.fc1", expanded, 40)
        self.excite = _Linear(model, name + ".se.fc2", 40, expanded)
        self.project = _Linear(model, name + ".project.linear", expanded, ROWS, bias=False)
        self.project_norm = _Norm(model, name + ".project.norm", ROWS)

    def __call__(self, source, tape):
        x = _activate(self.expand_norm(self.expand(source, tape), tape), self.activation, tape)
        batch = len(x.rows[0]) // COLUMNS

        def restore(rows):
            return _channel_layout(rows, batch)

        depth = self.depth(_reorder(x, _depth_layout, restore, tape), tape)
        x = _reorder(depth, restore, _depth_layout, tape)
        x = _activate(self.depth_norm(x, tape), self.activation, tape)
        pooled = _pool(x, self.use_max, tape)
        gate = _activate(self.squeeze(pooled, tape), "relu", tape)
        gate = _activate(self.excite(gate, tape), "sigmoid", tape)
        return _add(source, self.project_norm(self.project(_scale(x, gate, tape), tape), tape), tape)


def _dropout(source, probability, rng, tape):
    if not probability:
        return source
    factor = 1 / (1 - probability)
    if tape.vectorized is not None:
        rows, backward = tape.vectorized.dropout(source, probability, rng, factor)
        return _Tensor(rows, tape, backward)
    mask = [[factor if rng.random() >= probability else 0.0 for _ in row] for row in source.rows]

    def multiply(rows):
        return [[a * b for a, b in zip(row, factors)] for row, factors in zip(rows, mask)]

    return _Tensor(multiply(source.rows), tape, lambda gradient: source.add_gradient(multiply(gradient)))


def _log_softmax(logits):
    top = max(logits)
    shifted = [value - top for value in logits]
    normalizer = math.log(sum(math.exp(value) for value in shifted))
    return tuple(value - normalizer for value in shifted)


@dataclass(frozen=True, slots=True)
class TrainingExample:
    board: bytes
    actions: tuple[int, ...]
    policy: tuple
    outcome: tuple
    q: tuple


class _Network:
    """Shared MCTS board, policy features, and value layers."""

    policy_width = 81

    def __init__(self, *, seed=None, dropout=0.403, backend="python"):
        if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("MCTS dropout must be in [0, 1).")
        if backend not in ("python", "numpy"):
            raise ValueError("MCTS backend must be python or numpy.")
        self.dropout = dropout
        self.backend = backend
        self._inference = None
        if backend == "numpy":
            from ._numpy import load_numpy
            load_numpy()
        self._rng = random.Random(seed)
        self._parameters, self._buffers = {}, {}
        self.first = _Linear(self, "first_layer.linear", ROWS, ROWS, bias=False)
        self.first_norm = _Norm(self, "first_layer.norm", ROWS)
        self.trunk = _Residual(self, "trunk.0", head=False)
        self.pi_block = _Residual(self, "output_layers_PI.0", head=True)
        self.v_block = _Residual(self, "output_layers_V.0", head=True)
        self.pi_dense = _Linear(self, "output_layers_PI.2", _SIZE, self.policy_width)
        self._init_policy_output()
        self.v_dense = _Linear(self, "output_layers_V.2", _SIZE, 2)
        self.v_out = _Linear(self, "output_layers_V.4", 2, 2)
        del self._rng

    def _init_policy_output(self):
        self.pi_out = _Linear(self, "output_layers_PI.4", self.policy_width, self.action_size)

    def _parameter(self, name, rows):
        parameter = _Tensor(rows)
        self._parameters[name] = parameter
        return parameter

    def _buffer(self, name, values):
        self._buffers[name] = values
        return values

    def _trunk_output(self, boards, tape=None):
        if not boards or any(len(board) != _SIZE for board in boards):
            raise ValueError("MCTS expects one or more flat 56×7 boards.")
        if tape is not None and tape.vectorized is not None:
            from ._numpy import board_array

            rows = board_array(boards).transpose(1, 0, 2).reshape(ROWS, -1)
        else:
            decoded = [tuple(map(_SIGNED.__getitem__, board)) if isinstance(board, bytes) else board for board in boards]
            rows = [[value for board in decoded for value in board[i:i + COLUMNS]] for i in range(0, _SIZE, COLUMNS)]
        first = self.first(_Tensor(rows), tape)
        return self.trunk(self.first_norm(first, tape), tape)

    def _policy_input(self, trunk, tape=None):
        return _reorder(self.pi_block(trunk, tape), _head_layout, _unflatten, tape)

    def _policy_features(self, trunk, tape=None):
        policy = self._policy_input(trunk, tape)
        return _activate(self.pi_dense(policy, tape), "relu", tape)

    def _value_logits(self, trunk, tape=None):
        value = _reorder(self.v_block(trunk, tape), _head_layout, _unflatten, tape)
        return self.v_out(_activate(self.v_dense(value, tape), "leaky", tape), tape)

    def predict_actions(self, board, actions):
        prediction, = self.predict_actions_batch(((board, actions),))
        return prediction

    def to_dict(self):
        state = {key: [row.copy() for row in part.rows] if isinstance(part.rows, list) else part.rows.tolist()
                 for key, part in self._parameters.items()}
        state.update({key: [values.copy()] for key, values in self._buffers.items()})
        return {"schema": self.schema, "dropout": self.dropout, "state": state}

    def _load_weights(self, supplied):
        fields = {key: part.rows for key, part in self._parameters.items()}
        fields.update({key: [values] for key, values in self._buffers.items()})
        # Older checkpoints store the fixed-output legality sentinel as a buffer.
        difference = set(fields).symmetric_difference(supplied) - {"lowvalue"}
        if difference:
            raise ValueError(f"Unexpected or missing MCTS weights: {', '.join(sorted(difference))}.")
        for name, source in supplied.items():
            if name == "lowvalue":
                continue
            dest = fields[name]
            if (not isinstance(source, (list, tuple)) or len(source) != len(dest)
                    or any(not isinstance(given, (list, tuple)) or len(given) != len(row)
                           for given, row in zip(source, dest))):
                raise ValueError(f"Invalid MCTS tensor dimensions for {name}.")
            for given, row in zip(source, dest):
                if not all(type(value) in (int, float) and math.isfinite(value) for value in given):
                    raise ValueError(f"Invalid MCTS tensor values for {name}.")
                if name.endswith(".running_var") and any(value < 0 for value in given):
                    raise ValueError(f"Invalid MCTS running variance for {name}.")
                row[:] = given

    @classmethod
    def load(cls, path, *, backend="python"):
        return cls.from_dict(read_state(path), backend=backend)


class AdamW:
    def __init__(self, model, *, beta2=0.999, weight_decay=0.01):
        self.model = model
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.moments = {}
        self.step_number = 0
        self._vector_update = None
        if model.backend == "numpy":
            from ._numpy import adamw_update
            self._vector_update = adamw_update

    def step(self, rate, beta1):
        self.model._inference = None
        self.step_number += 1
        beta2 = self.beta2
        correction1 = 1 - beta1 ** self.step_number
        correction2 = 1 - beta2 ** self.step_number
        complement1, complement2 = 1 - beta1, 1 - beta2
        decay = 1 - rate * self.weight_decay
        for name, parameter in self.model._parameters.items():
            if parameter.gradient is None:
                continue
            if self._vector_update is not None:
                updated, moments = self._vector_update(
                    parameter.rows, parameter.gradient, self.moments.get(name),
                    rate, beta1, beta2, correction1, correction2, decay)
                parameter.rows[:] = updated
                self.moments[name] = moments
                parameter.gradient = None
                continue
            first, second = self.moments.get(name, (None, None))
            if first is None:
                first = [[0.0] * len(row) for row in parameter.rows]
                second = [[0.0] * len(row) for row in parameter.rows]
                self.moments[name] = first, second
            for row, grad, mean, square in zip(parameter.rows, parameter.gradient, first, second):
                for i, delta in enumerate(grad):
                    mean[i] = beta1 * mean[i] + complement1 * delta
                    square[i] = beta2 * square[i] + complement2 * delta * delta
                    denominator = math.sqrt(square[i] / correction2) + 1e-8
                    row[i] = row[i] * decay - rate * (mean[i] / correction1) / denominator
            parameter.gradient = None
