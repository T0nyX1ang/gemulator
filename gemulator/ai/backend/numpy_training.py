"""Float64 operations for the shared MCTS training graph."""

from contextlib import contextmanager

from gemulator.ai.backend.numpy_inference import board_array, condition_rows, load_numpy
from gemulator.ai.mcts.board import COLUMNS, ROWS


def board_rows(boards):
    return board_array(boards).transpose(1, 0, 2).reshape(ROWS, -1)


def depth_layout(rows):
    return rows.reshape(len(rows), -1, COLUMNS).transpose(2, 0, 1).reshape(COLUMNS, -1)


def channel_layout(rows, batch):
    return rows.reshape(COLUMNS, -1, batch).transpose(1, 2, 0).reshape(-1, batch * COLUMNS)


def head_layout(rows):
    return rows.reshape(len(rows), -1, COLUMNS).transpose(0, 2, 1).reshape(len(rows) * COLUMNS, -1)


def unflatten(rows):
    return rows.reshape(-1, COLUMNS, rows.shape[1]).transpose(0, 2, 1).reshape(len(rows) // COLUMNS, -1)


def zeros_like(rows):
    return load_numpy().zeros_like(rows)


def gradient_array(rows):
    return load_numpy().asarray(rows)


def condition(source, columns, features):
    np = load_numpy()
    rows, indices = condition_rows(source.rows, columns, features)
    width = len(source.rows)

    def backward(gradient):
        expanded = np.zeros_like(source.rows)
        np.add.at(expanded.T, indices, gradient[:width].T)
        source.add_gradient(expanded)

    return rows, backward


@contextmanager
def parameter_arrays(model):
    """Keep weights as arrays during optimization, restoring stored lists afterward."""
    np = load_numpy()
    parameters = tuple(parameter for parameter in model._parameters.values() if isinstance(parameter.rows, list))
    try:
        for parameter in parameters:
            parameter.rows = np.asarray(parameter.rows, dtype=np.float64)
        yield
    finally:
        for parameter in parameters:
            if not isinstance(parameter.rows, list):
                parameter.rows = parameter.rows.tolist()


def linear(layer, source):
    np = load_numpy()
    x = source.rows
    weight = np.asarray(layer.weight.rows, dtype=np.float64)
    rows = weight @ x
    if layer.bias is not None:
        rows += np.asarray(layer.bias.rows, dtype=np.float64).T

    def backward(gradient):
        layer.weight.add_gradient(gradient @ x.T)
        if layer.bias is not None:
            layer.bias.add_gradient(gradient.sum(axis=1)[None, :])
        if source.backward is not None:
            source.add_gradient(weight.T @ gradient)

    return rows, backward


def normalize(layer, source):
    np = load_numpy()
    rows = source.rows
    width = rows.shape[1]
    gamma = np.asarray(layer.weight.rows, dtype=np.float64).T
    beta = np.asarray(layer.bias.rows, dtype=np.float64).T
    center = rows.mean(axis=1, keepdims=True)
    centered = rows - center
    squares = (centered * centered).sum(axis=1, keepdims=True)
    inverse = 1 / np.sqrt(squares / width + 1e-5)
    unit = centered * inverse
    scale = gamma * inverse
    layer.batches[0] += 1
    layer.mean[:] = (0.9 * np.asarray(layer.mean) + 0.1 * center[:, 0]).tolist()
    layer.var[:] = (0.9 * np.asarray(layer.var) + 0.1 * squares[:, 0] / (width - 1)).tolist()

    def backward(gradient):
        shift = gradient.sum(axis=1, keepdims=True)
        gain = (gradient * unit).sum(axis=1, keepdims=True)
        layer.weight.add_gradient(gain.T)
        layer.bias.add_gradient(shift.T)
        source.add_gradient(scale * (gradient - shift / width - (gain / width) * unit))

    return gamma * unit + beta, backward


def activate(source, name):
    np = load_numpy()
    rows = source.rows
    if name == "relu":
        values, derivative = np.maximum(rows, 0), rows > 0
    elif name == "leaky":
        positive = rows > 0
        values, derivative = np.where(positive, rows, rows * 0.01), np.where(positive, 1.0, 0.01)
    else:
        gate = np.clip((rows + 3) / 6, 0, 1)
        if name == "sigmoid":
            values, derivative = gate, ((rows > -3) & (rows < 3)) * (1 / 6)
        else:
            values = rows * gate
            derivative = np.where(rows < -3, 0.0, np.where(rows > 3, 1.0, rows / 3 + 0.5))

    return values, lambda gradient: source.add_gradient(gradient * derivative)


def pool(source, use_max):
    np = load_numpy()
    rows = source.rows.reshape(len(source.rows), -1, COLUMNS)
    if use_max:
        indices = rows.argmax(axis=2, keepdims=True)
        values = np.take_along_axis(rows, indices, axis=2)[:, :, 0]

        def backward(gradient):
            expanded = np.zeros(rows.shape, dtype=np.float64)
            np.put_along_axis(expanded, indices, gradient[:, :, None], axis=2)
            source.add_gradient(expanded.reshape(source.rows.shape))
    else:
        values = rows.mean(axis=2)

        def backward(gradient):
            source.add_gradient(np.repeat(gradient / COLUMNS, COLUMNS, axis=1))

    return values, backward


def scale(source, gate):
    rows = source.rows.reshape(*gate.rows.shape, COLUMNS)
    factors = gate.rows[:, :, None]

    def backward(gradient):
        expanded = gradient.reshape(rows.shape)
        source.add_gradient((expanded * factors).reshape(source.rows.shape))
        gate.add_gradient((expanded * rows).sum(axis=2))

    return (rows * factors).reshape(source.rows.shape), backward


def dropout(source, probability, rng, factor):
    np = load_numpy()
    rows = source.rows
    # Keep the same random stream and board order as the list implementation.
    mask = np.fromiter((rng.random() >= probability for _ in range(rows.size)),
                       dtype=np.bool_, count=rows.size).reshape(rows.shape)
    factors = mask * factor
    return rows * factors, lambda gradient: source.add_gradient(gradient * factors)


def adamw_update(rows, gradient, moments, rate, beta1, beta2, correction1, correction2, decay):
    np = load_numpy()
    gradient = np.asarray(gradient, dtype=np.float64)
    first, second = moments if moments is not None else (np.zeros_like(gradient), np.zeros_like(gradient))
    first = beta1 * first + (1 - beta1) * gradient
    second = beta2 * second + (1 - beta2) * gradient * gradient
    updated = np.asarray(rows, dtype=np.float64) * decay
    updated -= rate * (first / correction1) / (np.sqrt(second / correction2) + 1e-8)
    return (updated.tolist() if isinstance(rows, list) else updated), (first, second)
