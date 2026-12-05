"""NumPy inference with the same weights as the standard-library model."""

import os
from functools import lru_cache

from gemulator.ai.mcts.board import COLUMNS, ROWS


@lru_cache(maxsize=1)
def load_numpy():
    # The trainer already parallelizes games across processes.
    for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(setting, "1")
    try:
        import numpy
    except ImportError as error:
        raise ValueError("MCTS's numpy backend requires NumPy. Run uv sync --extra speedup.") from error
    return numpy


def board_array(boards):
    np = load_numpy()
    if not boards or any(len(board) != ROWS * COLUMNS for board in boards):
        raise ValueError("MCTS expects one or more flat 56×7 boards.")
    if all(isinstance(board, bytes) for board in boards):
        encoded = np.frombuffer(b"".join(boards), dtype=np.int8)
    else:
        encoded = np.asarray([np.frombuffer(board, dtype=np.int8) if isinstance(board, bytes) else board
                              for board in boards])
    return encoded.reshape(-1, ROWS, COLUMNS)


def condition_rows(rows, columns, features):
    np = load_numpy()
    indices = np.asarray(columns, dtype=np.intp)
    return np.concatenate((rows[:, indices], np.asarray(features, dtype=np.float64).T), axis=0), indices


def relu(rows):
    return load_numpy().maximum(rows, 0)


def _dense(layer):
    np = load_numpy()
    return (np.asarray(layer.weight.rows, dtype=np.float64).T,
            np.asarray(layer.bias.rows[0], dtype=np.float64))


def _normalization(norm):
    np = load_numpy()
    scale = np.asarray(norm.weight.rows[0]) / np.sqrt(np.asarray(norm.var) + 1e-5)
    offset = np.asarray(norm.bias.rows[0]) - np.asarray(norm.mean) * scale
    return scale[:, None], offset[:, None]


def _normalized_linear(layer, norm):
    np = load_numpy()
    scale, offset = _normalization(norm)
    return np.asarray(layer.weight.rows, dtype=np.float64) * scale, offset


class _Residual:
    def __init__(self, source):
        np = load_numpy()
        self.expand = _normalized_linear(source.expand, source.expand_norm)
        self.depth = np.asarray(source.depth.weight.rows, dtype=np.float64).T
        self.depth_norm = _normalization(source.depth_norm)
        self.squeeze = _dense(source.squeeze)
        self.excite = _dense(source.excite)
        self.project = _normalized_linear(source.project, source.project_norm)
        self.head = source.use_max

    def __call__(self, source):
        np = load_numpy()
        weight, shift = self.expand
        hidden = weight @ source + shift
        if self.head:
            hidden *= np.clip((hidden + 3) / 6, 0, 1)
        else:
            np.maximum(hidden, 0, out=hidden)
        scale, offset = self.depth_norm
        hidden = (hidden @ self.depth) * scale + offset
        if self.head:
            hidden *= np.clip((hidden + 3) / 6, 0, 1)
            pooled = hidden.max(axis=2)
        else:
            np.maximum(hidden, 0, out=hidden)
            pooled = hidden.mean(axis=2)
        weight, shift = self.squeeze
        gate = np.maximum(pooled @ weight + shift, 0)
        weight, shift = self.excite
        hidden *= np.clip((gate @ weight + shift + 3) / 6, 0, 1)[:, :, None]
        weight, shift = self.project
        return source + (weight @ hidden + shift)


class Inference:
    """Pack immutable inference tensors, folding each affine normalization."""

    def __init__(self, model):
        self.first = _normalized_linear(model.first, model.first_norm)
        self.trunk = _Residual(model.trunk)
        self.policy, self.value = _Residual(model.pi_block), _Residual(model.v_block)
        self.policy_dense = _dense(model.pi_dense)
        self.value_dense, self.value_out = _dense(model.v_dense), _dense(model.v_out)
        self.heads = {model.pi_out: _dense(model.pi_out), model.targets: _dense(model.targets)}
        self.heads.update((layer, _dense(layer)) for layers in model.variants for layer in layers)

    def linear(self, layer, rows):
        weight, bias = self.heads[layer]
        return (rows.T @ weight + bias).T

    def trunk_output(self, boards):
        weight, shift = self.first
        return self.trunk(weight @ board_array(boards) + shift)

    def policy_input(self, trunk):
        return self.policy(trunk).reshape(-1, ROWS * COLUMNS)

    def policy_features(self, trunk):
        np = load_numpy()
        weight, shift = self.policy_dense
        return np.maximum(self.policy_input(trunk) @ weight + shift, 0).T

    def values(self, trunk):
        np = load_numpy()
        weight, shift = self.value_dense
        value = self.value(trunk).reshape(-1, ROWS * COLUMNS) @ weight + shift
        value = np.where(value > 0, value, value * 0.01)
        weight, shift = self.value_out
        return np.tanh(value @ weight + shift)
