"""Training samples, gradient computation, and optimizer updates."""

import math
from dataclasses import dataclass

from gemulator.ai.mcts.features import _OTHER, _layout
from gemulator.ai.mcts.network import _products_in_order, _Tensor
from gemulator.ai.mcts.policy import _Column, _conditional_logs, _masked_logs


@dataclass(frozen=True, slots=True)
class TrainingExample:
    board: bytes
    actions: tuple[int, ...]
    policy: tuple
    outcome: tuple
    q: tuple


class _TrainingTape(list):
    def __init__(self, products, vectorized):
        super().__init__()
        self.products = _products_in_order if products is None else products
        self.vectorized = vectorized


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


def _zeros(rows, vectorized):
    return [[0.0] * len(row) for row in rows] if isinstance(rows, list) else vectorized.zeros_like(rows)


def _policy_loss(model, trunk, samples, tape):
    boards, actions = zip(*((sample.board, tuple(sample.actions)) for sample in samples), strict=True)
    layouts = tuple(_layout(legal) for legal in actions)
    for sample in samples:
        if len(sample.actions) != len(sample.policy):
            raise ValueError("Hierarchical MCTS needs a policy target per legal action.")
    hidden = model._policy_features(trunk, tape)
    category, target, variants, outputs = model._heads(boards, actions, layouts, hidden, tape)
    dcategory, dtarget = _zeros(category.rows, tape.vectorized), _zeros(target.rows, tape.vectorized)
    dvariants = [[0.0] * len(legal) for legal in actions]
    loss, scale = 0.0, 1 / len(samples)
    for column, (sample, (groups, _)) in enumerate(zip(samples, layouts, strict=True)):
        expected = sample.policy
        mass = sum(expected)
        for kind, type_log, slots, logs in _conditional_logs(
            groups, tuple(row[column] for row in category.rows), _Column(target.rows, column)
        ):
            slot_masses = [sum(expected[index] for index in leaves) for _, leaves in slots]
            type_mass = sum(slot_masses)
            if kind != _OTHER:
                dcategory[kind][column] = scale * (mass * math.exp(type_log) - type_mass)
            for (group, leaves), target_log, group_mass in zip(slots, logs, slot_masses, strict=True):
                if len(slots) > 1:
                    dtarget[group][column] = scale * (type_mass * math.exp(target_log) - group_mass)
                joint = type_log + target_log
                for index, variant_log in zip(leaves, _masked_logs(variants[column], leaves), strict=True):
                    probability = expected[index]
                    if probability:
                        loss += probability * (math.log(probability) - joint - variant_log)
                    dvariants[column][index] = scale * (group_mass * math.exp(variant_log) - probability)
    category.add_gradient(dcategory)
    target.add_gradient(dtarget)
    for output, locations in outputs:
        gradient = [[dvariants[column][index] for column, index in locations]]
        output.add_gradient(gradient if isinstance(output.rows, list) else tape.vectorized.gradient_array(gradient))
    return loss


def gradients(model, samples, *, q_weight, rng, products=None):
    """Train the shared features and both heads from the same positions."""
    if not samples:
        raise ValueError("MCTS training needs at least one example.")
    boards = tuple(sample.board for sample in samples)
    vectorized = None
    if model.backend == "numpy":
        from gemulator.ai.backend import numpy_training as vectorized

    model._inference = None
    for parameter in model._parameters.values():
        parameter.gradient = None
    tape = _TrainingTape(products, vectorized)
    trunk = model._trunk_output(boards, tape)
    features = _dropout(trunk, model.dropout, rng, tape)
    policy_loss = _policy_loss(model, features, samples, tape)
    logits = model._value_logits(features, tape)
    values = [tuple(map(math.tanh, row)) for row in zip(*logits.rows, strict=True)]
    errors = [
        tuple(
            estimate - (z + q_weight * q) / (1 + q_weight)
            for estimate, z, q in zip(value, sample.outcome, sample.q, strict=True)
        )
        for value, sample in zip(values, samples, strict=True)
    ]
    derivatives = [
        tuple(error * (1 - estimate**2) / len(samples) for error, estimate in zip(row, value, strict=True))
        for row, value in zip(errors, values, strict=True)
    ]
    gradient = list(map(list, zip(*derivatives, strict=True)))
    logits.add_gradient(gradient if vectorized is None else vectorized.gradient_array(gradient))
    for node in reversed(tape):
        if node.gradient is not None:
            node.backward(node.gradient)
    value_loss = sum(0.5 * error**2 for row in errors for error in row)
    return {"policy": policy_loss / len(samples), "value": value_loss / len(samples)}


class AdamW:
    def __init__(self, model, *, beta2=0.999, weight_decay=0.01):
        self.model = model
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.moments = {}
        self.step_number = 0
        self._vector_update = None
        if model.backend == "numpy":
            from gemulator.ai.backend.numpy_training import adamw_update

            self._vector_update = adamw_update

    def step(self, rate, beta1):
        self.model._inference = None
        self.step_number += 1
        beta2 = self.beta2
        correction1 = 1 - beta1**self.step_number
        correction2 = 1 - beta2**self.step_number
        complement1, complement2 = 1 - beta1, 1 - beta2
        decay = 1 - rate * self.weight_decay
        for name, parameter in self.model._parameters.items():
            if parameter.gradient is None:
                continue
            if self._vector_update is not None:
                updated, moments = self._vector_update(
                    parameter.rows,
                    parameter.gradient,
                    self.moments.get(name),
                    rate,
                    beta1,
                    beta2,
                    correction1,
                    correction2,
                    decay,
                )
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
