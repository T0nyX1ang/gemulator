"""MCTS policy factored into action types, targets, and complete variants."""

import math

from . import action_ids as ids
from ._numpy import Inference, _dense, load_numpy
from .features import (
    _HIDDEN,
    _MAIN_TARGETS,
    _OTHER,
    _POLICY_STRUCTURE,
    _TARGET_FEATURES,
    _VARIANT_FEATURES,
    _layout,
    _target_features,
    _variant_features,
)
from .network import _activate, _dropout, _Linear, _log_softmax, _Network, _Tensor, _TrainingTape


def _condition(source, columns, features, tape):
    """Concatenate fixed feature rows with context columns, accumulating repeated gradients."""
    width = len(source.rows)
    if isinstance(source.rows, list):
        rows = [[row[i] for i in columns] for row in source.rows]
        rows.extend(map(list, zip(*features, strict=True)))

        def backward(gradient):
            expanded = [[0.0] * len(row) for row in source.rows]
            for result, changes in zip(expanded, gradient[:width], strict=True):
                for i, change in zip(columns, changes, strict=True):
                    result[i] += change
            source.add_gradient(expanded)
    else:
        np = load_numpy()
        indices = np.asarray(columns, dtype=np.intp)
        rows = np.concatenate((source.rows[:, indices], np.asarray(features, dtype=np.float64).T), axis=0)

        def backward(gradient):
            expanded = np.zeros_like(source.rows)
            np.add.at(expanded.T, indices, gradient[:width].T)
            source.add_gradient(expanded)
    return _Tensor(rows, tape, backward)


def _masked_logs(scores, indices):
    if len(indices) == 1:
        return (0.0,)
    return _log_softmax(tuple(scores[i] for i in indices))


def _conditional_logs(groups, category, targets):
    for (kind, slots), type_log in zip(groups, _masked_logs(category, tuple(kind for kind, _ in groups)), strict=True):
        target_logs = _masked_logs(targets, tuple(target for target, _ in slots))
        yield kind, type_log, slots, target_logs


def _zeros(rows):
    return [[0.0] * len(row) for row in rows] if isinstance(rows, list) else load_numpy().zeros_like(rows)


class _HierarchicalInference(Inference):
    def __init__(self, model):
        super().__init__(model)
        self.heads = {model.pi_out: self.policy_out, model.targets: _dense(model.targets)}
        self.heads.update((layer, _dense(layer)) for layers in model.variants for layer in layers)

    def linear(self, layer, source):
        weight, bias = self.heads[layer]
        return _Tensor((source.rows.T @ weight + bias).T)


class Model(_Network):
    """MCTS's 392 → 81 features followed by 3 type scores and conditional action scores."""

    schema = "gemulator-policy-1"
    action_size = 3

    def _init_policy_output(self):
        super()._init_policy_output()
        self.targets = _Linear(self, "policy_targets", self.policy_width, _MAIN_TARGETS)
        self.variants = tuple((
            _Linear(self, f"policy_variants.{kind}.context", self.policy_width + _TARGET_FEATURES, _HIDDEN),
            _Linear(self, f"policy_variants.{kind}.hidden", _HIDDEN + _VARIANT_FEATURES, _HIDDEN),
            _Linear(self, f"policy_variants.{kind}.output", _HIDDEN, 1),
        ) for kind in ("buy", "reserve", "take"))

    def to_dict(self):
        return dict(super().to_dict(), policy_structure=_POLICY_STRUCTURE, action_encoding=ids.ACTION_ENCODING)

    @classmethod
    def from_dict(cls, state, *, backend="python"):
        state = state.get("model", state) if isinstance(state, dict) else state
        if (not isinstance(state, dict) or not isinstance(state.get("state"), dict)
                or state.get("policy_structure") != _POLICY_STRUCTURE or state.get("action_encoding") != ids.ACTION_ENCODING):
            raise ValueError("Unsupported MCTS hierarchical policy or action encoding.")
        model = cls(seed=0, dropout=state.get("dropout", 0.403), backend=backend)
        model._load_weights(state["state"])
        return model

    def _numpy_inference(self):
        if self._inference is None:
            self._inference = _HierarchicalInference(self)
        return self._inference

    def _heads(self, boards, actions, layouts, hidden, tape=None):
        if tape is None and self.backend == "numpy":
            np = load_numpy()
            linear = self._numpy_inference().linear

            def relu(source):
                return _Tensor(np.maximum(source.rows, 0))
        else:
            def linear(layer, source):
                return layer(source, tape)

            def relu(source):
                return _activate(source, "relu", tape)

        categories = linear(self.pi_out, hidden)
        targets = linear(self.targets, hidden)
        batches = ([], [], [])
        for column, (_, variants) in enumerate(layouts):
            for kind, target, leaves in variants:
                batches[kind].append((column, target, leaves))
        scores = [[0.0] * len(legal) for legal in actions]
        outputs = []
        for batch, (context_layer, variant_layer, output_layer) in zip(batches, self.variants, strict=True):
            if not batch:
                continue
            columns, groups, leaves = zip(*batch, strict=True)
            features = [_target_features(boards[column], group) for column, group in zip(columns, groups, strict=True)]
            contexts = relu(linear(context_layer, _condition(hidden, columns, features, tape)))
            owners, variants, locations = [], [], []
            for owner, (column, members) in enumerate(zip(columns, leaves, strict=True)):
                for leaf in members:
                    owners.append(owner)
                    variants.append(_variant_features(boards[column], actions[column][leaf]))
                    locations.append((column, leaf))
            output = linear(output_layer, relu(linear(variant_layer, _condition(contexts, owners, variants, tape))))
            for (column, leaf), logit in zip(locations, output.rows[0], strict=True):
                scores[column][leaf] = logit
            outputs.append((output, locations))
        return categories, targets, scores, outputs

    def predict_actions_batch(self, positions):
        boards, actions = zip(*positions, strict=True)
        actions = tuple(tuple(legal) for legal in actions)
        layouts = tuple(_layout(legal) for legal in actions)
        if self.backend == "numpy":
            inference = self._numpy_inference()
            trunk = inference.trunk_output(boards)
            hidden = _Tensor(inference.policy_features(trunk).T)
            values = inference.values(trunk).tolist()
        else:
            trunk = self._trunk_output(boards)
            hidden = self._policy_features(trunk)
            values = (tuple(map(math.tanh, row)) for row in zip(*self._value_logits(trunk).rows, strict=True))
        category, target, variants, _ = self._heads(boards, actions, layouts, hidden)
        result = []
        for column, ((groups, _), values_row) in enumerate(zip(layouts, values, strict=True)):
            scores = variants[column]
            priors = [0.0] * len(scores)
            for _, type_log, slots, logs in _conditional_logs(groups, tuple(row[column] for row in category.rows),
                                                               _Column(target.rows, column)):
                for (_, leaves), target_log in zip(slots, logs, strict=True):
                    joint = type_log + target_log
                    if len(leaves) == 1:
                        priors[leaves[0]] = math.exp(joint)
                    else:
                        for index, variant_log in zip(leaves, _masked_logs(scores, leaves), strict=True):
                            priors[index] = math.exp(joint + variant_log)
            result.append((tuple(priors), tuple(values_row)))
        return tuple(result)

    def predict_values(self, boards):
        if self.backend == "numpy":
            inference = self._numpy_inference()
            return inference.values(inference.trunk_output(boards)).tolist()
        logits = self._value_logits(self._trunk_output(boards))
        return tuple(tuple(map(math.tanh, row)) for row in zip(*logits.rows, strict=True))

    def _policy_loss(self, trunk, samples, tape):
        boards, actions = zip(*((sample.board, tuple(sample.actions)) for sample in samples), strict=True)
        layouts = tuple(_layout(legal) for legal in actions)
        for sample in samples:
            if len(sample.actions) != len(sample.policy):
                raise ValueError("Hierarchical MCTS needs a policy target per legal action.")
        hidden = self._policy_features(trunk, tape)
        category, target, variants, outputs = self._heads(boards, actions, layouts, hidden, tape)
        dcategory, dtarget = _zeros(category.rows), _zeros(target.rows)
        dvariants = [[0.0] * len(legal) for legal in actions]
        loss, scale = 0.0, 1 / len(samples)
        for column, (sample, (groups, _)) in enumerate(zip(samples, layouts, strict=True)):
            expected = sample.policy
            mass = sum(expected)
            for kind, type_log, slots, logs in _conditional_logs(groups, tuple(row[column] for row in category.rows),
                                                                  _Column(target.rows, column)):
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
            output.add_gradient(gradient if isinstance(output.rows, list) else load_numpy().asarray(gradient))
        return loss

    def gradients(self, samples, *, q_weight, rng, products=None):
        """Train the shared features and both heads from the same positions."""
        if not samples:
            raise ValueError("MCTS training needs at least one example.")
        boards = tuple(sample.board for sample in samples)
        vectorized = None
        if self.backend == "numpy":
            from . import _numpy_training as vectorized

        self._inference = None
        for parameter in self._parameters.values():
            parameter.gradient = None
        tape = _TrainingTape(products, vectorized)
        trunk = self._trunk_output(boards, tape)
        features = _dropout(trunk, self.dropout, rng, tape)
        policy_loss = self._policy_loss(features, samples, tape)
        logits = self._value_logits(features, tape)
        values = [tuple(map(math.tanh, row)) for row in zip(*logits.rows, strict=True)]
        errors = [tuple(estimate - (z + q_weight * q) / (1 + q_weight)
                        for estimate, z, q in zip(value, sample.outcome, sample.q, strict=True))
                  for value, sample in zip(values, samples, strict=True)]
        derivatives = [tuple(error * (1 - estimate ** 2) / len(samples)
                             for error, estimate in zip(row, value, strict=True))
                       for row, value in zip(errors, values, strict=True)]
        gradient = list(map(list, zip(*derivatives, strict=True)))
        logits.add_gradient(gradient if vectorized is None else load_numpy().asarray(gradient))
        for node in reversed(tape):
            if node.gradient is not None:
                node.backward(node.gradient)
        value_loss = sum(0.5 * error ** 2 for row in errors for error in row)
        return {"policy": policy_loss / len(samples), "value": value_loss / len(samples)}


class _Column:
    """Index a sparse subset of target scores without copying the entire column."""

    def __init__(self, rows, index):
        self.rows, self.index = rows, index

    def __getitem__(self, key):
        return self.rows[key][self.index]
