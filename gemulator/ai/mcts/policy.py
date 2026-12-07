"""MCTS policy factored into action types, targets, and complete variants."""

import math

from gemulator.ai.backend.numpy_inference import Inference, condition_rows
from gemulator.ai.backend.numpy_inference import relu as numpy_relu
from gemulator.ai.mcts import action_ids as ids
from gemulator.ai.mcts.features import (
    _HIDDEN,
    _MAIN_TARGETS,
    _POLICY_STRUCTURE,
    _TARGET_FEATURES,
    _VARIANT_FEATURES,
    _layout,
    _target_features,
    _variant_features,
)
from gemulator.ai.mcts.network import _activate, _Linear, _log_softmax, _Network, _Tensor


def _condition(source, columns, features, tape):
    """Concatenate fixed feature rows with context columns, accumulating repeated gradients."""
    if tape is not None and tape.vectorized is not None:
        rows, backward = tape.vectorized.condition(source, columns, features)
        return _Tensor(rows, tape, backward)
    if not isinstance(source.rows, list):
        rows, _ = condition_rows(source.rows, columns, features)
        return _Tensor(rows)
    width = len(source.rows)
    rows = [[row[i] for i in columns] for row in source.rows]
    rows.extend(map(list, zip(*features, strict=True)))

    def backward(gradient):
        expanded = [[0.0] * len(row) for row in source.rows]
        for result, changes in zip(expanded, gradient[:width], strict=True):
            for i, change in zip(columns, changes, strict=True):
                result[i] += change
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


class Model(_Network):
    """MCTS's 392 → 81 features followed by 3 type scores and conditional action scores."""

    schema = "gemulator-policy-1"
    action_size = 3

    def _init_policy_output(self):
        super()._init_policy_output()
        self.targets = _Linear(self, "policy_targets", self.policy_width, _MAIN_TARGETS)
        self.variants = tuple(
            (
                _Linear(self, f"policy_variants.{kind}.context", self.policy_width + _TARGET_FEATURES, _HIDDEN),
                _Linear(self, f"policy_variants.{kind}.hidden", _HIDDEN + _VARIANT_FEATURES, _HIDDEN),
                _Linear(self, f"policy_variants.{kind}.output", _HIDDEN, 1),
            )
            for kind in ("buy", "reserve", "take")
        )

    def to_dict(self):
        return dict(super().to_dict(), policy_structure=_POLICY_STRUCTURE, action_encoding=ids.ACTION_ENCODING)

    @classmethod
    def from_dict(cls, state, *, backend="python"):
        state = state.get("model", state) if isinstance(state, dict) else state
        if (
            not isinstance(state, dict)
            or not isinstance(state.get("state"), dict)
            or state.get("policy_structure") != _POLICY_STRUCTURE
            or state.get("action_encoding") != ids.ACTION_ENCODING
        ):
            raise ValueError("Unsupported MCTS hierarchical policy or action encoding.")
        model = cls(seed=0, dropout=state.get("dropout", 0.403), backend=backend)
        model._load_weights(state["state"])
        return model

    def _numpy_inference(self):
        if self._inference is None:
            self._inference = Inference(self)
        return self._inference

    def _heads(self, boards, actions, layouts, hidden, tape=None):
        if tape is None and self.backend == "numpy":
            project = self._numpy_inference().linear

            def linear(layer, source):
                return _Tensor(project(layer, source.rows))

            def relu(source):
                return _Tensor(numpy_relu(source.rows))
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
            hidden = _Tensor(inference.policy_features(trunk))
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
            for _, type_log, slots, logs in _conditional_logs(
                groups, tuple(row[column] for row in category.rows), _Column(target.rows, column)
            ):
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

    def gradients(self, samples, *, q_weight, rng, products=None):
        """Train the shared features and both heads from the same positions."""
        from gemulator.ai.training.optimization import gradients

        return gradients(self, samples, q_weight=q_weight, rng=rng, products=products)


class _Column:
    """Index a sparse subset of target scores without copying the entire column."""

    def __init__(self, rows, index):
        self.rows, self.index = rows, index

    def __getitem__(self, key):
        return self.rows[key][self.index]
