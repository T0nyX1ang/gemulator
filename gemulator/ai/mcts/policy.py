"""Normalize scores along the type, target, and variant hierarchy."""

import math


def _masked_logs(scores, indices):
    if len(indices) == 1:
        return (0.0,)
    selected = [scores[i] for i in indices]
    top = max(selected)
    shifted = [value - top for value in selected]
    normalizer = math.log(sum(map(math.exp, shifted)))
    return tuple(value - normalizer for value in shifted)


def _conditional_logs(groups, category, targets):
    for (kind, slots), type_log in zip(groups, _masked_logs(category, tuple(kind for kind, _ in groups)), strict=True):
        target_logs = _masked_logs(targets, tuple(target for target, _ in slots))
        yield kind, type_log, slots, target_logs


def _action_probabilities(groups, category, targets, scores):
    priors = [0.0] * len(scores)
    for _, type_log, slots, logs in _conditional_logs(groups, category, targets):
        for (_, leaves), target_log in zip(slots, logs, strict=True):
            joint = type_log + target_log
            if len(leaves) == 1:
                priors[leaves[0]] = math.exp(joint)
            else:
                for index, variant_log in zip(leaves, _masked_logs(scores, leaves), strict=True):
                    priors[index] = math.exp(joint + variant_log)
    return tuple(priors)
