"""Send numeric inference to the browser while Python runs the tree and rules."""

import json

from js import gemulatorPredict

from gemulator.ai.mcts.features import _layout, _target_features, _variant_features


class BrowserModel:
    backend = "browser"

    def predict_actions(self, board, actions):
        groups, variants = _layout(actions)
        features = [(kind, _target_features(board, target),
                     [(leaf, _variant_features(board, actions[leaf])) for leaf in leaves])
                    for kind, target, leaves in variants]
        priors, values = json.loads(gemulatorPredict(board.hex(), json.dumps((len(actions), groups, features))))
        return priors, tuple(values)

    def predict_values(self, boards):
        return [json.loads(gemulatorPredict(board.hex(), "")) for board in boards]
