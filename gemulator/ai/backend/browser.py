"""Bridge the inference interface to the browser's JavaScript runtime."""

import json

from js import gemulatorPredict  # pyright: ignore[reportMissingImports]

from gemulator.ai.mcts.board import encode_entity_board, entity_inputs, noble_entities
from gemulator.ai.mcts.features import _layout, target_entity, variant_entity


class BrowserModel:
    backend = "browser"

    def predict_position(self, game, actions, slots):
        entities = json.dumps(entity_inputs(encode_entity_board(game)))
        groups, variants = _layout(actions)
        nobles = noble_entities(game, slots)
        targets = [(kind, target, target_entity(target)) for kind, group in groups for target, _ in group]
        features = [
            (kind, target, [(leaf, variant_entity(actions[leaf], nobles)) for leaf in leaves])
            for kind, target, leaves in variants
        ]
        priors, values = json.loads(gemulatorPredict(json.dumps((len(actions), groups, features, targets)), entities))
        return priors, tuple(values)
