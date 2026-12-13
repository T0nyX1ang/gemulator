"""Bridge the inference interface to the browser's JavaScript runtime."""

import json

from gemulator.ai.mcts.board import encode_entity_board, entity_inputs, noble_entities
from gemulator.ai.mcts.features import _layout, target_entity, variant_entity
from gemulator.compat import lru_cache


@lru_cache(maxsize=256)
def _policy_request(actions, nobles):
    groups, variants = _layout(actions)
    targets = [(kind, target, target_entity(target)) for kind, group in groups for target, _ in group]
    features = [
        (kind, target, [(leaf, variant_entity(actions[leaf], nobles)) for leaf in leaves]) for kind, target, leaves in variants
    ]
    return json.dumps((len(actions), groups, features, targets))


class BrowserModel:
    backend = "browser"

    def predict_position(self, game, actions, slots):
        return self.predict_batch(((game, actions, slots),))[0]

    def predict_batch(self, positions):
        from js import gemulatorPredictBatch  # pyright: ignore[reportMissingImports]

        results = []
        for start in range(0, len(positions), 8):
            requests, entities = [], []
            for game, actions, slots in positions[start : start + 8]:
                requests.append(_policy_request(actions, noble_entities(game, slots)))
                entities.append(json.dumps(entity_inputs(encode_entity_board(game))))
            # Each row is already JSON. Keep it intact for the JS predictor cache.
            batch = gemulatorPredictBatch("\n".join(requests), "\n".join(entities))
            results.extend((priors, tuple(values)) for priors, values in json.loads(batch))
        return tuple(results)
