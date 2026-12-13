"""Bridge the inference interface to the browser's JavaScript runtime."""

import json

from gemulator.ai.mcts.board import (
    _CARD_INPUTS,
    CARD_STARTS,
    COLOR_STARTS,
    GLOBAL_INPUTS,
    LEVEL_STARTS,
    deck_inputs,
    encode_entity_board,
    noble_entities,
)
from gemulator.ai.mcts.features import _layout, target_entity, variant_entity
from gemulator.compat import lru_cache

# Index only encoded, seat-visible cards. A hidden reservation has one entry
# per tier, independent of the identity sampled for the opponent.
_CARD_KEYS = tuple(_CARD_INPUTS)
_CARD_INDEX = {card: i for i, card in enumerate(_CARD_KEYS)}
_CARD_TABLE = tuple(_CARD_INPUTS[card] for card in _CARD_KEYS)


def _entity_request(state):
    # Keep arithmetic on this side of JSON serialization. In particular the
    # difference of two gaps must be computed before rounding either operand.
    return json.dumps(
        (
            tuple(_CARD_INDEX[state[i : i + 8]] for i in CARD_STARTS),
            tuple(state[i : i + 6] for i in range(177, 195, 6)),
            tuple(state[i : i + 5] for i in COLOR_STARTS),
            tuple(state[i + 1 : i + 6] for i in LEVEL_STARTS),
            tuple(tuple(state[i + 20 + c] - state[i + 35 + c] for c in range(5)) for i in LEVEL_STARTS),
            deck_inputs(state),
            tuple(state[i] for i in GLOBAL_INPUTS),
        )
    )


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

    def __init__(self):
        self._cards = json.dumps(_CARD_TABLE)

    def predict_position(self, game, actions, slots):
        return self.predict_batch(((game, actions, slots),))[0]

    def predict_batch(self, positions):
        from js import gemulatorPredictBatch  # pyright: ignore[reportMissingImports]

        results = []
        for start in range(0, len(positions), 8):
            requests, entities = [], []
            for game, actions, slots in positions[start : start + 8]:
                requests.append(_policy_request(actions, noble_entities(game, slots)))
                entities.append(_entity_request(encode_entity_board(game)))
            # Each row is already JSON. Keep it intact for the JS predictor cache.
            batch = gemulatorPredictBatch("\n".join(requests), "\n".join(entities), self._cards)
            self._cards = ""
            results.extend((priors, tuple(values)) for priors, values in json.loads(batch))
        return tuple(results)
