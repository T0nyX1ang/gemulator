"""Send acting-seat observations and legal IDs to the browser's batch predictor."""

import json

from gemulator.ai.canonical import canonical_board, ordered_actions, restore_priors
from gemulator.ai.mcts import action_ids as ids
from gemulator.ai.mcts import features
from gemulator.ai.mcts.board import (
    _CARD,
    _CARD_IDS,
    _CARD_INPUTS,
    _EMPTY_CARD,
    _EMPTY_NOBLE,
    _HIDDEN_CARDS,
    _LEVEL_CARDS,
    _NOBLE,
    _POINTS,
    LEVELS,
    _card_mask,
    noble_entities,
)
from gemulator.catalog import CARDS
from gemulator.compat import lru_cache, zip
from gemulator.engine import _CARD_BONUSES, _CARD_COSTS, NOBLE_POINTS, _card_totals, _token_counts

_CARD_INDEX = {card: i for i, card in enumerate(_CARD_INPUTS)}
_VISIBLE = {cid: _CARD_INDEX[row] for cid, row in _CARD.items()}
_HIDDEN = tuple(_CARD_INDEX[row] for row in _HIDDEN_CARDS)
_EMPTY = _CARD_INDEX[_EMPTY_CARD]
_NOBLE_INDEX = {nid: i for i, nid in enumerate(_NOBLE)}
_LEVEL_MASKS = tuple(_card_mask(row) for row in _LEVEL_CARDS)


def _feature_tables():
    # Each run shares the same variant deltas across consecutive targets.
    # Send those deltas once, without expanding every noble/payment combination.
    spans = []
    for start, stop, width in (
        (0, ids._RESERVE, ids._PAYMENT_COUNT),
        (ids._RESERVE, ids._TAKE, ids._RESERVE_VARIANTS),
        (ids._TAKE, ids._RETURN, 1),
        (ids._RETURN, ids._PASS, ids._PASS - ids._RETURN),
        (ids._PASS, ids._PASS + 1, 1),
    ):
        kind, target, _, _ = features._action_parts(start * ids._NOBLE_CHOICES)
        deltas = tuple(features._action_parts(i * ids._NOBLE_CHOICES)[2] for i in range(start, start + width))
        spans.append((kind, target, (stop - start) // width, deltas))
    return {
        "cards": tuple(_CARD_INPUTS.values()),
        "nobles": tuple(_NOBLE.values()) + (_EMPTY_NOBLE,),
        # Preserve the native order of summation, independent of deck order.
        "catalog": tuple(
            tuple((_CARD_IDS[c] - 1, _CARD_BONUSES[c], _POINTS[c], _CARD_COSTS[c]) for c in tier) for tier in _LEVEL_CARDS
        ),
        "spans": spans,
        "targets": tuple(features.target_entity(i) for i in range(features._NOBLE_TARGET + 1)),
        "noble_start": ids._CHOOSE_NOBLE,
        "noble_choices": ids._NOBLE_CHOICES,
        "noble_action": features._action_parts(ids._CHOOSE_NOBLE)[:3],
    }


@lru_cache(maxsize=512)
def _market_row(row):
    return tuple(_VISIBLE[c] for c in row) + (_EMPTY,) * (4 - len(row)), _card_mask(row)


def _entity_request(game):
    game = canonical_board(game)
    actor = game["current_player"]
    own, other = game["players"][actor], game["players"][1 - actor]
    own_cards, other_cards = tuple(own["cards"]), tuple(other["cards"])
    own_bonus, own_points = _card_totals(own_cards)
    other_bonus, other_points = _card_totals(other_cards)
    reserved = tuple(own["reserved"])
    public = tuple(other["public_reserved"])
    known = _card_mask(own_cards) | _card_mask(other_cards) | _card_mask(reserved) | _card_mask(public)
    visible = [_VISIBLE[c] for c in reserved]
    visible.extend((_EMPTY,) * (3 - len(visible)))
    hidden = [0, 0, 0]
    for cid in other["reserved"]:
        if cid in public:
            visible.append(_VISIBLE[cid])
        else:
            level = CARDS[cid]["level"] - 1
            hidden[level] += 1
            visible.append(_HIDDEN[level])
    visible.extend((_EMPTY,) * (6 - len(visible)))
    sizes = []
    for tier in LEVELS:
        slots, mask = _market_row(tuple(game["market"][tier]))
        visible.extend(slots)
        known |= mask
        sizes.append(len(game["decks"][tier]))
    # The unknown pool includes hidden reservations. Decimal strings keep all
    # 90 bits intact across JSON without disclosing a sampled deck or its order.
    unknown = ~known
    masks = tuple(str(mask & unknown) for mask in _LEVEL_MASKS)
    nobles = [_NOBLE_INDEX[nid] for nid in game["nobles"]]
    nobles.extend((len(_NOBLE_INDEX),) * (3 - len(nobles)))
    return json.dumps(
        (
            visible,
            nobles,
            _token_counts(game["bank"]),
            _token_counts(own["tokens"]),
            _token_counts(other["tokens"]),
            own_bonus,
            other_bonus,
            own_points + NOBLE_POINTS * len(own["nobles"]),
            other_points + NOBLE_POINTS * len(other["nobles"]),
            actor,
            int(game["phase"] == "return_tokens"),
            int(game["phase"] == "choose_noble"),
            sizes,
            masks,
            hidden,
        ),
        separators=(",", ":"),
    )


def _policy_request(actions, nobles):
    return json.dumps((actions, nobles), separators=(",", ":"))


# One MicroPython interpreter per worker. Avoid building tables in workers
# that only handle the rules or checkmate proofs.
_tables_sent = False


class BrowserModel:
    backend = "browser"

    def predict_position(self, game, actions, slots):
        return self.predict_batch(((game, actions, slots),))[0]

    def predict_batch(self, positions):
        global _tables_sent
        from js import gemulatorPredictBatch  # pyright: ignore[reportMissingImports]

        results = []
        for start in range(0, len(positions), 8):
            requests, entities, orders = [], [], []
            for game, actions, slots in positions[start : start + 8]:
                canonical, order = ordered_actions(actions)
                orders.append(order)
                requests.append(_policy_request(canonical, noble_entities(game, slots)))
                entities.append(_entity_request(game))
            tables = "" if _tables_sent else json.dumps(_feature_tables(), separators=(",", ":"))
            batch = gemulatorPredictBatch("\n".join(requests), "\n".join(entities), tables)
            _tables_sent = True
            results.extend(
                (restore_priors(priors, order), tuple(values))
                for (priors, values), order in zip(json.loads(batch), orders, strict=True)
            )
        return tuple(results)
