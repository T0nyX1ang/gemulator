"""MCTS numerical and local-rule contracts."""

import math
import random
import unittest
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

from gemulator import engine
from gemulator.ai import analyze_position
from gemulator.ai.mcts.action_ids import INDEXED_ACTIONS, action_indices, noble_slots
from gemulator.ai.mcts.board import encode_board, prepare_draw, symmetries
from gemulator.ai.mcts.features import _action_parts
from gemulator.ai.mcts.policy import Model
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings
from gemulator.ai.runtime import LEVELS
from gemulator.ai.training.mcts import TrainingSettings, _pack, _play_batch, _unpack, fit_weights, play_match
from gemulator.ai.training.optimization import AdamW, TrainingExample
from gemulator.catalog import CARDS, COLORS, TOKEN_COLORS
from gemulator.rules import advance, legal_moves
from tests.scenarios import act, give_tokens, grant, mixed_reservation_position


class _FixedModel:
    def predict_actions(self, board, actions):
        return tuple([1 / len(actions)] * len(actions)), (0.25, -0.2)


class MCTSTests(unittest.TestCase):
    def test_replay_public_win_rate_agrees_across_seats_without_revealing_blind_reserves(self):
        game = act(mixed_reservation_position(), "take", tokens={"red": 2})
        public_card, hidden = game["players"][1]["reserved"]
        public = engine.snapshot(game, 0)
        self.assertEqual(public["players"][1]["reserved"][0]["id"], public_card)
        self.assertTrue(public["players"][1]["reserved"][1]["hidden"])
        shared = analyze_position(public, "standard")
        private = analyze_position(engine.snapshot(game, 1), "standard")
        self.assertEqual(shared["win_rate"], private["win_rate"])
        self.assertAlmostEqual(sum(shared["win_rate"]["probabilities"]), 1)
        self.assertNotIn(hidden, shared["cards"])
        self.assertTrue(all(item["action"].get("card_id") != hidden for item in shared["actions"]))

    def test_replay_converts_root_value_and_actual_q_from_the_acting_seat(self):
        game = act(engine.new_game(seed=53), "take", tokens={"red": 2})
        move = next(move for move in legal_moves(game) if move["action"] == "take")
        actual = {"step": 2, "through_step": 2, "action": move, "followups": [], "complete": True}
        with patch.dict(LEVELS, standard=2):
            report = analyze_position(engine.snapshot(game), "standard", model=_FixedModel(), actual_operation=actual)
        self.assertEqual(report["actor"], 1)
        self.assertEqual(report["win_rate"], {"method": "mcts", "probabilities": [0.5, 0.5, 0.0]})
        self.assertAlmostEqual(report["root_value"], 0.0)
        played = report["actual_operation"]
        self.assertEqual((played["status"], played["visits"], played["score"]), ("scored", 1, -22.5))
        self.assertAlmostEqual(played["q"], -0.225)
        self.assertAlmostEqual(played["win_probability"], 0.3875)
        unvisited = [item for item in report["actions"] if item["visits"] == 0]
        self.assertTrue(unvisited)
        self.assertTrue(all(item["q"] is None and item["win_probability"] is None for item in unvisited))

    def test_replay_spends_floor_on_blind_reservation_before_its_return(self):
        game = engine.new_game(seed=53)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        game["players"][1]["reserved"] = [game["decks"]["1"].pop()]
        move = {"action": "reserve", "level": 2, "player_id": 0}
        returned = {"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0}
        actual = {"step": 1, "through_step": 1, "action": move, "followups": [returned], "complete": True}
        with patch.dict(LEVELS, standard=17):
            report = analyze_position(engine.snapshot(game), "standard", model=_FixedModel(), actual_operation=actual)
        played = report["actual_operation"]
        self.assertEqual(report["stats"]["simulations"], 17)
        self.assertEqual(report["stats"]["played_visit_floor"], 3)
        self.assertGreaterEqual(played["visits"], 3)
        self.assertEqual((played["status"], played["expected"], played["followups"]), ("scored", True, [returned]))
        self.assertEqual(played["q"], report["decks"]["2"]["q"])
        self.assertAlmostEqual(played["win_probability"], (1 + played["q"]) / 2)
        self.assertEqual(sum(item["visits"] for item in report["actions"]), 14)

    def test_full_hand_actions_and_hidden_reservations(self):
        game = engine.new_game(seed=53)
        for color in COLORS:
            game["players"][0]["tokens"][color] = 2
            game["bank"][color] -= 2
        other = engine.new_game(seed=53)
        other["bank"] = game["bank"].copy()
        other["players"][0]["tokens"] = game["players"][0]["tokens"].copy()
        game["players"][1]["reserved"] = [game["decks"]["1"].pop()]
        other["players"][1]["reserved"] = [other["decks"]["1"].pop(0)]
        self.assertNotEqual(game["players"][1]["reserved"], other["players"][1]["reserved"])
        settings = SearchSettings(simulations=24, worlds=12)
        results = [
            MCTSSearch(_FixedModel(), settings=settings, seed=3).search(engine.snapshot(position))
            for position in (game, other)
        ]
        first, second = results
        self.assertEqual(first.decision.action, second.decision.action)
        self.assertEqual(first.policy_target, second.policy_target)
        self.assertEqual(first.q, second.q)
        self.assertEqual(first.decision.stats["samples"], 12)
        exported = engine.snapshot(other)
        exported["players"][1]["reserved"] = engine.snapshot(other, 1)["players"][1]["reserved"]
        sanitized = MCTSSearch(_FixedModel(), settings=settings, seed=3).search(exported)
        self.assertEqual(sanitized.policy_target, first.policy_target)
        plans = legal_moves(game)
        for plan in plans:
            self.assertIn(plan["action"], ("take", "reserve", "buy"))
            child = advance(game, plan)
            if plan["action"] == "take":
                self.assertEqual(sum(plan["return_tokens"].values()), 3)
            elif plan["action"] == "reserve":
                self.assertNotIn("return_tokens", plan)
                self.assertEqual(child["phase"], "return_tokens")
                self.assertEqual(child["current_player"], 0)
                child = advance(child, legal_moves(child)[0])
            self.assertEqual(child["current_player"], 1)
            self.assertLessEqual(sum(child["players"][0]["tokens"].values()), 10)
        self.assertAlmostEqual(sum(first.policy_target), 1)
        self.assertGreater(len(first.action_specs), 81)

    def test_full_hand_merges_equivalent_exchanges_before_scoring(self):
        game = engine.new_game(seed=15)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        raw = tuple(legal_moves(game, distinct=False))
        moves = tuple(legal_moves(game))
        self.assertEqual((len(raw), len(moves)), (348, 119))
        self.assertEqual(
            [move for move in raw if move["action"] != "take"], [move for move in moves if move["action"] != "take"]
        )
        self.assertEqual(
            {encode_board(advance(game, move)) for move in raw}, {encode_board(advance(game, move)) for move in moves}
        )
        indices = action_indices(game, moves, noble_slots(game))
        self.assertEqual(len(set(indices)), len(moves))
        self.assertTrue(all(0 <= index < INDEXED_ACTIONS for index in indices))

    def test_indexed_noble_and_payment_choices_follow_the_card_slot(self):
        game = engine.new_game(seed=8)
        game["nobles"] = ["n07", "n10", "n00"]
        card = "c29"
        row, deck = game["market"]["1"], game["decks"]["1"]
        if card not in row:
            deck[deck.index(card)], row[0] = row[0], card
        for color, count in (("white", 2), ("blue", 3), ("green", 3), ("black", 3)):
            available = [
                cid for cid, details in CARDS.items() if cid != card and details["bonus"] == color and not details["points"]
            ]
            for cid in available[:count]:
                grant(game, 0, cid)
        give_tokens(game, 0, {"red": 1, "gold": 1})
        moves = [move for move in legal_moves(game) if move.get("card_id") == card and move["action"] == "buy"]
        slots = noble_slots(game)
        indices = action_indices(game, moves, slots)
        self.assertEqual(len(set(indices)), 4)
        for move in moves:
            after = advance(game, move)
            self.assertEqual(after["players"][0]["nobles"], [move["followups"][0]["noble_id"]])

        changed = dict(game, market={**game["market"], "1": [row[i] for i in (1, 3, 0, 2)]})
        board, shifted = list(symmetries(encode_board(game), indices))[1]
        self.assertEqual(board, encode_board(changed))
        self.assertEqual(shifted, action_indices(changed, moves, slots))

    def test_policy_keeps_all_moves_and_balances_each_level(self):
        game = engine.new_game(seed=15)
        give_tokens(game, 0, dict(zip(TOKEN_COLORS, (2, 2, 2, 2, 1, 1), strict=True)))
        source = Model(seed=2, dropout=0)
        model = Model.from_dict(source.to_dict())
        self.assertEqual(model.pi_dense.weight.rows, source.pi_dense.weight.rows)
        self.assertEqual((len(model.pi_out.weight.rows), len(model.pi_out.weight.rows[0])), (3, 81))
        for layer in (model.pi_out, model.targets, *(head[-1] for head in model.variants)):
            for row in (*layer.weight.rows, *layer.bias.rows):
                row[:] = [0.0] * len(row)

        settings = SearchSettings(simulations=6, worlds=1)
        result = MCTSSearch(model, settings=settings, seed=4).search(engine.snapshot(game))
        actions, board = result.action_specs, result.board
        self.assertEqual(len(actions), 176)
        priors, value = model.predict_actions(board, actions)
        self.assertEqual(value, source.predict_actions(board, actions)[1])
        self.assertAlmostEqual(sum(priors), 1.0)
        groups = Counter(_action_parts(action)[:2] for action in actions)
        target_counts = Counter(kind for kind, _ in groups)
        self.assertEqual(len(target_counts), 3)
        self.assertGreater(len(set(groups.values())), 1)
        for action, prior in zip(actions, priors, strict=True):
            kind, target, _, _ = _action_parts(action)
            self.assertAlmostEqual(prior, 1 / (3 * target_counts[kind] * groups[kind, target]))
        backward, _ = model.predict_actions(board, actions[::-1])
        for a, b in zip(priors, backward[::-1], strict=True):
            self.assertAlmostEqual(a, b, places=14)

        selected = next(action for action in actions if _action_parts(action)[0] == 1)
        sample = TrainingExample(board, actions, tuple(float(a == selected) for a in actions), (1, -1), value)
        self.assertEqual(_unpack(_pack(sample)), sample)
        loss = model.gradients((sample,), q_weight=0.837, rng=random.Random(2))
        self.assertAlmostEqual(loss["policy"], -math.log(priors[actions.index(selected)]))
        self.assertIsNotNone(model.first.weight.gradient)
        self.assertIsNotNone(model.trunk.expand.weight.gradient)
        self.assertIsNotNone(model.v_out.weight.gradient)
        self.assertLess(model.pi_out.bias.gradient[0][1], 0.0)
        self.assertGreater(model.pi_out.bias.gradient[0][0], 0.0)
        self.assertLess(model.targets.bias.gradient[0][_action_parts(selected)[1]], 0.0)
        # Each reservation is a singleton target before the draw is known.
        self.assertIsNone(model.variants[1][-1].weight.gradient)
        AdamW(model).step(0.001, 0.9)
        changed, updated_value = model.predict_actions(board, actions)
        self.assertNotEqual(changed, priors)
        self.assertNotEqual(updated_value, value)
        restored = Model.from_dict(model.to_dict())
        self.assertEqual(restored.predict_actions(board, actions), (changed, updated_value))

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_hierarchical_numpy_matches_python_with_mandatory_returns(self):
        python = Model(seed=4, dropout=0)
        numpy = Model.from_dict(python.to_dict(), backend="numpy")
        full = engine.new_game(seed=3)
        give_tokens(full, 0, dict(zip(TOKEN_COLORS, (2, 2, 2, 2, 1, 1), strict=True)))
        returning = engine.apply_action(
            full, {"action": "take", "player_id": 0, "tokens": engine.legal_takes(full["bank"])[0]}
        )
        self.assertEqual(returning["phase"], "return_tokens")
        positions = []
        for game in (full, returning):
            moves = legal_moves(game)
            positions.append((encode_board(game), action_indices(game, moves, noble_slots(game))))
        for (prior, value), (reference, expected) in zip(
            numpy.predict_actions_batch(positions), python.predict_actions_batch(positions), strict=True
        ):
            self.assertAlmostEqual(sum(prior), 1.0)
            for a, b in zip(prior + value, reference + expected, strict=True):
                self.assertAlmostEqual(a, b, places=12)
        samples = [
            TrainingExample(board, actions, (1.0,) + (0.0,) * (len(actions) - 1), (1, -1), (0.2, -0.2))
            for board, actions in positions
        ]
        for model in (python, numpy):
            model.gradients(samples, q_weight=0.837, rng=random.Random(2))
            self.assertIsNotNone(model.first.weight.gradient)
            self.assertTrue(any(value for row in model.v_out.bias.gradient for value in row))
        for name, param in python._parameters.items():
            actual = numpy._parameters[name].gradient
            if param.gradient is None:
                self.assertIsNone(actual)
            else:
                for ref_row, row in zip(param.gradient, actual, strict=True):
                    for a, b in zip(ref_row, row, strict=True):
                        self.assertAlmostEqual(a, b, places=11)

    def test_parallel_fit_matches_serial_with_batch_norm_and_dropout(self):
        model = Model(seed=2, dropout=0.2)
        samples = []
        for seed in range(32):
            board = engine.new_game(seed=seed)
            legal = legal_moves(board)
            moves = [next(move for move in legal if move["action"] == kind) for kind in ("take", "reserve")]
            actions = action_indices(board, moves, noble_slots(board))
            samples.append(_pack(TrainingExample(encode_board(board), actions, (0.4, 0.6), (1.0, -1.0), (0.1, -0.1))))
        settings = TrainingSettings(epochs=1, batch_size=16)
        parallel = Model.from_dict(model.to_dict())
        reference = fit_weights(model, samples, settings, 7)
        distributed = fit_weights(parallel, samples, settings, 7, jobs=2)
        self.assertEqual(distributed, reference)
        self.assertEqual(parallel.to_dict(), model.to_dict())

    def test_seeded_draw_and_card_symmetries(self):
        game = engine.new_game(seed=53)
        alternate = {**game, "decks": {**game["decks"], "2": game["decks"]["2"][::-1]}}
        plan = {"action": "reserve", "level": 2, "player_id": 0}
        prepared = prepare_draw(game, plan, 31416)
        shuffled = prepare_draw(alternate, plan, 31416)
        self.assertEqual(prepared["decks"]["2"][-1], shuffled["decks"]["2"][-1])
        self.assertEqual(encode_board(game), encode_board(alternate))
        self.assertEqual(len(game["decks"]["2"]), 26)

        buy = {"action": "buy", "card_id": game["market"]["1"][0]}
        board = encode_board(game)
        actions = action_indices(game, [buy], noble_slots(game))
        augmented = list(symmetries(board, actions))
        self.assertEqual(len(augmented), 10)
        shifted, permuted = augmented[1]
        changed = dict(game, market={**game["market"], "1": [game["market"]["1"][i] for i in (1, 3, 0, 2)]})
        self.assertEqual(permuted, action_indices(changed, [buy], noble_slots(changed)))
        self.assertEqual(board[7:21], shifted[35:49])

    def test_selfplay_records_only_full_search_and_labels_the_capped_game(self):
        model = _FixedModel()
        settings = {"simulations": 3, "worlds": 1, "max_turns": 4}
        game, samples = play_match(9, (model, model), SearchSettings(**settings, full_probability=0), selfplay=True)
        self.assertTrue(game["turn_cap"])
        self.assertEqual(samples, [])
        game, samples = play_match(9, (model, model), SearchSettings(**settings, full_probability=1), selfplay=True)
        self.assertEqual(game["full_search_moves"], 4)
        self.assertGreaterEqual(len(samples), 40)
        example = _unpack(samples[0])
        self.assertEqual(len(example.board), 392)
        self.assertEqual(len(example.policy), len(example.actions))
        self.assertAlmostEqual(sum(example.policy), 1)
        self.assertIn(example.outcome, ((0.01, 0.01), (1.0, -1.0), (-1.0, 1.0)))

    def test_batched_selfplay_preserves_the_seeded_training_samples(self):
        model = Model(seed=2)
        settings = SearchSettings(simulations=2, worlds=1, max_turns=2, full_probability=1)
        cases = [(7, 0), (8, 0)]
        parallel = _play_batch(cases, model, settings, False)
        serial = [play_match(seed, (model, model), settings, selfplay=True, augment=False) for seed, _ in cases]
        for (result, samples), (expected, reference) in zip(parallel, serial, strict=True):
            self.assertEqual(result["winners"], expected["winners"])
            self.assertEqual(samples, reference)


if __name__ == "__main__":
    unittest.main()
