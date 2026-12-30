"""Strict same-backend invariance of equivalent observed positions."""

import copy
import unittest
from importlib.util import find_spec
from random import Random
from unittest.mock import patch

from gemulator.ai.backend import load_model
from gemulator.ai.canonical import canonical_board, canonical_view
from gemulator.ai.checkmate import winning_moves
from gemulator.ai.checkmate.analysis import LIMITS
from gemulator.ai.checkmate.solver import run_search, solve_checkmate
from gemulator.ai.mcts.action_ids import action_indices, indexed_moves, legal_plan_key, noble_slots
from gemulator.ai.mcts.board import encode_entity_board, noble_entities, position_key
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings
from gemulator.ai.runtime import analyze_position_steps, choose_action_steps
from gemulator.ai.training.data import _example
from gemulator.ai.training.search import (
    SelfPlayMCTSSearch,
    SelfPlaySearchSettings,
    TrainingMCTSSearch,
    TrainingSearchSettings,
)
from gemulator.engine import new_game, snapshot
from gemulator.rules import advance, legal_moves, sample_position
from gemulator.storage import GameStore
from tests.scenarios import act, crowded_game, mixed_reservation_position, two_turn_game


def permuted(board, seed):
    rng = Random(seed)
    board = copy.deepcopy(board)
    for row in board["market"].values():
        rng.shuffle(row)
    rng.shuffle(board["nobles"])
    for player in board["players"]:
        for k in ("cards", "reserved", "public_reserved", "nobles"):
            rng.shuffle(player[k])
    return board


def strip_time(obj):
    if isinstance(obj, dict):
        return {k: strip_time(v) for k, v in obj.items() if k != "elapsed_ms"}
    if isinstance(obj, (list, tuple)):
        return tuple(strip_time(v) for v in obj)
    return obj


def native_trace(model, board, simulations=128):
    tree = MCTSSearch(model, settings=SearchSettings(simulations=simulations), zero_sum_values=True)
    result = tree.search(snapshot(board), details=False)
    return (
        result.decision.action,
        strip_time(result.decision.stats),
        tree.root_value(),
        tree.root_action_values(),
        tuple((p.actions, tuple(p.choices)) for p in tree.root_observations()),
    )


@unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
class OrderInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(cache_batches=False)

    def test_equivalent_board_keys_and_native_model(self):
        game = mixed_reservation_position(0)
        game = act(game, "take", tokens={"red": 2})
        for i in range(8):
            other = permuted(game, i)
            self.assertEqual(canonical_board(game), canonical_board(other))
            self.assertEqual(canonical_board(game)["decks"], game["decks"])
            v, w = canonical_view(snapshot(game)), canonical_view(snapshot(other))
            for field in ("market", "nobles", "players"):
                self.assertEqual(v[field], w[field])
            self.assertEqual(position_key(game, game["current_player"]), position_key(other, other["current_player"]))
            slots, routes = noble_slots(game), noble_slots(other)
            self.assertEqual(legal_plan_key(game, slots), legal_plan_key(other, routes))
            self.assertEqual(encode_entity_board(game), encode_entity_board(other))
            self.assertEqual(noble_entities(game, slots), noble_entities(other, routes))
            self.assertCountEqual(legal_moves(game), legal_moves(other))
            self.assertEqual(indexed_moves(game, slots), indexed_moves(other, routes))
            ids = action_indices(game, legal_moves(game), slots)
            otherids = action_indices(other, legal_moves(other), routes)
            p, val = self.model.predict_position(game, ids, slots)
            q, val2 = self.model.predict_position(other, otherids, routes)
            self.assertEqual(dict(zip(ids, p, strict=True)), dict(zip(otherids, q, strict=True)))
            self.assertEqual(val, val2)
            # Hidden worlds are canonicalized before slot allocation.
            for seed in (31416, 1, 14142):
                self.assertEqual(
                    canonical_board(sample_position(v, Random(seed))), canonical_board(sample_position(w, Random(seed)))
                )

    def test_s800_native_search_complete_trace(self):
        positions = [
            new_game(seed=0),
            new_game(seed=1),
            mixed_reservation_position(1),
            act(crowded_game(0, nobles=False), "reserve", level=2),
        ]
        for board in positions:
            original = copy.deepcopy(board)
            expected = native_trace(self.model, board, simulations=800)
            for seed in range(2):
                self.assertEqual(native_trace(self.model, permuted(board, seed), simulations=800), expected)
            self.assertEqual(board, original)

    def test_latest_training_profiles_and_targets_are_order_invariant(self):
        def trace(board, profile, cls):
            extra = {"seed": 263} if cls is SelfPlayMCTSSearch else {}
            tree = cls(self.model, settings=profile, zero_sum_values=True, **extra)
            result = tree.search(snapshot(board), opening_seed=12345, details=False)
            out = [
                result.decision.action,
                strip_time(result.decision.stats),
                result.q,
                tree.root_action_values(),
                tuple((p.actions, tuple(p.choices)) for p in tree.root_observations()),
            ]
            if cls is SelfPlayMCTSSearch:
                out.extend((result.full_search, result.action_specs, result.policy_target, tree.rng.getstate()))
            if profile.chance_alpha:
                out.append(tree._chance_rng.getstate())
            return out

        modes = (
            (TrainingMCTSSearch, TrainingSearchSettings(simulations=800, max_turns=0)),
            (
                TrainingMCTSSearch,
                TrainingSearchSettings(
                    simulations=800, max_turns=0, prior_temperature=1.2, dirichlet_epsilon=0.25, chance_alpha=0.35
                ),
            ),
            (SelfPlayMCTSSearch, SelfPlaySearchSettings(simulations=800, full_probability=1)),
            (SelfPlayMCTSSearch, SelfPlaySearchSettings(simulations=800, full_probability=0)),
        )
        for board in (mixed_reservation_position(1), new_game(seed=1)):
            other = permuted(board, 31)
            for cls, profile in modes:
                with self.subTest(mode=cls.__name__, profile=profile):
                    self.assertEqual(trace(board, profile, cls), trace(other, profile, cls))

            def example(position):
                moves = legal_moves(position)
                ids = action_indices(position, moves, noble_slots(position))
                weights = [i + 1 for i in ids]
                total = sum(weights)
                return _example("train", position, moves, [x / total for x in weights], 0.1)

            self.assertEqual(example(board), example(other))

    def test_proof_paths_and_live_replay(self):
        game = two_turn_game()
        other = permuted(game, 138)
        view, other_view = snapshot(game), snapshot(other)
        a = solve_checkmate(view, max_depth=2, time_limit=0, jobs=1)
        b = solve_checkmate(other_view, max_depth=2, time_limit=0, jobs=1)
        self.assertEqual(strip_time(a), strip_time(b))
        self.assertEqual(list(winning_moves(view).values()), list(winning_moves(other_view).values()))
        settings = SearchSettings(simulations=64)
        with patch.dict(LIMITS, fast=(2, 0)):
            p = run_search(choose_action_steps(view, "fast", model=self.model, jobs=1, search_settings=settings))
            q = run_search(choose_action_steps(other_view, "fast", model=self.model, jobs=1, search_settings=settings))
            self.assertEqual(p.action, q.action)
            self.assertEqual(strip_time(p.stats), strip_time(q.stats))
            actual = {"step": 1, "through_step": 1, "action": p.action, "followups": [], "complete": True}
            a = run_search(
                analyze_position_steps(
                    view, "fast", model=self.model, jobs=1, search_settings=settings, actual_operation=actual
                )
            )
            b = run_search(
                analyze_position_steps(
                    other_view, "fast", model=self.model, jobs=1, search_settings=settings, actual_operation=actual
                )
            )
            self.assertEqual(strip_time(a), strip_time(b))

    def test_replay_reveal_not_last_reservation(self):
        game = crowded_game(0, nobles=False)
        # Existing mixed public/hidden reservations make "last card" ambiguous
        # after an arbitrary presentation permutation.
        card = game["market"]["1"].pop()
        game["players"][0]["reserved"] = [card]
        game["players"][0]["public_reserved"] = [card]
        game["market"]["1"].append(game["decks"]["1"].pop())
        store = GameStore(model=self.model)
        store._game = game
        store._start_history()
        move = {"action": "reserve", "player_id": 0, "level": 2, "revision": game["revision"]}
        pending = store.action(move)
        store.action({"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0, "revision": pending["revision"]})
        # Actual engine history is unchanged. Direct evaluation of equivalent
        # view/return-view order is tested through the replay helpers.
        from gemulator.ai.runtime import _reservation_reveal

        after = advance(game, {"action": "reserve", "player_id": 0, "level": 2})
        revealed = after["players"][0]["reserved"][-1]
        order = copy.deepcopy(after)
        order["players"][0]["reserved"].reverse()
        self.assertEqual(
            _reservation_reveal({"action": "reserve", "player_id": 0, "level": 2}, game, snapshot(after, 0)), revealed
        )
        self.assertEqual(
            _reservation_reveal({"action": "reserve", "player_id": 0, "level": 2}, game, snapshot(order, 0)), revealed
        )
        self.assertIsNone(_reservation_reveal({"action": "reserve", "player_id": 0, "level": 2}, game, snapshot(order, 1)))
