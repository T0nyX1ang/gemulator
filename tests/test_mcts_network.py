"""MCTS, entity model inference, and training data."""

import gzip
import json
import subprocess
import sys
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from gemulator import engine
from gemulator.ai import analyze_position, choose_action
from gemulator.ai.backend import load_model
from gemulator.ai.canonical import canonical_board
from gemulator.ai.checkmate.analysis import tactics_steps
from gemulator.ai.explain import public_effects
from gemulator.ai.mcts.action_ids import IDLE_TAKE, INDEXED_ACTIONS, action_indices, indexed_moves, noble_slots
from gemulator.ai.mcts.board import (
    MARKET_ENTITY,
    encode_entity_board,
    entity_inputs,
    noble_entities,
    position_key,
    prepare_draw,
)
from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, binary_model_bytes, deployment_bytes, read_state
from gemulator.ai.mcts.model import ENTITY_SCHEMA, ModelWeights
from gemulator.ai.mcts.search import (
    SIMULATIONS,
    Decision,
    MCTSSearch,
    SearchSettings,
    SearchStopped,
)
from gemulator.ai.runtime import _ratings, _replay_alternatives
from gemulator.ai.training.arena import ArenaMappingError, _adapter_policy, _arena_decision, _init_arena, arena
from gemulator.ai.training.arena import _play as play_arena
from gemulator.ai.training.data import _collect_games, _Focus, collect, example_counts, iter_examples
from gemulator.ai.training.evolve import _evaluate, _play, _promoted
from gemulator.ai.training.files import run_checkpoint
from gemulator.ai.training.search import (
    SeedStream,
    SelfPlayMCTSSearch,
    SelfPlaySearchSettings,
    TrainingMCTSSearch,
    TrainingSearchSettings,
    _distribution,
    _root_noise_rng,
    _root_priors,
    _training_root_priors,
    _upgrade_training_priors,
    run_seed,
)
from gemulator.catalog import CARDS, COLORS
from gemulator.compat import asdict
from gemulator.engine import new_game, snapshot
from gemulator.rules import _take_move, advance, legal_moves, public_view
from gemulator.storage import GameStore
from scripts.train_network import main as train_main
from tests.scenarios import (
    act,
    crowded_game,
    give_tokens,
    grant,
    late_game,
    mixed_reservation_position,
    put_on_market,
    scarce_position,
)


class _FixedModel:
    def predict_position(self, board, actions, slots):
        return tuple([1 / len(actions)] * len(actions)), (0.25, -0.2)


class _BatchModel(_FixedModel):
    def __init__(self):
        self.batch_sizes = []

    def predict_batch(self, positions):
        self.batch_sizes.append(len(positions))
        return tuple(self.predict_position(*position) for position in positions)


class MCTSTests(unittest.TestCase):
    def test_root_temperature_and_noise_are_independent(self):
        priors = (0.8, 0.2, 0.0)
        actions = (1, 2, 3)
        view = snapshot(new_game(seed=42))

        def transform(tau, epsilon, alpha=0.3):
            settings = TrainingSearchSettings(prior_temperature=tau, dirichlet_alpha=alpha, dirichlet_epsilon=epsilon)
            rng = _root_noise_rng(actions, view, b"", 42) if alpha and epsilon else None
            return _root_priors(priors, settings, rng)

        with patch("gemulator.ai.training.search.make_rng", side_effect=AssertionError("unexpected noise")):
            self.assertIs(transform(1, 0), priors)
            softened = transform(2, 0)
            self.assertEqual(softened, (2 / 3, 1 / 3, 0))
            self.assertEqual(transform(2, 1, alpha=0), softened)
            self.assertEqual(_root_priors((1,), TrainingSearchSettings(prior_temperature=2, dirichlet_epsilon=1)), (1,))
        noise = transform(1, 1)
        self.assertAlmostEqual(sum(noise), 1)
        self.assertGreater(min(noise), 0)
        self.assertEqual(transform(2, 1), noise)
        for tau, base in ((1, priors), (2, softened)):
            for epsilon in (0.1, 0.25):
                expected = tuple((1 - epsilon) * p + epsilon * n for p, n in zip(base, noise, strict=True))
                self.assertEqual(transform(tau, epsilon), expected)
        for tau, epsilon in ((0, 0), (-1, 0), (float("inf"), 0), (1, -0.1), (1, 1.1), (1, float("nan"))):
            with self.assertRaises(ValueError):
                TrainingSearchSettings(prior_temperature=tau, dirichlet_epsilon=epsilon)

    def test_search_configuration_inheritance_and_mode_isolation(self):
        common = {"simulations", "worlds", "cpuct", "fpu", "fpu_root", "trim_tree", "leaf_batch_size"}
        offline_fields = {"dirichlet_alpha", "prior_temperature", "dirichlet_epsilon", "chance_alpha", "max_turns"}
        selfplay_fields = {
            "forced_playouts",
            "forced_playouts_k",
            "full_probability",
            "full_ratio",
            "temperature_start",
            "temperature_end",
            "temperature_half_life",
        }
        play = SearchSettings(simulations=8)
        train = TrainingSearchSettings(simulations=8, cpuct=1.2)
        selfplay = SelfPlaySearchSettings(simulations=8, cpuct=1.2, full_probability=1)
        self.assertIs(TrainingSearchSettings.__base__, SearchSettings)
        self.assertIs(SelfPlaySearchSettings.__base__, TrainingSearchSettings)
        self.assertEqual(set(asdict(play)), common)
        self.assertEqual(set(asdict(train)), common | offline_fields)
        self.assertEqual(set(asdict(selfplay)), common | offline_fields | selfplay_fields)
        self.assertEqual(
            (train.prior_temperature, train.dirichlet_alpha, train.dirichlet_epsilon, train.chance_alpha), (1, 0.3, 0, 0)
        )
        self.assertEqual(
            (selfplay.prior_temperature, selfplay.dirichlet_alpha, selfplay.dirichlet_epsilon, selfplay.chance_alpha),
            (1.1, 0.3, 0.25, 0.35),
        )
        for key in offline_fields | selfplay_fields:
            self.assertFalse(hasattr(play, key))
            with self.assertRaises(TypeError):
                SearchSettings(**{key: getattr(selfplay, key)})
            with self.assertRaises(TypeError):
                selfplay.as_play(**{key: getattr(selfplay, key)})
        for key in selfplay_fields:
            self.assertFalse(hasattr(train, key))
            with self.assertRaises(TypeError):
                TrainingSearchSettings(**{key: getattr(selfplay, key)})
        self.assertFalse(hasattr(train, "selfplay_temperature"))
        for profile in (train, selfplay):
            projected = profile.as_play()
            self.assertIs(type(projected), SearchSettings)
            self.assertEqual(asdict(projected), {key: getattr(profile, key) for key in common})
            self.assertEqual(profile.as_play(simulations=16), SearchSettings(**dict(asdict(projected), simulations=16)))
            self.assertEqual(type(profile)(**asdict(profile)), profile)
            self.assertIs(type(profile.with_overrides(simulations=16)), type(profile))
        for cls in (TrainingSearchSettings, SelfPlaySearchSettings):
            for overrides in ({"simulations": 0}, {"dirichlet_epsilon": 1.1}, {"chance_alpha": -1}, {"max_turns": 3}):
                with self.assertRaises(ValueError):
                    cls(**overrides)
        for overrides in (
            {"full_probability": -1},
            {"full_ratio": 0},
            {"temperature_half_life": 0},
            {"forced_playouts_k": -1},
            {"temperature_start": -1},
        ):
            with self.assertRaises(ValueError):
                SelfPlaySearchSettings(**overrides)
        tree = MCTSSearch(_FixedModel(), settings=play)
        view = snapshot(new_game(seed=42))
        with self.assertRaises(TypeError):
            tree.search(view, opening_seed=42)  # pyright: ignore[reportCallIssue]
        with self.assertRaises(TypeError):
            tree.search(view, apply_root_prior=False)  # pyright: ignore[reportCallIssue]
        for search, bad in (
            (TrainingMCTSSearch, play),
            (TrainingMCTSSearch, selfplay),
            (SelfPlayMCTSSearch, play),
            (SelfPlayMCTSSearch, train),
        ):
            with self.assertRaises(TypeError):
                search(_FixedModel(), settings=bad)
        self.assertEqual(SelfPlayMCTSSearch(_FixedModel()).settings, SelfPlaySearchSettings())
        for settings in (train, selfplay):
            with self.assertRaises(TypeError):
                choose_action(view, "fast", model=_FixedModel(), search_settings=settings)
            with self.assertRaises(TypeError):
                analyze_position(view, "fast", model=_FixedModel(), search_settings=settings)

    def test_search_rejects_mismatched_settings_even_after_construction(self):
        train = TrainingSearchSettings(simulations=16, max_turns=42)
        with self.assertRaisesRegex(TypeError, "as_play"):
            MCTSSearch(_FixedModel(), settings=train)

        view = snapshot(new_game(seed=42))
        live = MCTSSearch(_FixedModel(), settings=train.as_play())
        offline = TrainingMCTSSearch(_FixedModel(), settings=train)
        live.settings = train
        offline.settings = train.as_play()
        with self.assertRaisesRegex(TypeError, "as_play"):
            live.search(view)
        with self.assertRaisesRegex(TypeError, "TrainingSearchSettings"):
            offline.search(view)
        offline.settings = SelfPlaySearchSettings()
        with self.assertRaisesRegex(TypeError, "TrainingSearchSettings"):
            offline.search(view)
        selfplay = SelfPlayMCTSSearch(_FixedModel())
        selfplay.settings = train
        with self.assertRaisesRegex(TypeError, "SelfPlaySearchSettings"):
            selfplay.search(view)

    def test_only_selfplay_adds_training_targets_to_the_shared_search(self):
        self.assertIs(TrainingMCTSSearch.__base__, MCTSSearch)
        self.assertIs(SelfPlayMCTSSearch.__base__, TrainingMCTSSearch)
        view = snapshot(new_game(seed=42))
        common = SearchSettings(simulations=32)
        live = MCTSSearch(_BatchModel(), settings=common, zero_sum_values=True)
        offline = TrainingMCTSSearch(
            _BatchModel(),
            settings=TrainingSearchSettings(
                **asdict(common), max_turns=0, chance_alpha=0, prior_temperature=1, dirichlet_epsilon=0
            ),
            zero_sum_values=True,
        )
        a = live.search(view)
        b = offline.search(view)
        self.assertFalse(hasattr(offline, "_chance_rng"))
        self.assertFalse(hasattr(live, "rng"))
        self.assertFalse(hasattr(offline, "rng"))
        self.assertEqual(a._fields, ("decision", "q"))
        self.assertEqual(a.decision.action, b.decision.action)
        self.assertEqual(a.q, b.q)
        self.assertEqual(live.root_action_values(), offline.root_action_values())
        self.assertIs(type(a), type(b))
        settings = SelfPlaySearchSettings(
            **asdict(common),
            full_probability=1,
            forced_playouts=False,
            chance_alpha=0,
            prior_temperature=1,
            dirichlet_epsilon=0,
        )
        sample = SelfPlayMCTSSearch(_BatchModel(), settings=settings, zero_sum_values=True).search(view)
        self.assertTrue(sample.full_search)
        self.assertEqual(sample.q, b.q)
        self.assertEqual(len(sample.policy_target), len(sample.action_specs))

    def test_root_prior_default_profiles_and_legacy_training_rng(self):
        play, train = SearchSettings(), SelfPlaySearchSettings()
        offline = TrainingMCTSSearch(_FixedModel()).settings
        self.assertEqual(offline.as_play(), play)
        self.assertEqual((offline.prior_temperature, offline.dirichlet_alpha, offline.dirichlet_epsilon), (1, 0.3, 0))
        self.assertEqual((offline.chance_alpha, offline.max_turns), (0, 0))
        self.assertFalse(hasattr(offline, "forced_playouts"))
        for field in ("prior_temperature", "dirichlet_alpha", "dirichlet_epsilon"):
            self.assertFalse(hasattr(play, field))
        self.assertEqual((train.prior_temperature, train.dirichlet_alpha, train.dirichlet_epsilon), (1.1, 0.3, 0.25))
        for priors in ((0.8, 0.2, 0.0), (1.0,)):
            for tau in (1.0, 1.1, 1.2):
                for alpha in (0.3, 1.0, -1.0):
                    rng, reference = Random(42), Random(42)
                    settings = SelfPlaySearchSettings(prior_temperature=tau, dirichlet_alpha=alpha)
                    concentration = alpha if alpha > 0 else 10 / len(priors)
                    noise = _distribution(tuple(reference.gammavariate(concentration, 1) for _ in priors))
                    expected = tuple(0.75 * p + 0.25 * n for p, n in zip(_distribution(priors, tau), noise, strict=True))
                    self.assertEqual(_training_root_priors(priors, settings, rng), expected)
                    self.assertEqual(rng.getstate(), reference.getstate())
        legacy = {"prior_temperature": 1.1, "dirichlet_alpha": 0.3}
        _upgrade_training_priors(legacy)
        self.assertEqual(legacy["dirichlet_epsilon"], 0.25)
        old_off = {"prior_temperature": 1.1, "dirichlet_alpha": 0.0}
        _upgrade_training_priors(old_off)
        self.assertEqual(old_off, {"prior_temperature": 1.0, "dirichlet_alpha": 0.0, "dirichlet_epsilon": 0.0})

    def test_root_priors_only_transform_new_root_observations_and_isolate_cached_trees(self):
        game = act(mixed_reservation_position(0), "take", tokens={"red": 2})
        view = public_view(snapshot(game))
        settings = TrainingSearchSettings(
            simulations=24, trim_tree=False, chance_alpha=0, prior_temperature=1, dirichlet_epsilon=0
        )
        noisy_settings = TrainingSearchSettings(**dict(asdict(settings), prior_temperature=1.1, dirichlet_epsilon=0.25))
        tree = TrainingMCTSSearch(_BatchModel(), settings=noisy_settings)
        self.assertFalse(hasattr(tree, "rng"))
        with patch("gemulator.ai.training.search._root_priors", wraps=_root_priors) as transform:
            tree.search(view)
            noisy = tree.root
            self.assertEqual(len(list(tree.root_observations())), 3)
            self.assertEqual(transform.call_count, 3)
            tree.search(dict(view, revision=99))
            self.assertIs(tree.root, noisy)
            self.assertEqual(transform.call_count, 3)
            tree.settings = settings
            tree.search(view)
            self.assertIsNot(tree.root, noisy)
            self.assertEqual(transform.call_count, 3)
        self.assertFalse(hasattr(tree, "rng"))
        fresh = TrainingMCTSSearch(_BatchModel(), settings=noisy_settings)
        fresh.search(dict(view, revision=99))
        self.assertEqual(fresh.root.choices, noisy.choices)
        fresh.settings = settings
        fresh.search(view)
        self.assertEqual(tree.root_action_values(), fresh.root_action_values())
        self.assertFalse(hasattr(tree, "_chance_rng"))
        self.assertFalse(hasattr(fresh, "_chance_rng"))
        tree.settings = noisy_settings
        tree.search(view, opening_seed=42)
        keyed = tree.root
        tree.search(view, opening_seed=43)
        self.assertIsNot(tree.root, keyed)

    def test_play_and_replay_use_raw_root_priors_in_action_and_return_phases(self):
        game = crowded_game(0, nobles=False)
        settings = SearchSettings(simulations=32)
        model = _BatchModel()
        for board in (game, act(game, "reserve", level=2)):
            view = snapshot(board)
            with self.subTest(phase=view["phase"]):
                expected = MCTSSearch(model, settings=settings, zero_sum_values=True)
                raw = expected.search(view).decision
                played = choose_action(view, "fast", model=model, search_settings=settings)
                report = analyze_position(view, "fast", model=model, search_settings=settings)
                self.assertEqual(played.action, raw.action)
                self.assertEqual(report["recommendation"]["action"], raw.action)
                self.assertEqual(report["root_value"], expected.root_value())
                self.assertEqual(report["recommendation"]["visits"], raw.stats["selected_visits"])

    def test_root_priors_skip_proof_tiebreaks_and_partial_selfplay(self):
        view = snapshot(new_game(seed=42))
        settings = TrainingSearchSettings(simulations=16, chance_alpha=0, prior_temperature=1.2, dirichlet_epsilon=0.25)
        with (
            patch("gemulator.ai.training.search._root_priors", side_effect=AssertionError("unexpected transform")),
            patch(
                "gemulator.ai.training.search._training_root_priors",
                side_effect=AssertionError("unexpected training transform"),
            ),
        ):
            tree = TrainingMCTSSearch(_FixedModel(), settings=settings)
            tree.search(view, root_choices=(0, 1))
            tree.search(view, apply_root_prior=False)
            partial = SelfPlaySearchSettings(simulations=16, full_probability=0)
            training = SelfPlayMCTSSearch(_FixedModel(), settings=partial)
            training.search(view)
        with patch("gemulator.ai.training.search._training_root_priors", wraps=_training_root_priors) as transform:
            full = SelfPlaySearchSettings(simulations=16, full_probability=1)
            training = SelfPlayMCTSSearch(_FixedModel(), settings=full)
            training.search(view)
            transform.assert_called_once()
            self.assertIs(transform.call_args.args[2], training.rng)

    def test_low_budget_pruning_keeps_actual_visits_when_every_edge_would_be_removed(self):
        for budget in (2, 3, 4, 8, 800):
            with self.subTest(budget=budget):
                tree = SelfPlayMCTSSearch(
                    _FixedModel(),
                    settings=SelfPlaySearchSettings(simulations=budget, full_probability=1),
                    zero_sum_values=True,
                )
                result = tree.search(snapshot(new_game(seed=42)))
                actual = tree.root_action_values()
                actions = tree.root.actions
                positive = {index for index, p in zip(actions, result.policy_target, strict=True) if p > 0}
                self.assertTrue(positive)
                self.assertTrue(positive.issubset(actual))
                self.assertGreater(result.decision.stats["selected_visits"], 0)
                self.assertAlmostEqual(sum(result.policy_target), 1.0)
                if budget in (2, 3, 4):
                    self.assertEqual(positive, set(actual))
                    total = sum(n for n, _ in actual.values())
                    self.assertEqual(tuple(result.policy_target), tuple(actual.get(a, (0, None))[0] / total for a in actions))

    def test_terminal_draw_backs_up_zero_for_the_played_purchase(self):
        game = late_game()
        for cid in ("c80", "c85", "c89", "c07"):
            grant(game, 0, cid)
        game["decks"]["1"].remove("c23")
        game["players"][1]["reserved"].append("c23")
        game = act(game, "take", tokens={"white": 2})
        move = {"action": "buy", "card_id": "c23", "player_id": 1}
        self.assertEqual(advance(game, move)["winners"], [0, 1])
        actual = {"step": 1, "through_step": 1, "action": move, "followups": [], "complete": True}
        with patch.dict(SIMULATIONS, fast=24), patch("gemulator.ai.runtime.search_jobs", return_value=1):
            report = analyze_position(snapshot(game), "fast", model=_FixedModel(), actual_operation=actual)
        item = report["actual_operation"]
        self.assertGreater(item["visits"], 0)
        self.assertEqual((item["q"], item["score"], item["win_probability"]), (0, 0, 0.5))

    def test_live_and_replay_break_visit_ties_by_q(self):
        class EqualPriors:
            def predict_position(self, board, actions, slots):
                if board["turn"] == 1:
                    return (1 / 3,) * 3 + (0.0,) * (len(actions) - 3), (0, 0)
                delta = 0.001 if board["players"][0]["tokens"]["red"] else 0.0
                return (1 / len(actions),) * len(actions), (-delta, delta)

        view = snapshot(new_game(seed=15))
        with patch.dict(SIMULATIONS, fast=4):
            live = choose_action(view, "fast", model=EqualPriors())
            replay = analyze_position(view, "fast", model=EqualPriors())
        self.assertEqual([item["visits"] for item in replay["actions"][:3]], [1, 1, 1])
        self.assertGreater(replay["actions"][0]["q"], replay["actions"][1]["q"])
        self.assertEqual(live.action, replay["recommendation"]["action"])

    def test_live_effects_use_only_preexisting_public_targets(self):
        game = new_game(seed=42)
        cid = game["market"]["1"][0]
        give_tokens(game, 1, CARDS[cid]["cost"])
        move = {"action": "reserve", "card_id": cid, "player_id": 0}
        after = advance(game, move)
        effects = public_effects(game, after, move)
        self.assertIn(f"对手原本买得起 {engine.card_description(CARDS[cid])}", effects[0])
        self.assertNotIn("。", "".join(effects))
        self.assertNotIn(game["decks"]["1"][-1], str(effects))
        blind = {"action": "reserve", "level": 1, "player_id": 0}
        self.assertNotIn(game["decks"]["1"][-1], str(public_effects(game, advance(game, blind), blind)))

    def test_live_effects_ignore_both_blind_hands_and_the_draw(self):
        game = new_game(seed=42)
        for player in game["players"]:
            player["reserved"] = [game["decks"]["1"].pop() for _ in range(2)]
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        move = {"action": "reserve", "level": 1, "return_tokens": {"green": 1}, "player_id": 0}
        effects = public_effects(game, advance(game, move), move)
        self.assertIn("退币取舍", effects[0])
        self.assertIn("归还的 1 枚祖母绿换成 1 枚红宝石", effects[0])
        self.assertNotIn("预留已满", str(effects))
        self.assertNotIn("恢复预留", str(effects))
        for player in game["players"]:
            player["reserved"], game["decks"]["1"][:2] = game["decks"]["1"][:2], player["reserved"]
        game["decks"]["1"].reverse()
        self.assertEqual(effects, public_effects(game, advance(game, move), move))

    def test_control_lists_every_tied_public_card_in_stable_order(self):
        game = new_game(seed=42)
        for cid in ("c22", "c14"):
            game["decks"]["1"].append(game["market"]["1"].pop(0))
            put_on_market(game, cid)
        give_tokens(game, 0, {"green": 3})
        give_tokens(game, 1, {"white": 2, "blue": 2, "red": 1, "black": 1})
        take = {"action": "take", "player_id": 0, "tokens": {"white": 1, "blue": 1, "green": 1}}
        expected = public_effects(game, advance(game, take), take)
        targets = " / ".join(engine.card_description(CARDS[cid]) for cid in ("c14", "c22"))
        self.assertIn("一次拿齐 " + targets, expected[-1])
        game["market"]["1"].reverse()
        self.assertEqual(public_effects(game, advance(game, take), take), expected)
        # An opponent's blind reserve is not a public target, even at the same gain.
        game["market"]["1"].remove("c14")
        game["players"][1]["reserved"].append("c14")
        game["market"]["1"].append(game["decks"]["1"].pop())
        self.assertNotIn("c14", str(public_effects(game, advance(game, take), take)))

    def test_live_effects_compare_one_coin_in_a_multi_token_return(self):
        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        move = {
            "action": "take",
            "player_id": 0,
            "tokens": {"white": 1, "red": 1, "black": 1},
            "return_tokens": {"white": 1, "green": 1, "black": 1},
        }
        after = advance(game, move)
        facts = public_effects(game, after, move)
        self.assertIn("归还后仍能购买 " + engine.card_description(CARDS["c01"]), facts[0])
        self.assertIn("归还的 1 枚钻石换成 1 枚缟玛瑙", facts[0])
        tied = " / ".join(engine.card_description(CARDS[cid]) for cid in ("c07", "c59"))
        self.assertIn(tied + " 的缺口从 2 枚降至 1 枚", facts[1])
        self.assertTrue(engine.affordable(after["players"][0], "c01"))
        alternative = advance(game, dict(move, return_tokens={"green": 1, "black": 2}))
        self.assertFalse(engine.affordable(alternative["players"][0], "c01"))

    def test_returning_gold_without_a_worse_swap_lists_the_tied_public_purchases(self):
        game = new_game(seed=2)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        pending = advance(game, {"action": "reserve", "level": 1, "player_id": 0})
        move = {"action": "return_tokens", "player_id": 0, "tokens": {"gold": 1}}
        tied = " / ".join(engine.card_description(CARDS[cid]) for cid in ("c03", "c05", "c38"))
        self.assertEqual(public_effects(pending, advance(pending, move), move)[0], "退币取舍 · 归还后仍能购买 " + tied)

    def test_noble_progress_lists_all_affordable_cards_for_the_last_bonus(self):
        game = new_game(seed=42)
        game["nobles"] = ["n04"]
        for cid in ("c02", "c03", "c04", "c25", "c26", "c27"):
            grant(game, 0, cid)
        game["decks"]["1"].append(game["market"]["1"].pop())
        put_on_market(game, "c24")
        give_tokens(game, 0, {"red": 4, "black": 2})
        buy = {"action": "buy", "card_id": "c24", "player_id": 0}
        expected = public_effects(game, advance(game, buy), buy)
        tied = " / ".join(engine.card_description(CARDS[cid]) for cid in ("c01", "c07"))
        self.assertIn("当前可购买 " + tied + " 补足", expected[0])
        game["market"]["1"].reverse()
        self.assertEqual(public_effects(game, advance(game, buy), buy), expected)

        # A second noble needs another color. Neither one's completion cards should disappear.
        for cid in ("c18", "c19", "c20"):
            grant(game, 0, cid)
        give_tokens(game, 0, {"green": 2})
        game["nobles"].append("n03")
        both = public_effects(game, advance(game, buy), buy)
        self.assertIn("贵族 03", both[0])
        self.assertIn("贵族 04", both[0])
        self.assertIn(tied + " / " + engine.card_description(CARDS["c17"]), both[0])
        game["nobles"].reverse()
        self.assertEqual(public_effects(game, advance(game, buy), buy), both)

    def test_live_effects_reopen_reservations_only_on_three_to_two(self):
        game = new_game(seed=42)
        player = game["players"][0]
        give_tokens(game, 0, {"red": 4, "white": 4, "blue": 2})
        buy = {"action": "buy", "player_id": 0, "card_id": "c07"}
        for count in (1, 2, 3):
            player["reserved"].append(game["market"]["1"].pop(0))
            player["public_reserved"] = player["reserved"].copy()
            facts = public_effects(game, advance(game, buy), buy)
            self.assertEqual("恢复预留" in str(facts), count == 3)
            self.assertNotIn("得分 ·", str(facts))
            self.assertNotIn("代价 ·", str(facts))
        market_buy = dict(buy, card_id="c15")
        self.assertNotIn("恢复预留", str(public_effects(game, advance(game, market_buy), market_buy)))

    def test_live_effects_count_only_one_noble_and_show_denial(self):
        for actor in (0, 1):
            game = new_game(seed=42)
            game["nobles"] = ["n04", "n02"]
            # Both nobles need one more blue bonus.
            for cid in ("c24", "c25", "c26", "c27", "c32", "c33", "c34", "c35", "c00", "c01", "c02"):
                grant(game, actor, cid)
            put_on_market(game, "c31")
            game["decks"]["1"].append(game["market"]["1"].pop())
            give_tokens(game, actor, {"red": 2 if actor == 0 else 4})
            if actor == 0:
                move = {"action": "take", "player_id": 0, "tokens": {"red": 1, "white": 1, "blue": 1}}
                give_tokens(game, 0, {"gold": 1})
            else:
                move = {"action": "reserve", "player_id": 0, "card_id": "c07"}
            text = " ".join(public_effects(game, advance(game, move), move))
            self.assertIn("共 4 点声望", text)
            self.assertIn("贵族 04", text)
            if actor == 1:
                self.assertIn("无法引来", text)
            else:
                self.assertIn("对手仍可先预留", text)

    def test_live_effects_compare_gold_with_the_default_payment(self):
        game = new_game(seed=42)
        for cid in ("c05", "c31"):
            game["decks"]["1"].append(game["market"]["1"].pop(0))
            put_on_market(game, cid)
        give_tokens(game, 0, {"white": 1, "green": 1, "red": 1, "black": 1, "gold": 1})
        give_tokens(game, 1, {"green": 3})
        move = {"action": "buy", "player_id": 0, "card_id": "c05"}
        normal = public_effects(game, advance(game, move), move)
        self.assertNotIn("保留祖母绿", str(normal))
        move["payment"] = {"white": 1, "red": 1, "black": 1, "gold": 1}
        paid = public_effects(game, advance(game, move), move)
        self.assertIn("保留祖母绿", str(paid))
        self.assertIn("一次拿齐 " + engine.card_description(CARDS["c31"]), str(paid))
        self.assertNotIn("。", "".join(paid))
        give_tokens(game, 1, {"gold": 1})
        self.assertNotIn("一次拿齐 c31", str(public_effects(game, advance(game, move), move)))

    def test_live_effects_use_final_stock_and_compare_noble_and_discount_progress(self):
        game = new_game(seed=42)
        game["decks"]["1"].append(game["market"]["1"].pop())
        put_on_market(game, "c24")
        game["nobles"] = ["n04"]
        take = {"action": "take", "player_id": 0, "tokens": {"red": 2}}
        self.assertIn("不能再双取", str(public_effects(game, advance(game, take), take)))
        give_tokens(game, 0, dict.fromkeys(("gold", "blue", "white", "green", "black"), 2))
        exchange = dict(take, return_tokens={"red": 2})
        self.assertEqual(
            public_effects(game, advance(game, exchange), exchange),
            ["退币取舍 · 拿取的宝石已全部原样归还，手中宝石和库存均未改变"],
        )
        buy = {"action": "buy", "player_id": 0, "card_id": "c24"}
        facts = public_effects(game, advance(game, buy), buy)
        self.assertIn("贵族 04", str(facts))
        self.assertIn("还需 钻石卡牌 x3、蓝宝石卡牌 x4，对手还差 8 张", str(facts))
        self.assertIn("各少付 1 枚", str(facts))

    def test_search_records_bind_fields_and_round_trip(self):
        settings = SearchSettings(32, 2, leaf_batch_size=4)
        self.assertEqual((settings.simulations, settings.worlds, settings.cpuct, settings.leaf_batch_size), (32, 2, 0.8, 4))
        self.assertEqual(SearchSettings(**asdict(settings)), settings)
        with self.assertRaises(AttributeError):
            settings.worlds = 1
        with self.assertRaises(ValueError):
            SearchSettings(simulations=0)
        for alpha in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                TrainingSearchSettings(chance_alpha=alpha)
        with self.assertRaises(TypeError):
            SearchSettings(32, simulations=64)

        decision = Decision({"action": "pass"}, "initial", stats={"nodes": 32})
        decision.explanation = "updated"
        payload = {"action": {"action": "pass"}, "explanation": "updated", "stats": {"nodes": 32}}
        self.assertEqual(asdict(decision), payload)
        self.assertEqual(Decision(**payload), decision)
        with self.assertRaises(TypeError):
            Decision({}, "missing stats")

    def test_forced_playouts_requires_a_boolean(self):
        for enabled in (True, False):
            settings = SelfPlaySearchSettings(forced_playouts=enabled, full_probability=1)
            self.assertIs(settings.forced_playouts, enabled)
        for invalid in ("false", "true", 0, 1, 2, None):
            with self.subTest(value=invalid), self.assertRaisesRegex(TypeError, "forced_playouts"):
                SelfPlaySearchSettings(forced_playouts=invalid)

    def test_search_settings_reject_misplaced_legacy_noise_parameters(self):
        for settings in (SearchSettings, TrainingSearchSettings, SelfPlaySearchSettings):
            with self.subTest(settings=settings.__name__):
                for alpha in (0, 0.3, 1):
                    with self.assertRaisesRegex(TypeError, "trim_tree"):
                        settings(800, 3, 0.8, 0.0593, 0.0593, alpha, 1)
                valid = settings(800, 3, 0.8, 0.0593, 0.0593, trim_tree=False, leaf_batch_size=4)
                self.assertIs(valid.trim_tree, False)
                self.assertEqual(valid.leaf_batch_size, 4)

    def test_search_works_without_importing_a_backend(self):
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                """
import sys
from gemulator.ai.mcts.search import MCTSSearch, SearchSettings
from gemulator.engine import new_game, snapshot

class UniformModel:
    def predict_position(self, board, actions, slots):
        return (1.0 / len(actions),) * len(actions), (0.0, 0.0)

tree = MCTSSearch(UniformModel(), settings=SearchSettings(simulations=3))
result = tree.search(snapshot(new_game(seed=42)))
assert result.decision.stats['backend'] == 'custom'
assert result.decision.stats['simulations'] == 3
assert 'numpy' not in sys.modules
assert not any(name.startswith('gemulator.ai.backend') for name in sys.modules)
assert not any(name.startswith('gemulator.ai.training') for name in sys.modules)
assert result._fields == ('decision', 'q')
""",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_replay_win_rate_uses_the_same_search_as_action_scores(self):
        game = act(mixed_reservation_position(), "take", tokens={"red": 2})
        public_card, hidden = game["players"][1]["reserved"]
        public = engine.snapshot(game, 0)
        self.assertEqual(public["players"][1]["reserved"][0]["id"], public_card)
        self.assertTrue(public["players"][1]["reserved"][1]["hidden"])

        class HandModel:
            def predict_position(self, board, actions, slots):
                second = 0.5 if hidden in board["players"][1]["reserved"] else -0.5
                value = second if board["current_player"] == 1 else -second
                return (1 / len(actions),) * len(actions), (value, -value)

        model = HandModel()
        with (
            patch.dict(SIMULATIONS, standard=4),
            patch.object(model, "predict_position", wraps=model.predict_position) as predict,
        ):
            private = analyze_position(engine.snapshot(game, 1), "standard", model=model)
            self.assertEqual(predict.call_count, 4)
            shared = analyze_position(public, "standard", model=model)
        for report, root_value, probabilities in ((private, 0.5, [0.25, 0.75, 0.0]), (shared, -0.5, [0.75, 0.25, 0.0])):
            self.assertEqual(report["root_value"], root_value)
            self.assertEqual(report["recommendation"]["q"], root_value)
            self.assertEqual(report["win_rate"], {"method": "mcts", "probabilities": probabilities})
            self.assertEqual(report["stats"]["nodes"], report["stats"]["simulations"])
        self.assertNotIn(hidden, shared["cards"])
        self.assertTrue(all(item["action"].get("card_id") != hidden for item in shared["actions"]))
        self.assertNotIn(hidden, json.dumps(shared["alternatives"]))

    def test_replay_converts_root_value_and_actual_q_from_the_acting_seat(self):
        game = act(engine.new_game(seed=53), "take", tokens={"red": 2})
        move = next(move for move in legal_moves(game) if move["action"] == "take")
        actual = {"step": 2, "through_step": 2, "action": move, "followups": [], "complete": True}
        with patch.dict(SIMULATIONS, standard=2):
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
        self.assertEqual(report["alternatives"], [])
        self.assertTrue(all(item["q"] is None and item["win_probability"] is None for item in unvisited))

    def test_satisfied_replay_floor_preserves_normal_search_and_batch_boundaries(self):
        game = new_game(seed=31)
        view = snapshot(game)
        settings = SearchSettings(simulations=64)
        normal = MCTSSearch(_BatchModel(), settings=settings)
        replay = MCTSSearch(_BatchModel(), settings=settings)
        expected = normal.search(view)
        # This action is visited naturally but would not be the first PUCT pick.
        plan = legal_moves(game)[5]
        actual = replay.search(view, root_visit_floor=(plan, 3))
        self.assertEqual(actual.decision.stats["played_visit_floor"], 3)
        self.assertEqual(replay.model.batch_sizes, normal.model.batch_sizes)
        self.assertEqual(replay.root_action_values(), normal.root_action_values())
        self.assertEqual(actual.q, expected.q)
        self.assertEqual(actual.decision.action, expected.decision.action)

    def test_replay_only_fills_the_tail_shortfall_including_pending_visits(self):
        trace = []

        class TraceSearch(MCTSSearch):
            def _simulate(self, world, seed, observer, cancelled, choices, opening, pending):
                root = self._root
                completed = root.visits[0]
                queued = (root.virtual or {}).get(0, 0)
                accepted = super()._simulate(world, seed, observer, cancelled, choices, opening, pending)
                if accepted:
                    trace.append((opening, completed, queued))
                return accepted

        game = new_game(seed=31)
        tree = TraceSearch(_BatchModel(), settings=SearchSettings(simulations=64, worlds=3))
        result = tree.search(snapshot(game), root_visit_floor=(legal_moves(game)[0], 8))
        # Root expansion consumes one simulation. The last eight start mid-batch.
        self.assertEqual(len(trace), 63)
        self.assertTrue(all(opening is None for opening, _, _ in trace[:-8]))
        _, completed, queued = trace[-8]
        self.assertGreater(queued, 0)
        missing = 8 - completed - queued
        self.assertTrue(0 < missing < 8)
        self.assertEqual([opening for opening, _, _ in trace[-8:]], [0] * missing + [None] * (8 - missing))
        self.assertEqual(result.decision.stats["played_visit_floor"], 8)
        self.assertEqual(tree._root.visits[0], 8)
        self.assertEqual(tree._root.in_flight, 0)

    def test_replay_spends_floor_on_the_blind_reservation_and_recorded_return(self):
        game = engine.new_game(seed=53)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        game["players"][1]["reserved"] = [game["decks"]["1"].pop()]
        move = {"action": "reserve", "level": 2, "player_id": 0}
        returned = {"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0}
        actual = {
            "step": 1,
            "through_step": 1,
            "action": move,
            "followups": [returned],
            "complete": True,
            "return_view": snapshot(advance(game, move)),
        }
        model = _BatchModel()
        with patch.dict(SIMULATIONS, standard=17):
            report = analyze_position(engine.snapshot(game), "standard", model=model, actual_operation=actual)
        self.assertGreater(max(model.batch_sizes), 1)
        played = report["actual_operation"]
        self.assertEqual(report["stats"]["simulations"], 17)
        self.assertEqual(report["stats"]["played_visit_floor"], 3)
        self.assertGreaterEqual(played["visits"], 3)
        self.assertEqual((played["status"], played["expected"], played["followups"]), ("scored", False, []))
        self.assertEqual(played["action"], dict(move, return_tokens={"gold": 1}))
        self.assertNotIn("return_tokens", move)
        self.assertTrue(played["after_draw"])
        self.assertEqual(report["stats"]["return_simulations"], 17)
        self.assertEqual(report["stats"]["nodes"], 34)
        self.assertEqual(report["stats"]["return_candidates"], len(report["return_options"]))
        self.assertEqual(sum(item["visits"] for item in report["return_options"]), 16)
        self.assertEqual(report["stats"]["root_candidates"], len(legal_moves(game)))
        self.assertEqual([item["action"] for item in report["actions"] if item["action"].get("level") == 2], [move])
        self.assertAlmostEqual(played["win_probability"], (1 + played["q"]) / 2)
        self.assertEqual(sum(item["visits"] for item in report["actions"]), 16)

    def test_replay_alternatives_keep_close_scores_in_visit_order(self):
        game = new_game(seed=42)
        options = [
            {"action": move, "score": score, "visits": visits}
            for move, score, visits in zip(legal_moves(game)[:5], (4.1, 2.09, 2.1, 5.0, 3.9), (50, 20, 15, 10, 5), strict=True)
        ]
        alternatives = _replay_alternatives(options, game)
        self.assertEqual([item["score"] for item in alternatives], [2.1, 5.0])
        options[0]["score"] = None
        self.assertEqual(_replay_alternatives(options, game), [])

    def test_replay_alternatives_distinguish_proofs_from_search_scores(self):
        game = new_game(seed=42)
        best, estimate, proof = legal_moves(game)[:3]
        options = [
            {"action": best, "score": 100.0, "visits": 20, "forced_win": True},
            {"action": estimate, "score": 100.0, "visits": 10},
            {"action": proof, "score": 100.0, "visits": 0, "forced_win": True},
        ]
        self.assertEqual(_replay_alternatives(options[:2], game), [])
        (alternative,) = _replay_alternatives(options, game)
        self.assertEqual(alternative["action"], proof)
        losses = [{"action": move, "score": -100.0, "visits": 10} for move in (best, estimate)]
        self.assertEqual(_replay_alternatives(losses, game), [])

    def test_replay_ranks_targets_then_searches_the_return_with_a_full_budget(self):
        game = new_game(seed=53)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        card = game["market"]["1"][0]

        class ReturnModel:
            def predict_position(self, board, actions, slots):
                if board["turn"] == 1:
                    plan = opening if board["phase"] == "action" else {"action": "return_tokens", "tokens": {"red": 1}}
                    (index,) = action_indices(board, (plan,), slots)
                    return tuple(float(i == index) for i in actions), (0, 0)
                # A positive value for the opponent when the mover gave up gold.
                value = 0.6 if board["players"][0]["tokens"]["gold"] == 0 else -0.4
                if board["current_player"] == 0:
                    value = -value
                return (1 / len(actions),) * len(actions), (value, -value)

        for target in ({"level": 2}, {"card_id": card}):
            # Each world expands its return node before visiting a return.
            with self.subTest(target=target), patch.dict(SIMULATIONS, fast=7):
                opening = dict(target, action="reserve", player_id=0)
                recommendation = dict(opening, return_tokens={"red": 1})
                move = dict(opening, return_tokens={"gold": 1})
                actual = {
                    "step": 1,
                    "through_step": 1,
                    "action": move,
                    "followups": [],
                    "complete": True,
                    "return_view": snapshot(advance(game, opening)),
                }
                model = ReturnModel()
                store = GameStore(model=model)
                store._game = game
                store._controllers = ["ai", "human"]
                store._ai_levels = ["fast", "fast"]
                store._start_history()
                live = store.ai_step(game["revision"])["last_ai"][0]
                self.assertNotIn("comparisons", live)
                self.assertIn("退币取舍", live["effects"][0])
                self.assertEqual(live["stats"]["simulations"], 14)
                if "level" in target:
                    self.assertNotIn(game["decks"]["2"][-1], json.dumps(live))
                    self.assertNotIn("selected_visits", live["stats"])
                else:
                    # Live search has no reserved visit for the recorded alternative.
                    self.assertEqual(live["stats"]["selected_visits"], 6)
                report = analyze_position(snapshot(game), "fast", model=model, actual_operation=actual)
                best, played = report["recommendation"], report["actual_operation"]
                returned = report["return_decision"]
                self.assertEqual(best["action"], opening)
                self.assertNotIn("归还", best["explanation"])
                self.assertEqual(returned["recommendation"]["action"]["tokens"], {"red": 1})
                self.assertIn("归还 红宝石 x1", returned["recommendation"]["explanation"])
                self.assertEqual(returned["actual"]["action"]["tokens"], {"gold": 1})
                self.assertEqual(played["action"], move)
                self.assertGreaterEqual(played["visits"], 1)
                self.assertEqual((best["visits"], returned["recommendation"]["visits"]), (6, 5))
                self.assertEqual(report["alternatives"], [])
                self.assertGreater(returned["recommendation"]["score"] - returned["actual"]["score"], 2.0)
                self.assertEqual(returned["alternatives"], [])
                self.assertEqual(played["opening"]["visits"], best["visits"])
                self.assertEqual((played["visits"], report["stats"]["return_simulations"]), (1, 7))
                self.assertEqual(sum(item["visits"] for item in report["return_options"]), 6)
                self.assertNotIn("after_draw", best)
                parent = report["actions"][0]
                self.assertEqual(parent["action"], opening)
                self.assertEqual(parent["visits"], 6)
                self.assertEqual(sum(item["visits"] for item in parent["return_options"]), 3)
                self.assertEqual(parent["return_options"][0]["action"], recommendation)
                self.assertEqual(best["q"], parent["q"])
                self.assertEqual(played["opening"]["q"], parent["q"])
                self.assertAlmostEqual(played["win_probability"], 0.2)
                self.assertEqual(played["score"], -60.0)
                reference = MCTSSearch(model, settings=SearchSettings(simulations=7), zero_sum_values=True)
                reply = {"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0}
                reference.search(actual["return_view"], root_visit_floor=(reply, 1))
                values = reference.root_action_values()
                for item in report["return_options"]:
                    reply["tokens"] = item["action"]["return_tokens"]
                    (index,) = action_indices(reference.root.board, (reply,), reference.root.slots)
                    self.assertEqual((item["visits"], item["q"]), values.get(index, (0, None)))
                self.assertEqual(returned["recommendation"]["q"], report["return_options"][0]["q"])
                option = report["decks"]["2"] if "level" in target else report["cards"][card]["alternatives"]["reserve"]
                self.assertEqual(option["action"], opening)
                self.assertEqual(option["q"], best["q"])
                for tier in game["decks"].values():
                    tier.reverse()
                replay = analyze_position(snapshot(game), "fast", model=model, actual_operation=actual)
                self.assertEqual(replay["recommendation"], best)
                self.assertEqual(replay["actual_operation"], played)

    def test_actual_replacement_changes_only_return_ratings_and_blind_draws_stay_private(self):
        game = new_game(seed=65)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        first = game["decks"]["1"][-1]

        class ReplacementModel:
            def predict_position(self, board, actions, slots):
                value = 0.6 if first in board["market"]["1"] else -0.6
                if board["current_player"] == 1:
                    value = -value
                return (1 / len(actions),) * len(actions), (value, -value)

        def report(target, viewer, inline):
            store = GameStore(model=ReplacementModel())
            store._game = game
            store._start_history()
            move = dict(target, action="reserve", player_id=0, revision=game["revision"])
            if inline:
                store.action(dict(move, return_tokens={"gold": 1}))
            else:
                pending = store.action(move)
                store.action(
                    {"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0, "revision": pending["revision"]}
                )
            with patch.dict(SIMULATIONS, fast=24):
                return store.analysis(0, viewer=viewer, level="fast")

        visible = {"card_id": game["market"]["1"][0]}
        blind = {"level": 1}
        left = report(visible, 0, True)
        self.assertEqual(left["actual_operation"], report(visible, 0, False)["actual_operation"])
        public = report(blind, 1, False)
        game["decks"]["1"].reverse()
        right = report(visible, 0, False)
        for field in ("actions", "win_rate", "root_value", "recommendation", "alternatives", "cards", "decks"):
            self.assertEqual(left[field], right[field])
        for result in (left, right):
            # The uniform model explores a take first. The recorded reservation
            # only receives its three missing visits at the end of this search.
            self.assertEqual(result["recommendation"]["action"]["action"], "take")
            opening = result["actual_operation"]["opening"]
            self.assertEqual(opening["action"]["card_id"], visible["card_id"])
            self.assertEqual(opening["visits"], 3)
            self.assertEqual(result["return_decision"]["recommendation"]["q"], result["return_options"][0]["q"])
            self.assertEqual(result["stats"]["return_simulations"], 24)
        self.assertEqual(left["return_decision"]["revealed_card"], first)
        self.assertNotEqual(right["return_decision"]["revealed_card"], first)
        self.assertEqual(left["actual_operation"]["score"], 60.0)
        self.assertEqual(right["actual_operation"]["score"], -60.0)
        self.assertTrue(public["actual_operation"]["expected"])
        hidden = report(blind, 1, True)
        for field in ("actual_operation", "recommendation", "return_options", "return_decision"):
            self.assertEqual(public[field], hidden[field])
        self.assertIsNone(public["return_decision"]["revealed_card"])
        self.assertNotIn("return_view", public["actual_operation"])

    def test_pending_reservation_scores_only_the_opening(self):
        game = new_game(seed=65)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        for target in ({"level": 1}, {"card_id": game["market"]["1"][0]}):
            with self.subTest(target=target), patch.dict(SIMULATIONS, fast=24):
                store = GameStore(model=_FixedModel())
                store._game = deepcopy(game)
                store._start_history()
                move = dict(target, action="reserve", player_id=0, revision=game["revision"])
                state = store.action(move)
                self.assertEqual(state["phase"], "return_tokens")
                pending = {}
                for viewer in (0, 1):
                    report = store.analysis(0, viewer=viewer, level="fast")
                    played = report["actual_operation"]
                    pending[viewer] = played
                    self.assertEqual(played["status"], "scored")
                    self.assertNotIn("return_tokens", played["action"])
                    self.assertNotIn("return_decision", report)
                    self.assertNotIn("after_draw", played)
                    self.assertNotIn("return_simulations", report["stats"])
                    candidate = next(x for x in report["actions"] if x["action"] == played["action"])
                    for key in ("q", "score", "visits", "win_probability"):
                        self.assertEqual(played[key], candidate[key])
                store.action({"action": "return_tokens", "tokens": {"gold": 1}, "player_id": 0, "revision": state["revision"]})
                for viewer in (0, 1):
                    finished = store.analysis(0, viewer=viewer, level="fast")
                    self.assertIn("return_decision", finished)
                    for key in ("q", "score", "visits", "win_probability"):
                        self.assertEqual(finished["actual_operation"]["opening"][key], pending[viewer][key])

    def test_replay_take_uses_the_main_recommendations_return(self):
        game = crowded_game(0, nobles=False)

        def rate_takes(tree, known):
            ratings = _ratings(tree, known)
            for item in ratings.values():
                move = item["action"]
                if move["action"] == "take":
                    item.update(visits=1, q=0.5)
                    if move["return_tokens"] == {"green": 2, "red": 1}:
                        item.update(visits=20, q=0.1)
            return ratings

        with patch.dict(SIMULATIONS, fast=8), patch("gemulator.ai.runtime._ratings", side_effect=rate_takes):
            report = analyze_position(snapshot(game), "fast", model=_FixedModel())
        best = report["recommendation"]
        self.assertEqual(best["visits"], 20)
        option = next(x for x in report["take_options"] if x["action"]["tokens"] == best["action"]["tokens"])
        self.assertEqual(option["action"], best["action"])
        self.assertEqual(option["visits"], best["visits"])

    def test_replay_card_prefers_the_most_visited_payment_and_action(self):
        game = engine.new_game(seed=42)
        card = game["market"]["1"][0]
        give_tokens(game, 0, dict(CARDS[card]["cost"], gold=1))

        def rate_payments(tree, known):
            ratings = _ratings(tree, known)
            for item in ratings.values():
                move = item["action"]
                if move.get("card_id") != card:
                    continue
                if move["action"] == "reserve":
                    item.update(visits=reserve_visits, q=0.4)
                elif "payment" in move:
                    item.update(visits=1, q=0.3)
                else:
                    item.update(visits=5, q=-0.2)
            return ratings

        with patch.dict(SIMULATIONS, standard=16), patch("gemulator.ai.runtime._ratings", side_effect=rate_payments):
            for reserve_visits, best in ((2, "buy"), (5, "reserve"), (8, "reserve")):
                with self.subTest(reserve_visits=reserve_visits):
                    report = analyze_position(engine.snapshot(game), "standard", model=_FixedModel())
                    rating = report["cards"][card]
                    purchase = rating["alternatives"]["buy"]
                    self.assertEqual((purchase["visits"], purchase["score"]), (5, -20.0))
                    self.assertEqual(purchase["action"]["payment"], engine.default_payment(game["players"][0], card))
                    self.assertEqual(rating["best_action"], best)
                    self.assertEqual(rating["score"], rating["alternatives"][best]["score"])
                    self.assertTrue(
                        any(item["action"].get("card_id") == card and item["score"] == 30.0 for item in report["actions"])
                    )

            reserve_visits = 0
            reserve = {"action": "reserve", "card_id": card, "player_id": 0}
            (index,) = action_indices(game, (reserve,), noble_slots(game))
            with patch("gemulator.ai.runtime._proof_depths", return_value={index: 2}):
                report = analyze_position(snapshot(game), "standard", model=_FixedModel())
            rating = report["cards"][card]
            self.assertEqual((rating["best_action"], rating["score"]), ("reserve", 100.0))
            self.assertEqual(rating["alternatives"]["buy"]["visits"], 5)

    def test_cancelled_batch_releases_virtual_visits_before_tree_reuse(self):
        model = _BatchModel()
        settings = SearchSettings(simulations=17, worlds=1, leaf_batch_size=4)
        tree = MCTSSearch(model, settings=settings)
        game = snapshot(new_game(seed=53))
        with self.assertRaises(SearchStopped):
            tree.search(game, cancelled=lambda: bool(model.batch_sizes))
        self.assertEqual(model.batch_sizes, [4])
        self.assertEqual(len(tree._positions), 1)
        self.assertTrue(all(node.in_flight == 0 and node.virtual is None for node in tree._tree_nodes))
        tree.search(game)
        self.assertEqual(sum(count for count, _ in tree.root_action_values().values()), 17)
        self.assertTrue(all(node.in_flight == 0 and node.virtual is None for node in tree._tree_nodes))

    def test_local_widening_counts_only_scheduled_visits_and_preserves_the_parent(self):
        game = new_game(seed=42)
        card = game["market"]["1"][0]
        give_tokens(game, 0, CARDS[card]["cost"])
        view = snapshot(game)
        moves = legal_moves(game)
        for move in (
            {"action": "buy", "player_id": 0, "card_id": card},
            {"action": "reserve", "player_id": 0, "card_id": card},
            {"action": "reserve", "player_id": 0, "level": 1},
        ):
            index = moves.index(move)
            live = MCTSSearch(_BatchModel(), settings=SearchSettings(simulations=25, worlds=1))
            live.search(view, root_choices=(index,))
            self.assertEqual(len(live._root.children), 1)
            self.assertFalse(hasattr(live, "_chance_rng"))
            for visits, count in ((7, 1), (8, 2), (23, 2), (24, 3)):
                with self.subTest(move=move, visits=visits):
                    settings = SelfPlaySearchSettings(simulations=visits + 1, worlds=1, full_probability=1)
                    tree = SelfPlayMCTSSearch(_BatchModel(), settings=settings)
                    result = tree.search(view, root_choices=(index,))
                    self.assertEqual(result.decision.action, move)
                    (action,) = action_indices(game, (move,), noble_slots(game))
                    self.assertEqual(tree.root_action_values()[action][0], visits)
                    self.assertEqual(len(tree._root.children), count)
                    for (_, reveal), child in tree._root.children.items():
                        drawn = reveal[1] if move["action"] == "buy" else reveal
                        self.assertIn(drawn, game["decks"]["1"])
                        after = next(p.board for (node, _), p in tree._positions.items() if node is child)
                        self.assertCountEqual(after["decks"]["1"] + [drawn], game["decks"]["1"])
                    self.assertCountEqual(tree.root.board["decks"]["1"], game["decks"]["1"])

    def test_root_constraints_resolve_physical_indices_before_cache_lookup(self):
        game = new_game(seed=42)
        tree = MCTSSearch(_BatchModel(), settings=SearchSettings(simulations=8, trim_tree=False))
        reserve = {"action": "reserve", "player_id": 0, "card_id": "c07"}
        original = legal_moves(game).index(reserve)
        first = tree.search(snapshot(game), root_choices=(original,))
        self.assertEqual(first.decision.action, reserve)
        root = tree.root
        game["market"]["1"].reverse()
        changed = legal_moves(game)
        self.assertNotEqual(changed[original], reserve)
        self.assertEqual(tree.search(snapshot(game), root_choices=(original,)).decision.action, changed[original])
        self.assertIsNot(root, tree.root)
        self.assertEqual(tree.search(snapshot(game), root_choices=(changed.index(reserve),)).decision.action, reserve)
        self.assertIs(tree.root, root)

    def test_information_set_merges_an_opponents_blind_draws(self):
        game = new_game(seed=42)
        take = {"action": "take", "player_id": 0, "tokens": {"white": 2}}
        after_take = advance(game, take)
        blind = {"action": "reserve", "player_id": 1, "level": 1}
        (blind_id,) = action_indices(after_take, (blind,), noble_slots(after_take))
        draws = set()

        class PreferBlind(_BatchModel):
            def predict_position(self, board, actions, slots):
                if board["current_player"] == 1 and blind_id in actions:
                    return tuple(float(a == blind_id) for a in actions), (0, 0)
                return super().predict_position(board, actions, slots)

        class TrackDraws(MCTSSearch):
            def _transition(self, board, move, level, observer):
                after, revealed = super()._transition(board, move, level, observer)
                if move == blind and board["turn"] == 2:
                    draws.add(after["players"][1]["reserved"][-1])
                return after, revealed

        tree = TrackDraws(PreferBlind(), settings=SearchSettings(simulations=36, worlds=3))
        tree.search(snapshot(game), root_choices=(legal_moves(game).index(take),))
        self.assertGreater(len(draws), 1)
        opponent = next(iter(tree._root.children.values()))
        children = [(event, child) for (action, event), child in opponent.children.items() if action == blind_id]
        self.assertEqual(len(children), 1)
        event, child = children[0]
        self.assertIsNone(event)
        self.assertGreater(child.n, 1)
        self.assertFalse(hasattr(child, "board"))

    def test_information_set_uses_revealed_card_instead_of_seed(self):
        game = new_game(seed=42)
        deck = game["decks"]["1"]
        draws = {}
        for seed in range(128):
            card = prepare_draw(game, "1", seed)["decks"]["1"][-1]
            draws.setdefault(card, []).append(seed)
        card, seeds = next((card, seeds) for card, seeds in draws.items() if len(seeds) > 1)
        other_card, other_seeds = next((other, values) for other, values in draws.items() if other != card)
        self.assertIn(other_card, deck)
        settings = SearchSettings(simulations=30)
        for move in (
            {"action": "reserve", "player_id": 0, "level": 1},
            {"action": "reserve", "player_id": 0, "card_id": game["market"]["1"][0]},
        ):
            (action,) = action_indices(game, (move,), noble_slots(game))
            tree = MCTSSearch(_BatchModel(), settings=settings)
            with patch("gemulator.ai.mcts.search.WORLD_SEEDS", (*seeds[:2], other_seeds[0])):
                tree.search(snapshot(game), root_choices=(legal_moves(game).index(move),))
            self.assertEqual(set(tree._root.children), {(action, card), (action, other_card)})
            self.assertEqual(tree.root_action_values()[action][0], settings.simulations - 1)

    def test_shared_opponent_node_checks_purchase_legality_in_each_world(self):
        game = new_game(seed=42)
        give_tokens(game, 1, {"black": 3})
        cheap = "c00"  # Costs three black gems.
        expensive = next(cid for cid in game["decks"]["1"] if sum(CARDS[cid]["cost"].values()) > 3)

        def with_reserve(card):
            decks = {**game["decks"], "1": [cid for cid in game["decks"]["1"] if cid != card]}
            return dict(game, decks=decks, players=[game["players"][0], dict(game["players"][1], reserved=[card])])

        left, right = with_reserve(cheap), with_reserve(expensive)
        self.assertEqual(snapshot(left), snapshot(right))
        take = {"action": "take", "player_id": 0, "tokens": {"white": 2}}
        after = advance(left, take)
        purchase = next(move for move in legal_moves(after) if move.get("card_id") == cheap and move["action"] == "buy")
        (buy_id,) = action_indices(after, (purchase,), noble_slots(after))
        witnessed = set()

        class PreferPurchase(_BatchModel):
            def predict_position(self, board, actions, slots):
                if board["current_player"] == 1 and board["turn"] == 2:
                    card = board["players"][1]["reserved"][0]
                    witnessed.add((card, buy_id in actions))
                    if buy_id in actions:
                        return tuple(float(action == buy_id) for action in actions), (0, 0)
                return super().predict_position(board, actions, slots)

        tree = MCTSSearch(PreferPurchase(), settings=SearchSettings(simulations=28, worlds=2))
        with patch("gemulator.ai.mcts.search.sample_position", side_effect=(left, right)):
            tree.search(snapshot(left), root_choices=(legal_moves(left).index(take),))
        self.assertEqual(witnessed, {(cheap, True), (expensive, False)})
        self.assertEqual(len(tree._root.children), 1)
        opponent = next(iter(tree._root.children.values()))
        self.assertEqual([reveal for a, reveal in opponent.children if a == (cheap, 0)], [(cheap, None)])
        for (node, _), position in tree._positions.items():
            if node is opponent:
                for local, action in enumerate(position.edge_keys):
                    edge = node.edges[action]
                    self.assertEqual(position.indices[edge], local)
                    self.assertEqual(position.choices[local][0], edge)

    def test_same_revealed_purchase_shares_edges_across_different_blind_slots(self):
        game = new_game(seed=42)
        give_tokens(game, 1, {"white": 1, "black": 2, "green": 2, "gold": 1})
        worlds = []
        for other in ("c00", "c02"):
            world = deepcopy(game)
            for cid in ("c01", other):
                grant(world, 1, cid)
            player = world["players"][1]
            player["reserved"], player["cards"] = player["cards"], []
            worlds.append(world)
        self.assertEqual(snapshot(worlds[0]), snapshot(worlds[1]))
        purchase = {"player_id": 1, "action": "buy", "card_id": "c01"}
        take = {"player_id": 0, "action": "take", "tokens": {"blue": 2}}

        class PreferCard(_BatchModel):
            def predict_position(self, board, actions, slots):
                if board["current_player"] == 1 and board["turn"] == 2:
                    (target,) = action_indices(board, (purchase,), slots)
                    return tuple(float(a == target) for a in actions), (0, 0)
                return super().predict_position(board, actions, slots)

        tree = MCTSSearch(PreferCard(), settings=SearchSettings(simulations=24, worlds=2))
        with patch("gemulator.ai.mcts.search.sample_position", side_effect=worlds):
            tree.search(snapshot(worlds[0]), root_choices=(legal_moves(game).index(take),))
        opponent = next(iter(tree._root.children.values()))
        hands = [p for (node, _), p in tree._positions.items() if node is opponent]
        self.assertEqual(len(hands), 2)
        local_ids, defaults, edges, others = [], [], [], []
        for position in hands:
            i = position.moves.index(purchase)
            local_ids.append(position.actions[i])
            defaults.append(position.choices[i][0])
            purchases = {position.choices[j][0] for j, move in enumerate(position.moves) if move.get("card_id") == "c01"}
            self.assertEqual(len(purchases), 3)  # default, replace white, replace black
            edges.append(purchases)
            others.append(
                {position.choices[j][0] for j, move in enumerate(position.moves) if move.get("card_id") in ("c00", "c02")}
            )
        self.assertNotEqual(local_ids[0], local_ids[1])
        self.assertEqual(defaults[0], defaults[1])
        self.assertEqual(edges[0], edges[1])
        self.assertTrue(others[0] and others[1] and others[0].isdisjoint(others[1]))
        self.assertTrue(edges[0].isdisjoint(others[0] | others[1]))
        self.assertEqual(sum(event == ("c01", None) for _, event in opponent.children), 1)
        self.assertGreater(opponent.visits[defaults[0]], 1)
        self.assertEqual(sum(opponent.visits), opponent.n)

    def test_public_root_keeps_blind_buys_out_of_public_ratings(self):
        base = new_game(seed=42)
        give_tokens(base, 0, {"white": 1, "black": 3, "green": 2})
        worlds = []
        for cid in ("c00", "c02"):
            game = deepcopy(base)
            for card in (cid, "c01"):
                grant(game, 0, card)
            player = game["players"][0]
            player["reserved"], player["cards"] = player["cards"], []
            player["public_reserved"] = ["c01"]
            worlds.append(game)
        view = public_view(snapshot(worlds[0], 1))
        self.assertEqual(view, public_view(snapshot(worlds[1], 1)))

        class PreferHand(_FixedModel):
            def predict_position(self, board, actions, slots):
                if board["turn"] == 1:
                    buys = ({"action": "buy", "card_id": cid} for cid in board["players"][0]["reserved"])
                    targets = action_indices(board, buys, slots)
                    return tuple(0.5 if a in targets else 0.0 for a in actions), (0, 0)
                return super().predict_position(board, actions, slots)

        tree = MCTSSearch(PreferHand(), settings=SearchSettings(simulations=32, worlds=2))
        with patch("gemulator.ai.mcts.search.sample_position", side_effect=worlds):
            tree.search(view)
        private = {key: tree._root.visits[edge] for key, edge in tree._root.edges.items() if isinstance(key, tuple)}
        self.assertEqual(set(private), {("c00", 0), ("c02", 0)})
        self.assertGreater(min(private.values()), 0)
        self.assertTrue(all(isinstance(i, int) for i in tree.root_action_values()))
        public_buy = {"action": "buy", "player_id": 0, "card_id": "c01"}
        (action,) = action_indices(tree.root.board, (public_buy,), tree.root.slots)
        visits = tree.root_action_values()[action][0]
        self.assertGreater(visits, 0)
        self.assertEqual(_ratings(tree, {"c01"})[action]["visits"], visits)
        self.assertEqual(sum(tree._root.visits), 30)  # two separate root evaluations

    def test_indexed_moves_preserve_rules_order_through_market_gaps_and_returns(self):
        game = new_game(seed=31)
        tree = MCTSSearch(_BatchModel())
        game["players"][0]["reserved"].append(game["market"]["1"].pop())
        game["decks"]["1"].clear()
        give_tokens(game, 0, {"blue": 2, "red": 3, "green": 2, "white": 1, "gold": 2})
        for target in ({"level": 2}, {"card_id": game["market"]["3"][1]}):
            reserve = {"action": "reserve", "player_id": 0, **target}
            pending = advance(game, reserve)
            self.assertEqual(pending["phase"], "return_tokens")
            for board in (game, pending, advance(pending, legal_moves(pending)[0])):
                moves = legal_moves(canonical_board(board))
                slots = noble_slots(board)
                expected = action_indices(board, moves, slots)
                for root in (True, False):
                    position = tree._position(board, root=root)
                    self.assertEqual(position.other_moves is None, not root and board["phase"] == "action")
                    self.assertEqual(position.actions, expected)
                    self.assertEqual(position.moves, moves)

    def test_indexed_pass_and_forced_noble_choices(self):
        tree = MCTSSearch(_BatchModel())
        game = scarce_position({}, 1)
        position = tree._position(game)
        self.assertEqual(position.moves, ({"action": "pass", "player_id": 1},))
        self.assertEqual(position.actions, action_indices(game, legal_moves(game), position.slots))
        game = crowded_game(1)
        for phase in ("action", "choose_noble"):
            game["phase"] = phase
            position = tree._position(game)
            self.assertIsNotNone(position.other_moves)
            self.assertEqual(position.moves, legal_moves(canonical_board(game)))
            self.assertEqual(position.actions, action_indices(game, position.moves, position.slots))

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
        tree = MCTSSearch(_BatchModel())
        first, second = tree._position(game), tree._position(other)
        self.assertIs(first.actions, second.actions)
        self.assertIsNot(first.choices, second.choices)
        # The owner can see the card, so a change of identity must invalidate the plans.
        left = tree._position(dict(game, current_player=1))
        right = tree._position(dict(other, current_player=1))
        self.assertIsNot(left.actions, right.actions)
        common = SearchSettings(simulations=24, worlds=12)
        settings = SelfPlaySearchSettings(
            **asdict(common),
            max_turns=0,
            chance_alpha=0,
            full_probability=1,
            forced_playouts=False,
            prior_temperature=1,
            dirichlet_epsilon=0,
        )
        results = [
            SelfPlayMCTSSearch(_BatchModel(), settings=settings, seed=3).search(engine.snapshot(position))
            for position in (game, other)
        ]
        first, second = results
        self.assertEqual(first.decision.action, second.decision.action)
        self.assertEqual(first.policy_target, second.policy_target)
        self.assertEqual(first.q, second.q)
        self.assertEqual(first.decision.stats["samples"], 12)
        exported = engine.snapshot(other)
        exported["players"][1]["reserved"] = engine.snapshot(other, 1)["players"][1]["reserved"]
        sanitized = SelfPlayMCTSSearch(_BatchModel(), settings=settings, seed=3).search(exported)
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
            {position_key(advance(game, move), 0) for move in raw}, {position_key(advance(game, move), 0) for move in moves}
        )
        indices = action_indices(game, moves, noble_slots(game))
        self.assertEqual(len(set(indices)), len(moves))
        self.assertTrue(all(0 <= index < INDEXED_ACTIONS for index in indices))
        tree = MCTSSearch(_FixedModel(), settings=SearchSettings(simulations=1))
        tree.search(snapshot(game))
        root = tree.root
        moves = legal_moves(canonical_board(game))
        indices = action_indices(game, moves, noble_slots(game))
        self.assertEqual(root.actions, indices)
        self.assertEqual(root.moves, moves)
        self.assertEqual(tuple(root.move(i) for i in range(len(indices))), moves)
        # Exported moves must never expose the cached token dictionaries.
        root.move(0)["tokens"].clear()
        root.move(0)["return_tokens"].clear()
        self.assertEqual(root.moves, moves)

    def test_generated_take_matches_validated_turn_and_history(self):
        for count in (0, 8, 9, 10):
            game = new_game(seed=15)
            give_tokens(game, 0, dict.fromkeys(COLORS, count // 5))
            give_tokens(game, 0, {"gold": count % 5})
            before = json.dumps(game)
            takes, _, _ = indexed_moves(game, noble_slots(game))
            for taken, returned, _ in takes:
                expected = advance(game, _take_move(0, taken, returned))
                self.assertEqual(engine._advance_generated_take(game, taken, returned), expected)
            self.assertEqual(json.dumps(game), before)

    def test_sparse_candidate_scan_matches_full_scan_with_ties_and_virtual_losses(self):
        game = new_game(seed=15)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        settings = SearchSettings(simulations=1)
        tree = MCTSSearch(_FixedModel(), settings=settings)
        tree.search(snapshot(game))
        node, position = tree._root, tree.root
        # Different tiny priors can round to the same FPU score.
        position.choices = [(i, (i % 7) * 1e-22) for i in range(len(position.actions))]
        for i in (3, 5, 7):
            node.backup(i, (-0.9, 0.9))
        for i in (0, 1, 0, 7, 2, 6):
            node.reserve(i)
            expected = node.pick(settings, False, position.choices)
            self.assertEqual(node.pick(settings, False, position.choices, position), expected)
        for i in (0, 1, 0, 7, 2, 6):
            node.release(i)
            node.backup(i, (0.5, -0.5))
            expected = node.pick(settings, False, position.choices)
            self.assertEqual(node.pick(settings, False, position.choices, position), expected)

    def test_unvisited_prior_shortcut_respects_ties_pending_and_visited_edges(self):
        settings = SearchSettings(simulations=1)
        tree = MCTSSearch(_FixedModel(), settings=settings)
        tree.search(snapshot(new_game(seed=1)))
        node = tree._root
        choices = ((2, 0.4), (0, 0.4), (1, 0.2))
        self.assertEqual(node.pick(settings, True, choices), 2)
        node.reserve(2)
        self.assertEqual(node.pick(settings, True, choices), 0)
        node.release(2)
        node.backup(1, (1.0, -1.0))
        self.assertEqual(node.pick(settings, True, choices), 1)

    def test_both_seats_must_idle_before_a_fresh_search_excludes_unchanged_returns(self):
        class PreferIdle(_BatchModel):
            def predict_position(self, board, actions, slots):
                if IDLE_TAKE in actions:
                    return tuple(float(a == IDLE_TAKE) for a in actions), (0.0, 0.0)
                return super().predict_position(board, actions, slots)

        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        give_tokens(game, 1, dict(dict.fromkeys(COLORS, 2), red=1, gold=1))
        tree = TrainingMCTSSearch(
            PreferIdle(),
            settings=TrainingSearchSettings(
                simulations=24, max_turns=0, prior_temperature=1, dirichlet_epsilon=0, chance_alpha=0.35
            ),
        )
        for seat in (0, 1):
            move = tree.search(snapshot(game)).decision.action
            self.assertEqual(move, {"action": "take", "player_id": seat, "tokens": {"red": 1}, "return_tokens": {"red": 1}})
            game = advance(game, move)

        # Preload the same root without restrictions, as can happen in a reused arena tree.
        view = snapshot(game)
        idle = tree.search(dict(view, idle_takes=0)).decision.action
        self.assertIn(IDLE_TAKE, tree.root_action_values())
        result = tree.search(view)
        values = tree.root_action_values()
        self.assertNotIn(IDLE_TAKE, values)
        sample = SelfPlayMCTSSearch(
            PreferIdle(), settings=SelfPlaySearchSettings(**asdict(tree.settings), full_probability=1)
        ).search(view)
        self.assertEqual(sample.policy_target[sample.action_specs.index(IDLE_TAKE)], 0)
        self.assertAlmostEqual(sum(sample.policy_target), 1)
        self.assertEqual(sum(n for n, _ in values.values()), 23)
        (chosen,) = action_indices(game, (result.decision.action,), noble_slots(game))
        self.assertEqual(values[chosen][0], max(n for n, _ in values.values()))
        self.assertEqual(snapshot(advance(game, result.decision.action))["idle_takes"], 0)

        actual = {"step": 3, "through_step": 3, "action": idle, "followups": [], "complete": True}
        with patch.dict(SIMULATIONS, standard=24):
            report = analyze_position(view, "standard", model=PreferIdle(), actual_operation=actual)
        self.assertEqual(report["actual_operation"]["visits"], 0)
        self.assertNotIn("played_visit_floor", report["stats"])
        self.assertNotEqual(report["recommendation"]["action"], idle)

    def test_exchanges_allow_a_second_occurrence_but_filter_the_third_at_the_root(self):
        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        give_tokens(game, 1, dict(dict.fromkeys(COLORS, 2), red=1, black=1, gold=2))
        # Both players swap colors and undo their swaps. No turn is an idle take.
        cycle = [
            {"action": "take", "player_id": seat, "tokens": dict.fromkeys(taken, 1), "return_tokens": dict.fromkeys(paid, 1)}
            for seat, taken, paid in (
                (0, ("red", "black"), ("white", "black")),
                (1, ("white", "black"), ("white", "blue")),
                (0, ("white", "blue"), ("red", "blue")),
                (1, ("red", "blue"), ("red", "black")),
            )
        ]
        for move in cycle[:-1]:
            game = advance(game, move)
        repeat = cycle[-1]
        (target,) = action_indices(game, (repeat,), noble_slots(game))

        class PreferRepeat(_BatchModel):
            def predict_position(self, board, actions, slots):
                if target in actions:
                    return tuple(float(a == target) for a in actions), (0.0, 0.0)
                return super().predict_position(board, actions, slots)

        tree = TrainingMCTSSearch(
            PreferRepeat(),
            settings=TrainingSearchSettings(
                simulations=24, max_turns=0, prior_temperature=1, dirichlet_epsilon=0, chance_alpha=0.35
            ),
        )
        second = tree.search(snapshot(game))
        self.assertEqual(second.decision.action, repeat)
        for move in (repeat, *cycle[:-1]):
            game = advance(game, move)
        view = json.loads(json.dumps(snapshot(game)))
        self.assertEqual(view["idle_takes"], 0)
        self.assertIn(repeat, legal_moves(game))
        # Force a cached unrestricted preference and a replay visit floor.
        tree.search(dict(view, take_history=[]))
        self.assertIn(target, tree.root_action_values())
        result = tree.search(view, root_visit_floor=(repeat, 3))
        self.assertNotEqual(result.decision.action, repeat)
        self.assertNotIn(target, tree.root_action_values())
        self.assertNotIn("played_visit_floor", result.decision.stats)
        sample = SelfPlayMCTSSearch(
            PreferRepeat(), settings=SelfPlaySearchSettings(**asdict(tree.settings), full_probability=1)
        ).search(view)
        self.assertEqual(sample.policy_target[sample.action_specs.index(target)], 0)
        self.assertAlmostEqual(sum(sample.policy_target), 1)
        self.assertEqual(sum(n for n, _ in tree.root_action_values().values()), 23)
        # Explicit proof constraints take precedence over the repetition heuristic.
        forced = tree.search(view, root_choices=(tree.root.actions.index(target),))
        self.assertEqual(forced.decision.action, repeat)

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
        position = MCTSSearch(_BatchModel())._position(game)
        self.assertIsNone(position.other_moves)
        self.assertEqual(position.actions, action_indices(game, legal_moves(canonical_board(game)), slots))
        self.assertEqual(position.moves, legal_moves(canonical_board(game)))
        for move in moves:
            after = advance(game, move)
            followups = move["followups"]
            if not isinstance(followups, list):
                self.fail("Each purchase must include a noble choice.")
            self.assertEqual(after["players"][0]["nobles"], [step["noble_id"] for step in followups])

    def test_seeded_draw_is_invariant_to_deck_order(self):
        game = engine.new_game(seed=53)
        alternate = {**game, "decks": {**game["decks"], "2": game["decks"]["2"][::-1]}}
        prepared = prepare_draw(game, "2", 31416)
        shuffled = prepare_draw(alternate, "2", 31416)
        self.assertEqual(prepared["decks"]["2"][-1], shuffled["decks"]["2"][-1])
        self.assertEqual(position_key(game, 0), position_key(alternate, 0))
        self.assertEqual(len(game["decks"]["2"]), 26)


class EntityTests(unittest.TestCase):
    def test_release_model_is_shared_by_native_and_builds(self):
        data = deployment_bytes(DEFAULT_MODEL)
        url = "https://github.com/T0nyX1ang/gemulator/releases/download/v1.2.3/entity-v3.bin.gz"
        with TemporaryDirectory() as directory, patch("gemulator.ai.mcts.checkpoint.urlopen") as download:
            target = Path(directory) / DEFAULT_MODEL.name
            info = {"version": "1.2.3", "sha256": sha256(data).hexdigest()}
            target.with_name("config.json").write_text(json.dumps(info), encoding="utf-8")
            with patch("gemulator.ai.mcts.checkpoint.DEFAULT_MODEL", target):
                download.return_value = BytesIO(data)
                self.assertEqual(deployment_bytes(target), data)
                self.assertEqual(target.read_bytes(), data)
                self.assertEqual(read_state(target)["schema"], ENTITY_SCHEMA)
                download.assert_called_once_with(url, timeout=60)

                target.write_bytes(b"stale")
                download.return_value = BytesIO(data)
                self.assertEqual(read_state(target)["schema"], ENTITY_SCHEMA)
                self.assertEqual(target.read_bytes(), data)
                self.assertEqual(download.call_count, 2)

    def test_invalid_release_version_stops_before_download(self):
        with TemporaryDirectory() as directory, patch("gemulator.ai.mcts.checkpoint.urlopen") as download:
            target = Path(directory) / DEFAULT_MODEL.name
            manifest = target.with_name("config.json")
            with patch("gemulator.ai.mcts.checkpoint.DEFAULT_MODEL", target):
                for version in (None, 123, "v1.2.3", "1.2.3/other"):
                    with self.subTest(version=version):
                        manifest.write_text(json.dumps({"version": version, "sha256": "0" * 64}), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "model version"):
                            deployment_bytes(target)
                download.assert_not_called()

    def test_release_failure_preserves_previous_model(self):
        with TemporaryDirectory() as directory, patch("gemulator.ai.mcts.checkpoint.urlopen") as download:
            target = Path(directory) / DEFAULT_MODEL.name
            target.write_bytes(b"previous")
            info = {"version": "1.2.3", "sha256": "0" * 64}
            manifest = target.with_name("config.json")
            manifest.write_text(json.dumps(info), encoding="utf-8")
            with patch("gemulator.ai.mcts.checkpoint.DEFAULT_MODEL", target):
                download.return_value = BytesIO(b"wrong model")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    deployment_bytes(target)
                download.side_effect = OSError("offline")
                with self.assertRaisesRegex(OSError, "offline"):
                    read_state(target)
                self.assertEqual(target.read_bytes(), b"previous")
                self.assertFalse(list(target.parent.glob("*.tmp")))

    def test_custom_and_bundled_checkpoints_do_not_download(self):
        data = deployment_bytes(DEFAULT_MODEL)
        with TemporaryDirectory() as directory, patch("gemulator.ai.mcts.checkpoint.urlopen") as download:
            local = Path(directory) / DEFAULT_MODEL.name
            local.write_bytes(data)
            self.assertEqual(deployment_bytes(local), data)
            with patch("gemulator.ai.mcts.checkpoint.DEFAULT_MODEL", local), patch.object(sys, "frozen", True, create=True):
                self.assertEqual(read_state(local)["schema"], ENTITY_SCHEMA)
            download.assert_not_called()

    def test_checkpoint_uses_one_version_field(self):
        state = read_state(DEFAULT_MODEL)
        self.assertEqual(set(state), {"schema", "entity", "state"})
        self.assertEqual(state["schema"], ENTITY_SCHEMA)
        with self.assertRaises(ValueError):
            ModelWeights.from_dict(dict(state, schema="unknown"))
        del state["schema"]
        with self.assertRaises(ValueError):
            ModelWeights.from_dict(state)

    def test_fp32_checkpoint_round_trip(self):
        original = ModelWeights.from_dict(read_state(DEFAULT_MODEL))
        packed = binary_model_bytes(original)
        self.assertEqual(gzip.decompress(DEFAULT_MODEL.read_bytes()), packed)
        self.assertEqual(deployment_bytes(DEFAULT_MODEL), DEFAULT_MODEL.read_bytes())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(packed)
            self.assertEqual(read_state(path), original.to_dict())
            path.write_bytes(packed[:-4])
            with self.assertRaises(ValueError):
                read_state(path)

    def test_batched_rollouts_keep_whole_game_samples_and_seeds(self):
        checked = []

        class Adapter:
            def analyze_batch(self, positions, *, simulations, prior_weight):
                checked.extend(view for view, _, _ in positions)
                return [(tuple(1 / len(moves) for _ in moves), 0.0, len(moves)) for _, moves, _ in positions]

        cases = [(31, "train"), (32, "validation"), (33, "train")]
        with patch("gemulator.ai.training.data._worker", (Adapter(), 2, 0, 4, 12, _Focus())):
            individual = [_collect_games([case]) for case in cases]
            batch = _collect_games(cases)
        self.assertEqual(batch[0]["all"], [row for game, *_ in individual for row in game["all"]])
        self.assertEqual(batch[1:], tuple(map(sum, zip(*(game[1:] for game in individual), strict=True))))
        self.assertTrue(checked)
        self.assertTrue(all(view["viewer"] == view["current_player"] and "decks" not in view for view in checked))

        checked.clear()
        focus = _Focus(stages=("mid",), midgame_turn=8, late_game_score=15)
        with patch("gemulator.ai.training.data._worker", (Adapter(), 2, 20, 4, 12, focus)):
            groups, _, _, labeled, _, _ = _collect_games(cases)
        self.assertEqual(labeled, 12)
        self.assertEqual(set(groups), {"mid"})
        self.assertEqual(
            Counter((row[0], row[1][321]) for row in groups["mid"]),
            {
                ("train", 0): 4,
                ("train", 1): 4,
                ("validation", 0): 2,
                ("validation", 1): 2,
            },
        )
        self.assertTrue(all(view["turn"] >= 8 and not view["final_round"] for view in checked[-labeled:]))

        focus = _Focus(stages=("early", "mid", "late"), midgame_turn=999, late_game_score=7)
        self.assertEqual(focus.stage(new_game(seed=31)), "early")
        with patch("gemulator.ai.training.data._worker", (Adapter(), 2, 0, 4, 12, focus)):
            groups, *_ = _collect_games(cases)
        self.assertEqual(set(groups), {"early", "late"})

    def test_selfplay_labels_actor_visible_positions_and_draws(self):
        class UniformModel:
            def predict_position(self, board, actions, slots):
                return (1 / len(actions),) * len(actions), (0.6, -0.6)

        search = SelfPlaySearchSettings(simulations=1, worlds=1, max_turns=2, full_probability=1)
        examples, capped = _play((31, "validation"), UniformModel(), search, 1)
        self.assertTrue(capped)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0][1], encode_entity_board(new_game(seed=31)))
        for seat, (split, state, _, actions, policy, value) in enumerate(examples):
            self.assertEqual(split, "validation")
            self.assertEqual(state[321], seat)
            self.assertEqual(len(actions), len(policy))
            self.assertAlmostEqual(sum(policy), 1)
            self.assertAlmostEqual(value, 0.3)

    def test_evolution_uses_decisive_arena_results(self):
        self.assertTrue(_promoted({"wins": 6, "losses": 4, "draws": 20}, 0.60))
        self.assertFalse(_promoted({"wins": 6, "losses": 5, "draws": 0}, 0.60))
        self.assertFalse(_promoted({"wins": 0, "losses": 0, "draws": 30}, 0.60))

    def test_evolution_resume_checks_run_fields_without_a_version_tag(self):
        with TemporaryDirectory() as directory, patch("gemulator.ai.training.evolve.load_numpy"), patch("builtins.print"):
            run = Path(directory)
            path = run / "run.json"
            checkpoint = run / "initial.json.gz"
            checkpoint.write_bytes(b"checkpoint")
            state = {
                "seed": 0,
                "champion": checkpoint.name,
                "training": {"stop_after_failures": 3},
                "search": asdict(SelfPlaySearchSettings()),
                "history": [{"iteration": 1}],
                "consecutive_failures": 0,
            }
            argv = ["evolve", "--run", directory, "--resume"]
            for saved in (state, dict(state, schema="entity-evolution-1")):
                path.write_text(json.dumps(saved), encoding="utf-8")
                self.assertEqual(train_main(argv), 0)
                restored = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotIn("schema", restored)
                self.assertEqual(restored["history"], state["history"])
                self.assertEqual((run / "checkpoint.json.gz").read_bytes(), checkpoint.read_bytes())
                self.assertFalse((run / "checkpoint.bin.gz").exists())
            for value, flags in (("false", []), (1, ["--forced-playouts"]), (0, ["--no-forced-playouts"])):
                state["search"]["forced_playouts"] = value
                path.write_text(json.dumps(state), encoding="utf-8")
                self.assertEqual(train_main(argv + flags), 1)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), state)
            path.write_text(json.dumps({"seed": 0, "history": []}), encoding="utf-8")
            self.assertEqual(train_main(argv), 1)

    def test_training_streams_use_distinct_reproducible_integer_seeds(self):
        seed = run_seed(None)
        self.assertIs(type(seed), int)
        self.assertEqual(run_seed(None, seed), seed)
        self.assertEqual(run_seed(0, seed), 0)
        streams = [stream.derive(seed, index) for stream in SeedStream for index in (0, 1, 2)]
        self.assertTrue(all(type(value) is int for value in streams))
        self.assertEqual(len(streams), len(set(streams)))
        self.assertEqual(streams, [stream.derive(seed, index) for stream in SeedStream for index in (0, 1, 2)])

    def test_training_cli_preserves_seed_selection_on_resume(self):
        for command, module in (("collect", "data"), ("fit", "fit"), ("arena", "arena"), ("evolve", "evolve")):
            argv = [command, "--run", "unused"]
            if command == "collect":
                argv.extend(("--adapter", "unused.py"))
            cases = (
                ([], None),
                (["--seed", "null"], None),
                (["--seed", "0"], 0),
                (["--resume"], None),
                (["--resume", "--seed", "null"], None),
                (["--resume", "--seed", "543"], 543),
            )
            for options, expected in cases:
                with self.subTest(command=command, options=options), patch(f"gemulator.ai.training.{module}.{command}") as run:
                    self.assertEqual(train_main(argv + options), 0)
                    run.assert_called_once()
                    self.assertEqual(run.call_args.args[0].seed, expected)

    def test_arena_adapter_rejects_bad_policy_and_partial_mapping(self):
        board = new_game(seed=42)
        moves = legal_moves(board)
        n = len(moves)
        policy = [1 / n] * n
        good = [(policy, 0.0, n)]
        self.assertIs(_adapter_policy(good, moves, board, 42, 1, 99)[0], policy)
        for malformed in ({0: 0, 1: 0}, {0, 1}):
            with self.subTest(target=malformed), self.assertRaises(ArenaMappingError):
                _adapter_policy([(malformed, 0.0, 2)], moves[:2], board, 42, 1, 99)
        cases = (
            [],
            [(policy, 0.0)],
            [([0.0] * n, 0.0, 0)],
            [(policy, 0.0, 0)],
            [(policy, 0.0, n - 1)],
            [(policy, 0.0, n + 1)],
            [(policy, 0.0, True)],
            [(policy[:-1], 0.0, n)],
            [([0.0] * n, 0.0, n)],
            [([0.5] * n, 0.0, n)],
            [([float("nan"), *policy[1:]], 0.0, n)],
            [([float("inf"), *policy[1:]], 0.0, n)],
            [([-0.1, *policy[1:]], 0.0, n)],
            [([2.0, *policy[1:]], 0.0, n)],
        )
        for labels in cases:
            with self.subTest(labels=labels), self.assertRaises(ArenaMappingError) as caught:
                _adapter_policy(labels, moves, board, 42, 1, 99)
            details = caught.exception.diagnostic
            self.assertEqual((details["seed"], details["student_seat"], details["adapter_seed"]), (42, 1, 99))
            self.assertEqual(details["view"]["viewer"], board["current_player"])
            self.assertNotIn("decks", details["view"])
            self.assertEqual(details["legal_moves"], moves)

    def test_arena_adapter_mapping_metrics_and_abort(self):
        class Adapter:
            def __init__(self, valid):
                self.valid = valid

            def analyze_batch(self, positions, **kwargs):
                return [([1 / len(moves)] * len(moves), 0.0, len(moves) if self.valid else 0) for _, moves, _ in positions]

        settings = TrainingSearchSettings(max_turns=2, prior_temperature=1.0, dirichlet_epsilon=0.0)
        for valid in (False, True):
            with (
                self.subTest(valid=valid),
                patch("gemulator.ai.training.arena._arena", None),
                patch("gemulator.ai.training.arena.load_model", return_value=_FixedModel()),
                patch("gemulator.ai.training.arena.load_adapter", return_value=Adapter(valid)),
            ):
                _init_arena("student", None, "adapter", [], 4, 4, settings, False)
                if valid:
                    result = play_arena(("adapter", 42, 1))
                    mapping = result["adapter_mapping"]
                    self.assertEqual(mapping["positions"], 1)
                    self.assertEqual(mapping["legal_moves"], mapping["mapped_moves"])
                    self.assertGreater(mapping["legal_moves"], 0)
                else:
                    with self.assertRaises(ArenaMappingError):
                        play_arena(("adapter", 42, 1))

    def test_only_selfplay_samples_moves_with_the_temperature_schedule(self):
        settings = SelfPlaySearchSettings(
            simulations=16,
            full_probability=1,
            forced_playouts=False,
            prior_temperature=1,
            dirichlet_epsilon=0,
            temperature_start=1,
            temperature_end=0,
            temperature_half_life=1,
        )
        view = snapshot(new_game(seed=42))
        rng = Random(42)
        with patch.object(rng, "choices", wraps=rng.choices) as sample:
            tree = SelfPlayMCTSSearch(_FixedModel(), settings=settings, rng=rng)
            tree.search(view)
            sample.assert_called_once()
            self.assertEqual(sample.call_args.args[1], _distribution(tree._root.counts(tree.root.choices), 0.5))

    def test_evolution_arena_uses_live_settings_and_fresh_trees_including_returns(self):
        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        original = TrainingMCTSSearch.search
        seen = []
        trees = []

        def trace(tree, view, **kwargs):
            self.assertIs(type(tree), TrainingMCTSSearch)
            self.assertEqual(tree.settings.as_play(), SearchSettings(simulations=8))
            self.assertEqual(tree.settings.max_turns, 0)
            self.assertEqual(tree.settings.chance_alpha, 0)
            self.assertEqual(
                (tree.settings.prior_temperature, tree.settings.dirichlet_alpha, tree.settings.dirichlet_epsilon), (1, 0.3, 0)
            )
            self.assertFalse(hasattr(tree.settings, "forced_playouts"))
            self.assertNotIn(tree, trees)
            trees.append(tree)
            seen.append(view["phase"])
            result = original(tree, view, **kwargs)
            if view["turn"] == 1 and view["phase"] == "action":
                result.decision.action = {"action": "reserve", "level": 2, "player_id": 0}
            return result

        settings = SelfPlaySearchSettings(
            simulations=8, max_turns=2, full_probability=0, cpuct=2, worlds=1, chance_alpha=1, leaf_batch_size=1
        )
        with (
            TemporaryDirectory() as directory,
            patch("gemulator.ai.training.arena.process_workers", ThreadPoolExecutor),
            patch("gemulator.ai.training.arena._arena", None),
            patch("gemulator.ai.training.arena.new_game", return_value=game),
            patch("gemulator.ai.training.arena.load_model", return_value=_FixedModel()) as load,
            patch("gemulator.ai.runtime.tactics_steps", wraps=tactics_steps) as probe,
            patch.object(TrainingMCTSSearch, "search", trace),
            patch.object(SelfPlaySearchSettings, "selfplay_temperature", side_effect=AssertionError("unexpected sampling")),
            patch.object(MCTSSearch, "_choose_root", autospec=True, side_effect=MCTSSearch._choose_root) as greedy,
            patch("builtins.print"),
        ):
            run = Path(directory)
            checkpoint = run / "model"
            checkpoint.write_bytes(b"checkpoint")
            _evaluate(run, checkpoint, checkpoint, 2, settings, 42, 1)
            report = json.loads((run / "arena-reference-8-checkmate.json").read_text(encoding="utf-8"))
        self.assertTrue(report["enable_checkmate"])
        self.assertEqual(load.call_count, 2)
        self.assertTrue(all(call.kwargs["cache_batches"] for call in load.call_args_list))
        self.assertEqual(seen, ["action", "return_tokens", "action"] * 2)
        self.assertEqual(probe.call_count, 6)
        self.assertEqual(greedy.call_count, 6)
        for result in report["games"]:
            self.assertEqual(result["native_simulations"], [16, 8])
            self.assertTrue(result["turn_cap"])

    def test_arena_matches_live_decisions_including_forced_wins(self):
        win = late_game()
        win["decks"]["1"].remove("c23")
        win["players"][1]["reserved"].append("c23")
        win = act(win, "take", tokens={"white": 2})
        live = SearchSettings(simulations=32)
        settings = TrainingSearchSettings(
            **asdict(live), chance_alpha=0, max_turns=0, prior_temperature=1, dirichlet_epsilon=0
        )
        for game in (new_game(seed=42), mixed_reservation_position(), win):
            view = snapshot(game)
            with self.subTest(phase=view["phase"], turn=view["turn"]):
                expected = choose_action(view, "standard", model=_BatchModel(), search_settings=live)
                actual = _arena_decision(view, _BatchModel(), settings, 42, checkmate=True)
                self.assertEqual(actual.action, expected.action)
                for key in ("method", "simulations", "value", "selected_visits", "checkmate_depth"):
                    self.assertEqual(actual.stats.get(key), expected.stats.get(key))
                if game is win:
                    self.assertTrue(actual.stats["forced_win"])
                    self.assertEqual(actual.stats["simulations"], 0)

    def test_arena_checkpoint_ambiguity_requires_explicit_choice(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            old = run / "checkpoint.json.gz"
            new = run / "checkpoint.bin.gz"
            self.assertEqual(run_checkpoint(run), old)
            new.write_bytes(b"new checkpoint")
            self.assertEqual(run_checkpoint(run), new)
            old.write_bytes(b"old checkpoint")
            with self.assertRaisesRegex(ValueError, "--checkpoint"):
                run_checkpoint(run)
            args = SimpleNamespace(
                run=run,
                checkpoint=new,
                reference=new,
                opponent="reference",
                adapter=None,
                adapter_arg=[],
                pairs=1,
                seed=543,
                simulations=7,
                student_simulations=None,
                leaf_batch_size=1,
                threads=2,
                resume=False,
            )
            with (
                patch("gemulator.ai.training.arena.process_workers", ThreadPoolExecutor),
                patch("gemulator.ai.training.arena._init_arena"),
                patch(
                    "gemulator.ai.training.arena._play",
                    side_effect=lambda c: {"opponent": c[0], "seed": c[1], "student_seat": c[2], "winners": [c[2]]},
                ),
                patch("builtins.print"),
            ):
                result = arena(args)
            self.assertEqual(result["student_sha256"], result["reference_sha256"])
            self.assertEqual((result["enable_checkmate"], result["chance_alpha"]), (True, 0))
            args.checkpoint = None
            with self.assertRaisesRegex(ValueError, "--checkpoint"):
                arena(args)

    def test_arena_root_priors_apply_only_to_the_student_in_either_seat(self):
        settings = TrainingSearchSettings(max_turns=2, chance_alpha=0, prior_temperature=1.1, dirichlet_epsilon=0.1)
        with (
            patch("gemulator.ai.training.arena._arena", None),
            patch("gemulator.ai.training.arena.load_model", return_value=_FixedModel()),
            patch("gemulator.ai.training.search._root_priors", wraps=_root_priors) as transform,
            patch("gemulator.ai.training.search._root_noise_rng", wraps=_root_noise_rng) as rng,
        ):
            for enabled in (False, True):
                _init_arena("student", "reference", None, [], 8, 8, settings, enabled)
                for seat in (0, 1):
                    transform.reset_mock()
                    rng.reset_mock()
                    play_arena(("reference", 42, seat))
                    transform.assert_called_once()
                    rng.assert_called_once()
                    config = transform.call_args.args[1]
                    self.assertEqual((config.prior_temperature, config.dirichlet_epsilon), (1.1, 0.1))
                    self.assertEqual(rng.call_args.args[1]["current_player"], seat)
                    self.assertEqual(rng.call_args.args[3], 42)

    def test_arena_cli_defaults_to_checkmate_with_optional_widening(self):
        with patch("gemulator.ai.training.arena.arena") as run:
            for options, enabled, alpha in (
                ([], True, None),
                (["--chance-alpha", "0.35"], True, 0.35),
                (["--disable-checkmate"], False, None),
                (["--disable-checkmate", "--chance-alpha", "0.5"], False, 0.5),
            ):
                self.assertEqual(train_main(["arena", "--run", "unused", *options]), 0)
                args = run.call_args.args[0]
                self.assertEqual((args.enable_checkmate, args.chance_alpha), (enabled, alpha))

    def test_arena_widens_only_when_proof_needs_search(self):
        game = new_game(seed=42)
        moves = legal_moves(game)
        wins = {i: move for i, move in enumerate(moves) if move.get("level") in (1, 2)}
        self.assertEqual(len(wins), 2)
        settings = TrainingSearchSettings(simulations=64, worlds=1, chance_alpha=0.35, max_turns=2)

        def proof(*args, **kwargs):
            yield from ()
            return wins, {"depth": 1}

        trees = []

        def make_tree(*args, **kwargs):
            tree = TrainingMCTSSearch(*args, **kwargs)
            trees.append(tree)
            return tree

        with (
            patch("gemulator.ai.runtime.tactics_steps", proof),
            patch("gemulator.ai.training.arena.TrainingMCTSSearch", make_tree),
        ):
            decision = _arena_decision(snapshot(game), _BatchModel(), settings, 42, checkmate=True)
            self.assertIn(decision.action, wins.values())
            self.assertTrue(decision.stats["forced_win"])
            self.assertEqual(decision.stats["simulations"], 64)
            self.assertGreater(len(trees[0]._root.children), 2)
            wins.popitem()
            decision = _arena_decision(snapshot(game), _BatchModel(), settings, 42, checkmate=True)
            self.assertEqual(decision.stats["simulations"], 0)
            self.assertEqual(len(trees), 1)
            decision = _arena_decision(snapshot(game), _BatchModel(), settings, 42, checkmate=False)
            self.assertEqual(decision.stats["simulations"], 64)
            self.assertFalse(decision.stats.get("forced_win"))
            self.assertEqual(len(trees), 2)

    def test_standalone_arena_checkmate_only_affects_proofs(self):
        original = TrainingMCTSSearch.search
        traces = []

        def trace(tree, *args, **kwargs):
            self.assertIs(type(tree), TrainingMCTSSearch)
            self.assertEqual(tree.settings.max_turns, 0)
            result = original(tree, *args, **kwargs)
            traces.append((result.decision.action, tree._root.visits, tree._root.edge_q))
            return result

        for alpha in (0, 0.35):
            settings = TrainingSearchSettings(
                max_turns=4, leaf_batch_size=2, chance_alpha=alpha, prior_temperature=1.0, dirichlet_epsilon=0.0
            )
            runs = []
            for enabled in (True, False):
                traces = []
                with (
                    self.subTest(enable_checkmate=enabled, alpha=alpha),
                    patch("gemulator.ai.training.arena._arena", None),
                    patch("gemulator.ai.training.arena.load_model", side_effect=[_BatchModel(), _BatchModel()]) as load,
                    patch("gemulator.ai.runtime.tactics_steps", wraps=tactics_steps) as probe,
                    patch.object(TrainingMCTSSearch, "search", trace),
                ):
                    _init_arena("student", "reference", None, [], 7, 11, settings, enabled)
                    result = play_arena(("reference", 42, 1))
                    self.assertEqual(probe.call_count, 4 if enabled else 0)
                    self.assertTrue(all(call.kwargs["cache_batches"] for call in load.call_args_list))
                    self.assertEqual(result["native_simulations"], [22, 14])
                    self.assertTrue(result["turn_cap"])
                    self.assertEqual([row["mcts"] for row in result["decision_methods"]], [2, 2])
                    self.assertEqual(len(traces), 4)
                runs.append(traces)
            self.assertEqual(*runs)

    def test_arena_resume_only_replays_missing_cases(self):
        def play(case):
            opponent, seed, seat = case
            return {"opponent": opponent, "seed": seed, "student_seat": seat, "winners": [seat]}

        with TemporaryDirectory() as directory:
            run = Path(directory)
            checkpoint = run / "model.json.gz"
            checkpoint.write_bytes(b"reference checkpoint")
            args = SimpleNamespace(
                run=run,
                checkpoint=checkpoint,
                reference=checkpoint,
                opponent="reference",
                adapter=None,
                adapter_arg=[],
                pairs=2,
                seed=543,
                simulations=20,
                enable_checkmate=False,
                student_simulations=None,
                leaf_batch_size=1,
                threads=2,
                resume=False,
            )
            with (
                patch("gemulator.ai.training.arena.process_workers", ThreadPoolExecutor),
                patch("gemulator.ai.training.arena._init_arena"),
                patch("gemulator.ai.training.arena._play", side_effect=play) as worker,
                patch("builtins.print") as output,
            ):
                arena(args)
                result = run / "arena-reference-20.json"
                original = json.loads(result.read_text(encoding="utf-8"))
                self.assertEqual(
                    json.loads(output.call_args.args[0]),
                    {"event": "arena_finished", "opponent": "reference", "student_results": original["totals"]["reference"]},
                )
                progress = result.with_suffix(".partial.json")
                legacy = dict(original, games=original["games"][:2])
                self.assertFalse(legacy.pop("enable_checkmate"))
                self.assertEqual(legacy.pop("chance_alpha"), 0.0)
                legacy.pop("leaf_batch_size")
                self.assertEqual(legacy["prior_temperature"], 1.0)
                self.assertEqual(legacy["dirichlet_epsilon"], 0.0)
                self.assertEqual(legacy["dirichlet_alpha"], 0.3)
                args.resume = True
                args.seed = None
                args.leaf_batch_size = None
                for key in ("prior_temperature", "dirichlet_epsilon"):
                    incomplete = legacy.copy()
                    del incomplete[key]
                    progress.write_text(json.dumps(incomplete), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "settings must match"):
                        arena(args)
                progress.write_text(json.dumps(legacy), encoding="utf-8")
                args.chance_alpha = 0.35
                with self.assertRaisesRegex(ValueError, "settings must match"):
                    arena(args)
                args.chance_alpha = None
                for key, value in (
                    ("prior_temperature", 1.2),
                    ("dirichlet_epsilon", 0.1),
                    ("dirichlet_alpha", 0.5),
                ):
                    setattr(args, key, value)
                    with self.assertRaisesRegex(ValueError, "settings must match"):
                        arena(args)
                    setattr(args, key, None)
                worker.reset_mock()
                arena(args)
                self.assertEqual(worker.call_count, 2)
                self.assertEqual(json.loads(result.read_text(encoding="utf-8")), original)
                self.assertFalse(progress.exists())
                args.enable_checkmate = True
                checked = run / "arena-reference-20-checkmate.json"
                checked.write_text(result.read_text(encoding="utf-8"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "settings must match"):
                    arena(args)
                checked.unlink()
                previous = dict(original, arena_mode="full")
                del previous["enable_checkmate"]
                old_progress = run / "arena-reference-20-full.partial.json"
                old_progress.write_text(json.dumps(previous), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "settings must match"):
                    arena(args)
                previous["checkmate_mode"] = "strict"
                old_progress.write_text(json.dumps(previous), encoding="utf-8")
                worker.reset_mock()
                self.assertTrue(arena(args)["enable_checkmate"])
                worker.assert_not_called()
                args.resume = False
                args.chance_alpha = 0.35
                arena(args)
                report = json.loads(checked.read_text(encoding="utf-8"))
                self.assertEqual((report["enable_checkmate"], report["chance_alpha"]), (True, 0.35))
                self.assertNotIn("arena_mode", report)
                self.assertNotIn("checkmate_mode", report)
                args.resume = True
                args.chance_alpha = 0
                with self.assertRaisesRegex(ValueError, "settings must match"):
                    arena(args)
                args.chance_alpha = None
                worker.reset_mock()
                self.assertEqual(arena(args)["chance_alpha"], 0.35)
                worker.assert_not_called()

                # An old pure-MCTS round must never contribute games to a live evaluation.
                evaluation = run / "round-0001" / "arena"
                evaluation.mkdir(parents=True)
                old = evaluation / result.with_suffix(".partial.json").name
                old.write_text(json.dumps(legacy), encoding="utf-8")
                settings = SelfPlaySearchSettings(simulations=20)
                worker.reset_mock()
                totals = _evaluate(evaluation, checkpoint, checkpoint, 4, settings, 543, 1)
                self.assertEqual(worker.call_count, 4)
                self.assertEqual(json.loads(old.read_text(encoding="utf-8")), legacy)
                current = evaluation / checked.name
                partial = json.loads(current.read_text(encoding="utf-8"))
                partial["games"] = partial["games"][:2]
                progress = current.with_suffix(".partial.json")
                worker.reset_mock()
                for override in ({"prior_temperature": 1.1}, {"dirichlet_epsilon": 0.25}, {"chance_alpha": 0.35}):
                    progress.write_text(json.dumps(partial | override), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "settings must match"):
                        _evaluate(evaluation, checkpoint, checkpoint, 4, settings, 543, 1)
                worker.assert_not_called()
                progress.write_text(json.dumps(partial), encoding="utf-8")
                self.assertEqual(_evaluate(evaluation, checkpoint, checkpoint, 4, settings, 543, 1), totals)
                self.assertEqual(worker.call_count, 2)

    def test_collect_resume_keeps_completed_groups_and_random_seed(self):
        for stages in (("all",), ("early", "mid", "late")):
            with self.subTest(stages=stages), TemporaryDirectory() as directory:
                self._check_collect_resume(Path(directory), stages)

    def _check_collect_resume(self, run, stages):
        calls = []
        stems = {stage: "examples" if stage == "all" else f"examples-{stage}" for stage in stages}

        def results(pool, job, work, **options):
            for item in work:
                calls.append(item)
                examples = {
                    stage: [[split, [index] * 324, [-1] * 3, [1], [1], 0] for _, split in item]
                    for index, stage in enumerate(stages)
                    if stage != "mid"
                }
                count = sum(map(len, examples.values()))
                yield item, (examples, count, count, count, len(item), len(item))
                if not args.resume:
                    raise KeyboardInterrupt

        adapter = run / "adapter.py"
        adapter.write_text("", encoding="utf-8")
        args = SimpleNamespace(
            run=run,
            adapter=adapter,
            adapter_arg=[],
            games=25,
            validation_games=2,
            seed=None,
            simulations=0,
            deep_simulations=0,
            deep_positions=4,
            search_batch=12,
            rollout_batch=25,
            threads=1,
            resume=False,
            overwrite=False,
            stages=stages,
        )
        with (
            patch("gemulator.ai.training.data.process_workers", return_value=nullcontext()),
            patch("gemulator.ai.training.data.work_results", side_effect=results),
            patch("builtins.print"),
        ):
            with self.assertRaises(KeyboardInterrupt):
                collect(args)
            progress = run / "collection.resume.json"
            saved = json.loads(progress.read_text(encoding="utf-8"))
            self.assertEqual(saved["groups"], 1)
            self.assertEqual(set(saved["sizes"]), set(stages))
            if stages == ("all",):
                saved["size"] = saved.pop("sizes")["all"]
                progress.write_text(json.dumps(saved), encoding="utf-8")
            for stem in stems.values():
                with (run / f"{stem}.partial.jsonl.gz").open("ab") as stream:
                    stream.write(b"uncommitted tail")
            args.resume = True
            collect(args)
            collect(args)
        self.assertEqual(
            {path.name for path in run.glob("examples*.jsonl.gz")}, {f"{stem}.jsonl.gz" for stem in stems.values()}
        )
        for index, (stage, stem) in enumerate(stems.items()):
            path = run / f"{stem}.jsonl.gz"
            rows = list(iter_examples(path))
            if stage == "mid":
                self.assertEqual(rows, [])
                self.assertEqual(example_counts(path), {"train": 0, "validation": 0})
            else:
                self.assertEqual([row[0] for row in rows], ["train"] * 25 + ["validation"] * 2)
                self.assertEqual({row[1][0] for row in rows}, {index})
                self.assertEqual(example_counts(path), {"train": 25, "validation": 2})
        self.assertEqual([len(item) for item in calls], [25, 2])
        seeds = Random(saved["settings"]["seed"]).sample(range(2**31), 27)
        self.assertEqual([seed for item in calls for seed, _ in item], seeds)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_fit_resume_restores_optimizer_and_shuffle(self):
        from gemulator.ai.backend.numpy.training import read_fit_state
        from gemulator.ai.training import fit as training

        board = new_game(seed=16)
        slots = noble_slots(board)
        actions = action_indices(board, legal_moves(board), slots)
        state = encode_entity_board(board)
        routing = noble_entities(board, slots)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "samples.jsonl.gz"
            with gzip.open(samples, "wt", encoding="utf-8") as stream:
                for index in range(5):
                    policy = [int(column == index) for column in range(len(actions))]
                    row = ["train" if index < 4 else "validation", state, routing, actions, policy, index / 10]
                    stream.write(json.dumps(row) + "\n")
            args = SimpleNamespace(
                run=root / "interrupted",
                seed=None,
                examples=[samples],
                initial=DEFAULT_MODEL,
                epochs=2,
                batch_size=2,
                threads=1,
                learning_rate=0.0001,
                replay=None,
                replay_count=10,
                primary_repeat=1,
                checkpoint_format=None,
                resume=False,
            )
            batches = training._batches

            def interrupt(*positional, epoch=None):
                if epoch == 2:
                    raise KeyboardInterrupt
                return batches(*positional, epoch=epoch)

            with patch("builtins.print"):
                with patch.object(training, "_batches", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    training.fit(args)
                args.resume = True
                training.fit(args)
                resumed = json.loads((args.run / "fit.json").read_text(encoding="utf-8"))
                checkpoint = args.run / "checkpoint.bin.gz"
                self.assertTrue(checkpoint.is_file())
                self.assertFalse((args.run / "checkpoint.json.gz").exists())
                clean_run = root / "clean"
                args.run, args.seed, args.resume = clean_run, resumed["seed"], False
                args.checkpoint_format = "bin.gz"
                training.fit(args)
            self.assertEqual(checkpoint.read_bytes(), (clean_run / checkpoint.name).read_bytes())
            self.assertEqual(load_model(checkpoint).to_dict()["schema"], ENTITY_SCHEMA)
            clean = json.loads((clean_run / "fit.json").read_text(encoding="utf-8"))
            for report in (resumed, clean):
                for step in report["history"]:
                    del step["seconds"]
            self.assertEqual(resumed["history"], clean["history"])
            saved, resumed_state = read_fit_state(root / "interrupted" / "fit.resume.npz")
            _, clean_state = read_fit_state(clean_run / "fit.resume.npz")
            self.assertEqual(saved["settings"]["seed"], clean["seed"])
            self.assertEqual(resumed_state.keys(), clean_state.keys())
            for key, value in resumed_state.items():
                if key != "metadata":
                    self.assertEqual(value.tobytes(), clean_state[key].tobytes(), key)

    def test_sampled_replay_uses_only_training_positions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for split, estimate in (("train", 0.1), ("validation", 0.2), ("train", 0.3), ("train", 0.4)):
                    stream.write(
                        json.dumps([split, [0.0] * 324, [-1] * 3, [1], [1.0], estimate], separators=(",", ":")) + "\n"
                    )
            self.assertEqual(example_counts(path), {"train": 3, "validation": 1})
            self.assertEqual(
                [(split, data[-1]) for split, _, data in iter_examples(path, {0, 2})], [("train", 0.1), ("train", 0.4)]
            )
            self.assertEqual(
                [(split, data[-1]) for split, _, data in iter_examples(path, range(2, 3), include_validation=True)],
                [("validation", 0.2), ("train", 0.4)],
            )

    def test_actor_view_does_not_depend_on_which_card_the_opponent_blind_reserved(self):
        left, right = new_game(seed=23), new_game(seed=23)
        left["players"][1]["reserved"] = [left["decks"]["1"].pop()]
        right["players"][1]["reserved"] = [right["decks"]["1"].pop(0)]
        self.assertNotEqual(left["players"][1]["reserved"], right["players"][1]["reserved"])
        visible = encode_entity_board(left)
        self.assertEqual(visible, encode_entity_board(right))
        self.assertEqual(position_key(left, 0), position_key(right, 0))
        self.assertNotEqual(position_key(left, 1), position_key(right, 1))
        self.assertEqual(len(visible), 324)
        self.assertEqual(visible[54:62], (0.0,) * 7 + (1 / 3,))
        self.assertEqual(visible[195], 1 / 3)
        left["current_player"] = right["current_player"] = 1
        self.assertNotEqual(encode_entity_board(left), encode_entity_board(right))

    def test_search_key_preserves_visibility_and_ignores_unused_deck_order(self):
        game = new_game(seed=24)
        game["players"][1]["reserved"] = [game["decks"]["1"].pop()]
        key = position_key(game, 0)
        game["decks"]["1"].reverse()
        self.assertEqual(position_key(game, 0), key)
        game["players"][1]["public_reserved"] = list(game["players"][1]["reserved"])
        self.assertNotEqual(position_key(game, 0), key)

    def test_deficits_and_entity_routes(self):
        board = new_game(seed=15)
        board["decks"]["1"] = ["c00"]  # Three black printed gems, zero prestige.
        give_tokens(board, 0, {"black": 1, "gold": 1})
        state = encode_entity_board(board)
        self.assertEqual(state[195 + 12 : 195 + 20], (0.0, 1.0, 1.0, 1.0) * 2)
        self.assertEqual(state[195 + 20 : 195 + 25], tuple(2 / 15 if c == "black" else 0.0 for c in COLORS))
        self.assertEqual(state[195 + 25], 1 / 15)
        self.assertEqual(state[195 + 40], 3 / 15)
        self.assertEqual(state[321:324], (0.0, 0.0, 0.0))
        board["current_player"] = 1
        board["phase"] = "return_tokens"
        self.assertEqual(encode_entity_board(board)[321:], (1.0, 1.0, 0.0))
        self.assertEqual(
            [(len(x), len(x[0])) for x in entity_inputs(state)],
            [(5, 50), (18, 8), (18, 5), (18, 5), (3, 6), (3, 5), (3, 29), (1, 11)],
        )

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_numpy_full_network_gradients_match_finite_differences(self):
        import numpy as np

        from gemulator.ai.backend.numpy.training import Dataset, _batch, initialize

        data = Dataset(1)
        board = new_game(seed=21)
        moves = legal_moves(board)
        slots = noble_slots(board)
        actions = action_indices(board, moves, slots)
        labels = tuple(float(index == 0) for index in range(len(actions)))
        data.append(encode_entity_board(board), (noble_entities(board, slots), actions, labels, 0.35))
        inputs, examples = data.batch([0])
        weights, heads = initialize(174)
        _, gradients = _batch(inputs, examples, weights, heads, 1)

        def loss():
            result, _ = _batch(inputs, examples, weights, heads, 0)
            return result["policy_cross_entropy"] + result["value_mse"]

        for key in ("attention.0.qkv.weight", "color.in.weight", "output_layers_PI.4.weight", "value_out.weight"):
            with self.subTest(tensor=key):
                values = (weights | heads)[key]
                gradient = gradients[key]
                index = np.unravel_index(np.argmax(np.abs(gradient)), gradient.shape)
                before = values[index]
                step = 0.001
                values[index] = before + step
                upper = loss()
                values[index] = before - step
                lower = loss()
                values[index] = before
                self.assertGreater(abs(gradient[index]), 0.001)
                self.assertAlmostEqual(gradient[index], (upper - lower) / (2 * step), delta=0.0008)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_default_model_runs_search_with_numpy(self):
        from gemulator.ai.runtime import load_model

        model = load_model(backend="numpy")
        self.assertEqual(
            (len(model.state["output_layers_PI.4.weight"]), len(model.state["output_layers_PI.4.weight"][0])), (3, 96)
        )
        self.assertEqual(
            [len(model.entity[name + ".bias"]) for name in ("value_in", "value_hidden", "value_out")], [96, 48, 2]
        )
        tree = MCTSSearch(model, settings=SearchSettings(simulations=3), zero_sum_values=True)
        result = tree.search(snapshot(new_game(seed=21)))
        self.assertIn(result.decision.action["action"], ("take", "reserve"))
        self.assertEqual(result.decision.stats["backend"], "numpy")
        self.assertAlmostEqual(sum([prior for _, prior in tree.root.choices]), 1.0, delta=1e-6)
        self.assertEqual(len(result.q), 2)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_batched_numpy_inference_matches_individual_positions(self):
        from gemulator.ai.backend.numpy.inference import NumPyModel, _batch_inputs, forward_entities, load_numpy

        model = load_model(DEFAULT_MODEL)
        if not isinstance(model, NumPyModel):
            self.fail("This test compares NumPy inference paths.")
        first = new_game(seed=53)
        second = advance(first, legal_moves(first)[0])
        third = advance(second, legal_moves(second)[0])
        positions = []
        for board, limit in ((first, None), (second, None), (third, 1)):
            slots = noble_slots(board)
            positions.append((board, action_indices(board, legal_moves(board)[:limit], slots), slots))
        predictions = model.predict_batch(positions)
        if not predictions:
            self.fail("Expected a prediction for every board in the batch.")
        np = load_numpy()
        matrices = zip(*(entity_inputs(encode_entity_board(board)) for board, _, _ in positions), strict=True)
        inputs = tuple(np.asarray(matrix, dtype=np.float32) for matrix in matrices)
        encoded = tuple(
            (encode_entity_board(board), noble_entities(board, slots), actions) for board, actions, slots in positions
        )
        for actual, expected in zip(_batch_inputs(encoded, np), inputs, strict=True):
            np.testing.assert_array_equal(actual, expected)
        context, dense_values, dense_vectors = forward_entities(inputs, model._entity_arrays, np)
        for index, ((priors, values), position) in enumerate(zip(predictions, positions, strict=True)):
            expected_priors, expected_values = model.predict_position(*position)
            self.assertAlmostEqual(sum(priors), 1, delta=1e-6)
            for actual, expected in zip(priors + values, expected_priors + expected_values, strict=True):
                self.assertAlmostEqual(actual, expected, delta=1e-6)
            board, actions, slots = position
            row = slice(index, index + 1)
            dense_priors = (
                (1.0,)
                if len(actions) == 1
                else model._entity_priors(
                    context[row],
                    dense_vectors[row],
                    noble_entities(board, slots),
                    actions,
                    np,
                )
            )
            for actual, expected in zip(priors + values, dense_priors + tuple(dense_values[index]), strict=True):
                self.assertAlmostEqual(actual, expected, delta=1e-6)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_full_batch_card_projections_are_exact_and_reusable(self):
        from gemulator.ai.backend.numpy import inference

        model = load_model(DEFAULT_MODEL)
        games = [new_game(seed=seed) for seed in range(6)] + [mixed_reservation_position(i) for i in range(2)]
        give_tokens(games[0], 0, dict.fromkeys(COLORS, 2))
        batch = []
        for board in games:
            slots = noble_slots(board)
            batch.append((board, action_indices(board, legal_moves(board), slots), slots))
        # Evaluate the same shapes and weights through the regular card encoder.
        with patch.object(inference, "_CARD_BATCH", 0):
            expected = model.predict_batch(batch)
            reversed_expected = model.predict_batch(batch[::-1])
        self.assertEqual(model.predict_batch(batch), expected)
        self.assertEqual(model.predict_batch(batch[::-1]), reversed_expected)
        self.assertEqual(model.predict_batch(batch), expected)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_cached_inference_reuses_equivalent_action_orders_only(self):
        from gemulator.ai.backend.numpy.inference import NumPyModel

        model = load_model(DEFAULT_MODEL)
        if not isinstance(model, NumPyModel):
            self.fail("This test compares NumPy inference paths.")
        board = new_game(seed=17)
        slots = noble_slots(board)
        ids = action_indices(board, legal_moves(board), slots)
        first, second = (board, ids, slots), (board, ids[::-1], slots)
        different = (board, ids[:-1], slots)
        batches = ((first, second), (second, first), (first,), (different,))
        expected = [model.predict_batch(batch) for batch in batches]
        with patch.object(model, "_predict_encoded_batch", wraps=model._predict_encoded_batch) as predict:
            model.enable_batch_cache()
            for batch, result in zip(batches, expected, strict=True):
                self.assertEqual(model.predict_batch(batch), result)
                self.assertEqual(model.predict_batch(batch), result)
            self.assertEqual(predict.call_count, len(batches) - 1)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy backend is not installed.")
    def test_attended_entities_change_target_and_noble_probabilities(self):
        import numpy as np

        from gemulator.ai.backend.numpy.inference import NumPyModel
        from gemulator.ai.mcts.features import _HIDDEN, ACTION_WIDTH, ENTITY_TARGET_FEATURES
        from gemulator.ai.mcts.model import POLICY_AFFINES, POLICY_WIDTH

        game = canonical_board(new_game(seed=10))
        moves = tuple({"action": "reserve", "player_id": 0, "card_id": cid} for cid in game["market"]["1"][:2])
        slots = noble_slots(game)
        actions = action_indices(game, moves, slots)
        model = NumPyModel({}, {})
        model._policy_arrays = {
            key: np.zeros(shape)
            for name, (inputs, outputs) in POLICY_AFFINES.items()
            for key, shape in ((name + ".weight", (outputs, inputs)), (name + ".bias", (outputs,)))
        }
        target = np.zeros((3, ENTITY_TARGET_FEATURES))
        target[1, 0] = 1
        model._entity_arrays = {"policy_entity_targets.weight": target, "policy_entity_targets.bias": np.zeros(3)}
        context = np.zeros((1, POLICY_WIDTH))
        attended = np.zeros((1, 30, ACTION_WIDTH))
        self.assertEqual(model._entity_priors(context, attended, noble_entities(game, slots), actions, np), (0.5, 0.5))
        attended[0, MARKET_ENTITY + 1, 0] = 2
        priors = model._entity_priors(context, attended, noble_entities(game, slots), actions, np)
        self.assertGreater(priors[1], 0.8)

        moves = tuple({"action": "choose_noble", "player_id": 0, "noble_id": nid} for nid in game["nobles"][:2])
        actions = action_indices(game, moves, slots)
        model._policy_arrays["policy_variants.take.hidden.weight"][0, _HIDDEN] = 1
        model._policy_arrays["policy_variants.take.output.weight"][0, 0] = 1
        noble_rows = noble_entities(game, slots)
        attended[0, noble_rows[slots[moves[1]["noble_id"]]], 0] = 2
        priors = model._entity_priors(context, attended, noble_rows, actions, np)
        self.assertGreater(priors[1], 0.8)
