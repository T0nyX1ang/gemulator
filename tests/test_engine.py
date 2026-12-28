"""Engine rules and project entry points."""

import random
import subprocess
import sys
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gemulator.catalog import CARDS, COLORS, NOBLES, TOKEN_COLORS, empty_tokens
from gemulator.engine import RuleError, apply_action, bonuses, legal_actions, new_game, score, snapshot
from tests.scenarios import act, assert_components, give_tokens, grant_card, put_on_market

ROOT = Path(__file__).resolve().parents[1]


class EngineTests(unittest.TestCase):
    def test_payments_and_token_exchanges_do_not_share_mutable_cache_entries(self):
        from gemulator.engine import default_payment
        from gemulator.rules import legal_moves
        from tests.scenarios import crowded_game

        game = crowded_game(0, nobles=False)
        original = deepcopy(legal_moves(game))
        moves = legal_moves(game)
        take = next(move for move in moves if move["action"] == "take")
        take["tokens"].clear()
        take["return_tokens"].clear()
        self.assertEqual(legal_moves(game), original)
        player = game["players"][0]
        cid = game["market"]["1"][0]
        payment = default_payment(player, cid).copy()
        default_payment(player, cid).clear()
        self.assertEqual(default_payment(player, cid), payment)

    def test_quiet_simulations_isolate_parents_through_later_purchases_and_noble_visits(self):
        from tests.scenarios import crowded_game, scarce_position

        def compare(original, command):
            saved = deepcopy(original)
            simulated = apply_action(original, command, simulate=True, record_log=False)
            expected = apply_action(original, command, record_log=False)
            expected["log"] = []
            self.assertEqual(simulated, expected)
            self.assertEqual(original, saved)
            return simulated

        for nobles in (False, True):
            original = crowded_game(0, nobles=nobles)
            for color in COLORS:
                available = [
                    card
                    for card in CARDS
                    if CARDS[card]["bonus"] == color and all(card not in player["cards"] for player in original["players"])
                ][:4]
                for card in available:
                    grant_card(original, 1, card)
            if not original["market"]["1"]:
                put_on_market(original, original["decks"]["1"][0])
            saved = deepcopy(original)
            provisional = compare(original, {"player_id": 0, "action": "take", "tokens": {"white": 1, "blue": 1, "green": 1}})
            compare(provisional, {"player_id": 0, "action": "return_tokens", "tokens": {"red": 2, "black": 1}})
            child = compare(
                original,
                {
                    "player_id": 0,
                    "action": "take",
                    "tokens": {"white": 1, "blue": 1, "green": 1},
                    "return_tokens": {"red": 2, "black": 1},
                },
            )
            while child["phase"] == "choose_noble":
                child = compare(
                    child,
                    {
                        "player_id": child["current_player"],
                        "action": "choose_noble",
                        "noble_id": snapshot(child)["eligible_nobles"][0],
                    },
                )
            options = legal_actions(child)
            self.assertTrue(options["buy"])
            actor = child["current_player"]
            for card in options["buy"][:2]:
                compare(child, {"player_id": actor, "action": "buy", "card_id": card})
            if options["reserve_deck"]:
                compare(child, {"player_id": actor, "action": "reserve", "level": options["reserve_deck"][0]})
            if options["take"]:
                compare(child, {"player_id": actor, "action": "take", "tokens": options["take"][0]})
            self.assertEqual(original, saved)
        blocked = scarce_position({}, 0)
        self.assertTrue(legal_actions(blocked)["pass"])
        compare(blocked, {"player_id": 0, "action": "pass"})

    def test_default_shuffle_and_nobles_use_system_random_without_a_prng(self):
        system_rng = random.SystemRandom()
        with (
            patch("gemulator.compat.random.SystemRandom", return_value=system_rng) as source,
            patch("gemulator.compat.random.Random", side_effect=AssertionError("Default games must use OS entropy")),
            patch.object(system_rng, "shuffle", wraps=system_rng.shuffle) as shuffle,
            patch.object(system_rng, "sample", wraps=system_rng.sample) as sample,
        ):
            game = new_game()
        source.assert_called_once_with()
        self.assertEqual(shuffle.call_count, 3)
        sample.assert_called_once_with(list(NOBLES), 3)
        self.assertEqual(len(set(game["nobles"])), 3)
        assert_components(game)

    def test_complete_base_catalog_and_setup(self):
        assert Counter(c["level"] for c in CARDS.values()) == {1: 40, 2: 30, 3: 20}
        assert list(CARDS) == [f"c{i:02d}" for i in range(90)]
        assert list(NOBLES) == [f"n{i:02d}" for i in range(12) if i not in (5, 11)]
        assert Counter(c["bonus"] for c in CARDS.values()) == dict.fromkeys(COLORS, 18)
        assert CARDS["c21"]["cost"] == {"white": 1, "blue": 1, "green": 1, "red": 1, "black": 0}
        assert CARDS["c77"]["cost"] == {"white": 0, "blue": 0, "green": 7, "red": 3, "black": 0}
        game = new_game(seed=42)
        assert len(game["nobles"]) == 3
        assert [len(game["decks"][str(level)]) for level in (1, 2, 3)] == [36, 26, 16]
        assert_components(game)

    def test_double_tokens_require_four_in_supply(self):
        for color in COLORS:
            for supply in range(5):
                with self.subTest(color=color, supply=supply):
                    game = new_game()
                    give_tokens(game, 1, {color: 4 - supply})
                    original = deepcopy(game)
                    assert ({color: 2} in legal_actions(game)["take"]) == (supply >= 4)
                    if supply >= 4:
                        updated = act(game, "take", tokens={color: 2})
                        assert updated["bank"][color] == supply - 2
                        assert updated["players"][0]["tokens"][color] == 2
                        assert updated["current_player"] == 1
                        assert updated["revision"] == 2
                        assert_components(updated)
                    else:
                        with self.assertRaises(RuleError):
                            act(game, "take", tokens={color: 2})
                    assert game == original

    def test_fewer_colors_only_when_supply_depleted(self):
        for seat in (0, 1):
            for bank in ({"green": 3, "black": 1}, {"blue": 1}, {"blue": 4}, {"white": 4, "black": 1}):
                with self.subTest(seat=seat, bank=bank):
                    game = new_game(seed=42)
                    game["current_player"] = seat
                    for color in COLORS:
                        missing = 4 - bank.get(color, 0)
                        give_tokens(game, 0, {color: missing // 2})
                        give_tokens(game, 1, {color: missing - missing // 2})
                    expected = [dict.fromkeys(bank, 1)] + [{c: 2} for c in bank if bank[c] >= 4]
                    assert legal_actions(game)["take"] == expected
                    assert not legal_actions(game)["pass"]
                    for taken in expected:
                        before = deepcopy(game)
                        result = act(game, "take", tokens=taken)
                        assert game == before
                        for color, count in taken.items():
                            assert result["bank"][color] == bank[color] - count
                            assert result["players"][seat]["tokens"][color] == game["players"][seat]["tokens"][color] + count
                        if result["phase"] == "return_tokens":
                            excess = sum(result["players"][seat]["tokens"].values()) - 10
                            returned = {}
                            for color, count in taken.items():
                                returned[color] = min(count, excess)
                                excess -= returned[color]
                            result = act(result, "return_tokens", tokens=returned)
                        assert result["current_player"] == 1 - seat
                        assert_components(result)

    def test_take_and_return_can_be_applied_atomically_as_one_operation(self):
        game = new_game(seed=42)
        give_tokens(game, 0, {"white": 4, "green": 4, "red": 2})
        before = deepcopy(game)
        command = {"action": "take", "tokens": {"blue": 2}, "return_tokens": {"white": 2}, "player_id": 0}
        after = apply_action(game, command)
        sequential = act(act(game, "take", tokens={"blue": 2}), "return_tokens", tokens={"white": 2})
        for key in ("players", "bank", "phase", "current_player", "turn", "nobles", "take_history"):
            self.assertEqual(after[key], sequential[key])
        self.assertEqual(after["revision"], game["revision"] + 1)
        self.assertEqual(len(after["log"]), len(game["log"]) + 1)
        self.assertIn("拿取", after["log"][-1]["message"])
        self.assertIn("归还", after["log"][-1]["message"])
        self.assertEqual(after["phase"], "action")
        self.assertEqual(sum(after["players"][0]["tokens"].values()), 10)
        self.assertEqual(game, before)
        assert_components(after)

    def test_idle_takes_count_completed_turns_without_resource_or_noble_gains(self):
        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        give_tokens(game, 1, dict(dict.fromkeys(COLORS, 2), red=1, gold=1))
        red = {"red": 1}
        first = act(game, "take", tokens=red, return_tokens=dict(red, gold=0))
        pending = act(first, "take", tokens=red)
        second = act(pending, "return_tokens", tokens=red)
        self.assertEqual([snapshot(g)["idle_takes"] for g in (game, first, pending, second)], [0, 1, 1, 2])
        self.assertEqual([len(g["take_history"]) for g in (game, first, second)], [0, 1, 2])
        exchange = act(second, "take", tokens=red, return_tokens={"white": 1})
        self.assertEqual(snapshot(exchange)["idle_takes"], 0)
        self.assertEqual(len(exchange["take_history"]), 3)
        self.assertEqual(snapshot(act(first, "reserve", level=1, return_tokens={"gold": 1}))["idle_takes"], 0)
        reservation = act(first, "reserve", level=1)
        self.assertFalse(reservation["take_history"])
        self.assertEqual(snapshot(act(reservation, "return_tokens", tokens={"gold": 1}))["idle_takes"], 0)

        first["nobles"] = ["n04"]
        for color, count in NOBLES["n04"]["requirements"].items():
            for cid in [c for c in CARDS if CARDS[c]["bonus"] == color][:count]:
                grant_card(first, 1, cid)
        visit = act(first, "take", tokens=red, return_tokens=red)
        self.assertEqual(visit["players"][1]["nobles"], ["n04"])
        self.assertEqual(snapshot(visit)["idle_takes"], 0)
        self.assertFalse(visit["take_history"])

    def test_empty_card_id_cannot_select_a_blind_reservation(self):
        game = new_game(seed=42)
        before = deepcopy(game)
        move = {"action": "reserve", "player_id": 0, "level": 1, "card_id": ""}
        for simulate in (False, True):
            with self.subTest(simulate=simulate), self.assertRaises(RuleError):
                apply_action(game, move, simulate=simulate, record_log=not simulate)
            self.assertEqual(game, before)

    def test_combined_reservations_match_separate_steps_with_public_and_blind_cards(self):
        for blind in (False, True):
            for color in ("white", "gold"):
                for simulate in (False, True):
                    with self.subTest(blind=blind, color=color, simulate=simulate):
                        game = new_game(seed=42)
                        give_tokens(game, 0, {"white": 4, "green": 4, "red": 2})
                        before = deepcopy(game)
                        target = {"level": 2} if blind else {"card_id": game["market"]["1"][0]}
                        command = {"action": "reserve", "player_id": 0, **target, "return_tokens": {color: 1}}
                        after = apply_action(game, command, simulate=simulate)
                        sequential = act(act(game, "reserve", **target), "return_tokens", tokens={color: 1})
                        for key in (
                            "players",
                            "bank",
                            "market",
                            "decks",
                            "nobles",
                            "phase",
                            "current_player",
                            "turn",
                            "winners",
                        ):
                            self.assertEqual(after[key], sequential[key])
                        self.assertEqual(after["revision"], game["revision"] + 1)
                        self.assertEqual(len(after["log"]), 1 if simulate else len(game["log"]) + 1)
                        self.assertIn("归还", after["log"][-1]["message"])
                        self.assertEqual(game, before)
                        self.assertEqual(sum(after["players"][0]["tokens"].values()), 10)
                        self.assertEqual(after["phase"], "action")
                        if blind:
                            card_id = after["players"][0]["reserved"][0]
                            self.assertNotIn(card_id, str(after["log"]))
                            self.assertEqual(snapshot(after, 1)["players"][0]["reserved"], [{"hidden": True, "level": 2}])
                        assert_components(after)

    def test_invalid_combined_reservation_returns_leave_cards_decks_and_coins_unchanged(self):
        game = new_game(seed=42)
        give_tokens(game, 0, {"white": 4, "green": 4, "red": 2})
        before = deepcopy(game)
        for target in ({"level": 1}, {"card_id": game["market"]["2"][0]}):
            for returned in (
                {},
                {"white": 0},
                {"white": 2},
                {"blue": 1},
                {"gold": 2},
                {"pink": 1},
                {"gold": -1},
                {"white": True},
                [],
            ):
                for simulate in (False, True):
                    with self.subTest(target=target, returned=returned, simulate=simulate), self.assertRaises(RuleError):
                        apply_action(
                            game, {"action": "reserve", "player_id": 0, **target, "return_tokens": returned}, simulate=simulate
                        )
                    self.assertEqual(game, before)

    def test_buy_spends_gold_and_returns_tokens_to_bank(self):
        game = new_game()
        put_on_market(game, "c21")
        give_tokens(game, 0, {"white": 1, "blue": 1, "green": 1, "gold": 1})
        game = act(game, "buy", card_id="c21")
        assert game["players"][0]["cards"] == ["c21"]
        assert sum(game["players"][0]["tokens"].values()) == 0
        assert bonuses(game["players"][0])["black"] == 1
        assert game["bank"]["gold"] == 5
        assert_components(game)
        self.assertEqual(
            game["log"][-1]["message"],
            "购买 c21（1 级缟玛瑙卡牌，0 点声望，支付：钻石 x1、蓝宝石 x1、祖母绿 x1、黄金 x1）；获得 1 张缟玛瑙卡牌和 0 点声望",
        )

    def test_noble_selection_is_mandatory_and_only_one_can_visit(self):
        game = new_game()
        game["nobles"] = ["n04", "n02"]
        for color in ("white", "blue", "green"):
            for card_id in [c for c, data in CARDS.items() if data["bonus"] == color][:4]:
                grant_card(game, 0, card_id)
        game = act(game, "take", tokens={"red": 2})
        assert game["phase"] == "choose_noble"
        assert game["current_player"] == 0
        with self.assertRaises(RuleError):
            act(game, "choose_noble", noble_id="n00")
        game = act(game, "choose_noble", noble_id="n02")
        assert game["players"][0]["nobles"] == ["n02"]
        assert game["nobles"] == ["n04"]
        assert game["current_player"] == 1

    def test_reaching_fifteen_finishes_round_and_tiebreak_uses_fewer_cards(self):
        game = new_game()
        game["nobles"] = []
        scoring = [c for c, data in CARDS.items() if data["points"] == 5]
        for card_id in scoring[:3]:
            grant_card(game, 0, card_id)
        for card_id in scoring[3:]:
            grant_card(game, 1, card_id)
        more = [c for c, data in CARDS.items() if data["points"] in (1, 4)]
        grant_card(game, 1, next(c for c in more if CARDS[c]["points"] == 4))
        grant_card(game, 1, next(c for c in more if CARDS[c]["points"] == 1))
        assert score(game["players"][0]) == score(game["players"][1]) == 15
        game = act(game, "take", tokens={"white": 2})
        assert game["phase"] == "action"
        assert game["final_round"]
        game = act(game, "take", tokens={"red": 2})
        assert game["phase"] == "finished"
        assert game["winners"] == [0]
        assert game["players"][0]["turns"] == game["players"][1]["turns"]
        with self.assertRaises(RuleError):
            act(game, "take", tokens={"green": 2})

    def test_complete_games_preserve_components_and_reach_valid_result(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                game = new_game(seed=seed)
                for _ in range(600):
                    assert_components(game)
                    if game["phase"] == "finished":
                        assert max(score(p) for p in game["players"]) >= 15
                        assert game["players"][0]["turns"] == game["players"][1]["turns"]
                        break
                    if game["phase"] == "return_tokens":
                        tokens = game["players"][game["current_player"]]["tokens"].copy()
                        returned = empty_tokens()
                        for _ in range(sum(tokens.values()) - 10):
                            available = [i for i, color in enumerate(COLORS) if tokens[color]]
                            color = TOKEN_COLORS[rng.choice(available or [len(COLORS)])]
                            tokens[color] -= 1
                            returned[color] += 1
                        game = act(game, "return_tokens", tokens=returned)
                    elif game["phase"] == "choose_noble":
                        game = act(game, "choose_noble", noble_id=rng.choice(snapshot(game)["eligible_nobles"]))
                    else:
                        actions = legal_actions(game)
                        if actions["buy"]:
                            target = max(actions["buy"], key=lambda c: (CARDS[c]["points"], rng.random()))
                            game = act(game, "buy", card_id=target)
                        elif actions["take"]:
                            game = act(game, "take", tokens=rng.choice(actions["take"]))
                        elif actions["reserve"]:
                            game = act(game, "reserve", card_id=rng.choice(actions["reserve"]))
                        else:
                            game = act(game, "pass")
                else:
                    self.fail("A purchase-prioritizing playout should finish within 600 steps")


class RootLayoutTests(unittest.TestCase):
    def test_micropython_integer_seeds_match_cpython(self):
        from gemulator.ai.mcts.board import position_key
        from gemulator.compat import make_rng
        from gemulator.compat.micro_stdlib import Random as MicroRandom

        opening = int.from_bytes(position_key(new_game(seed=42), 0), "big")
        browser = MicroRandom()
        for seed in (0, -1, 42, 2**64 - 1, opening):
            with self.subTest(seed=seed):
                native = make_rng(seed)
                browser.seed(seed)
                for n in range(36, 0, -1):
                    self.assertEqual(browser.randrange(n), native.randrange(n))
        for invalid in ("42", b"42", 4.2, True):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                make_rng(invalid)

    def test_micropython_gammavariate_matches_cpython(self):
        from gemulator.compat import make_rng
        from gemulator.compat.micro_stdlib import Random as MicroRandom
        from gemulator.compat.micro_stdlib import SystemRandom as MicroSystemRandom

        for alpha in (0.1, 0.3, 1.0, 2.0, 5.0):
            for beta in (0.5, 1.0, 3.0):
                with self.subTest(alpha=alpha, beta=beta):
                    native, browser = make_rng(42), MicroRandom(42)
                    for _ in range(25):
                        self.assertAlmostEqual(browser.gammavariate(alpha, beta), native.gammavariate(alpha, beta))
                    self.assertEqual(browser.getrandbits(128), native.getrandbits(128))

        with patch.object(MicroSystemRandom, "getrandbits", return_value=1 << 52) as bits:
            self.assertAlmostEqual(MicroSystemRandom().gammavariate(1, 2), 1.3862943611198906)
            bits.assert_called_once_with(53)
        for rng in (make_rng(), make_rng(42), MicroSystemRandom(), MicroRandom(42)):
            for alpha, beta in ((0, 1), (-1, 1), (1, 0), (1, -1)):
                with self.assertRaises(ValueError):
                    rng.gammavariate(alpha, beta)

    def test_micropython_zip_detects_unequal_lengths_lazily(self):
        from gemulator.compat.micro_stdlib import zip as micro_zip

        self.assertEqual(list(micro_zip((1, 2), (3, 4), strict=True)), [(1, 3), (2, 4)])
        self.assertEqual(list(micro_zip((1, 2), (3,), strict=False)), [(1, 3)])
        for a, b in (((1, 2), (3,)), ((1,), (3, 4))):
            with self.subTest(a=a, b=b):
                pairs = micro_zip(iter(a), iter(b), strict=True)
                self.assertEqual(next(pairs), (1, 3))
                with self.assertRaises(ValueError):
                    next(pairs)

    def test_entrypoints_are_relative_to_their_source(self):
        with TemporaryDirectory() as directory:
            for path in ("main.py", "build_static.py", "scripts/train_network.py"):
                with self.subTest(path=path):
                    process = subprocess.run(
                        [sys.executable, "-S", str(ROOT / path), "--help"],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(process.returncode, 0, process.stderr)
                    self.assertIn("usage:", process.stdout)


if __name__ == "__main__":
    unittest.main()
