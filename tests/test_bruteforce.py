import unittest
from copy import deepcopy
from unittest.mock import patch

from gemulator import engine
from gemulator.ai import analyze_position, choose_action
from gemulator.ai.bruteforce import FORCED_LOSS, POSSIBLE_LOSS, SAFE, purchase_loss_statuses, winning_moves
from gemulator.ai.bruteforce.analysis import LIMITS as MATE_LIMITS
from gemulator.ai.bruteforce.analysis import analyze_tactics
from gemulator.ai.bruteforce.solver import MATE, NO_MATE, UNKNOWN, _position, _Search, move_key, solve_mate
from gemulator.ai.mcts.board import COLUMNS
from gemulator.ai.runtime import LEVELS
from gemulator.catalog import CARDS, COLORS
from gemulator.rules import advance, legal_moves
from tests.scenarios import crowded_game, give_tokens, grant


class _TakeFirstModel:
    def predict_actions(self, board, actions):
        return (1.0,) + (0.0,) * (len(actions) - 1), (0.1, -0.1)

    def predict_values(self, boards):
        return [(0.1, -0.1)] * len(boards)


def _avoid_scoring_market(game, player):
    for tier in game["market"]:
        available = game["market"][tier] + game["decks"][tier]
        row = [cid for cid in available if not (CARDS[cid]["points"] and engine.affordable(player, cid))][:4]
        game["market"][tier] = row
        game["decks"][tier] = [cid for cid in available if cid not in row]


def _late_game():
    game = engine.new_game(seed=42)
    for cid in ("c79", "c81", "c73"):
        grant(game, 1, cid)
    second = game["players"][1]
    give_tokens(game, 1, {"blue": engine.price(second, "c23")["blue"]})
    _avoid_scoring_market(game, second)
    return game


def _show(game, cid, slot=0):
    tier = str(CARDS[cid]["level"])
    row, deck = game["market"][tier], game["decks"][tier]
    source = row if cid in row else deck
    source[source.index(cid)], row[slot] = row[slot], cid


def _two_turn_game():
    game = _late_game()
    game["current_player"] = 1
    give_tokens(game, 1, {"blue": -1})
    grant(game, 1, "c23")
    second = game["players"][1]
    second["reserved"].append(second["cards"].pop())
    _avoid_scoring_market(game, second)
    return game


class MateSolverTests(unittest.TestCase):
    def test_automatic_search_starts_at_seven_prestige(self):
        game = engine.new_game(seed=42)
        for cid in ("c70", "c82"):
            grant(game, 0, cid)
        skipped = analyze_tactics(engine.snapshot(game), "standard")[-1]["attack"]
        self.assertEqual((skipped["status"], skipped["reason"]), ("skipped", "score_threshold"))

        grant(game, 0, "c23")
        searched = analyze_tactics(engine.snapshot(game), "standard")[-1]["attack"]
        self.assertNotEqual(searched["status"], "skipped")
        self.assertEqual(searched["max_depth"], 2)

    def test_proves_and_recommends_the_shortest_win_across_both_turns(self):
        view = engine.snapshot(_two_turn_game())
        self.assertEqual(solve_mate(view, max_depth=1)["status"], NO_MATE)
        result = solve_mate(view, max_depth=2, time_limit=0)
        self.assertEqual((result["status"], result["depth"], result["checked_depth"]), (MATE, 2, 1))
        self.assertEqual([entry["action"]["player_id"] for entry in result["line"]], [1, 0, 1])
        self.assertEqual(result["line"][-1]["action"]["card_id"], "c23")

        model = _TakeFirstModel()
        with patch.dict(LEVELS, standard=12), patch.dict(MATE_LIMITS, standard=(2, 6000, 0)):
            decision = choose_action(view, "standard", model=model)
            actual = {"step": 1, "through_step": 1, "action": decision.action, "followups": [], "complete": True}
            report = analyze_position(view, "standard", model=model, actual_operation=actual)
        self.assertEqual(decision.stats["mate_depth"], 2)
        self.assertEqual(report["recommendation"]["action"], decision.action)
        self.assertEqual(report["recommendation"]["score"], 100.0)
        self.assertEqual(report["mate"]["attack"]["depth"], 2)
        self.assertTrue(report["recommendation"]["forced_win"])
        self.assertEqual(report["actual_operation"]["mate_depth"], 2)
        self.assertEqual(report["actual_operation"]["score"], 100.0)

    def test_reports_a_defense_and_distinguishes_it_from_proven_losses(self):
        game = _late_game()
        _show(game, "c23")
        result = solve_mate(engine.snapshot(game), attacker=1, max_depth=1, time_limit=0, classify=True)
        self.assertEqual(result["status"], NO_MATE)
        self.assertEqual((result["refutation"]["action"]["action"], result["refutation"]["action"]["card_id"]),
                         ("reserve", "c23"))
        self.assertTrue(any(item["action"]["action"] == "take" for item in result["proven_actions"]))
        self.assertNotIn(move_key(result["refutation"]["action"]),
                         {move_key(item["action"]) for item in result["proven_actions"]})

    def test_blind_replies_do_not_split_the_attackers_information(self):
        game = _two_turn_game()
        game["current_player"] = 0
        view = engine.snapshot(game, 1)
        position, _ = _position(view, 1)
        search = _Search(1, 0, 0, None)
        draw = {"action": "reserve", "player_id": 0, "level": 1}
        ((child, reveal),) = search.outcomes(position, draw)
        self.assertIsNone(reveal)
        self.assertEqual(child.pools, position.pools)
        self.assertEqual(len(child.hidden), 1)

        refill = {"action": "reserve", "player_id": 1, "card_id": child.board["market"]["1"][0]}
        branches = list(search.outcomes(child, refill))
        self.assertEqual({cid for _, cid in branches}, set(child.pools["1"]))
        for visible, cid in branches:
            self.assertNotIn(cid, visible.hidden)
            self.assertNotIn(cid, visible.pools["1"])
            self.assertIn(cid, visible.board["market"]["1"])

    def test_existing_blind_reservation_and_deck_order_leave_proof_unchanged(self):
        game = _two_turn_game()
        results = []
        for offset in (0, -1):
            variant = deepcopy(game)
            variant["players"][0]["reserved"] = [variant["decks"]["1"].pop(offset)]
            variant["decks"]["1"].reverse()
            view = engine.snapshot(variant)
            result = solve_mate(view, max_depth=2, max_nodes=8000, time_limit=0)
            self.assertEqual(result["status"], MATE)
            results.append({key: value for key, value in result.items() if key != "elapsed_ms"})
        self.assertEqual(*results)

    def test_budget_and_unavailable_attacker_information_are_unknown(self):
        game = _two_turn_game()
        limited = solve_mate(engine.snapshot(game), max_depth=2, max_nodes=1, time_limit=0)
        self.assertEqual((limited["status"], limited["checked_depth"], limited["reason"]), (UNKNOWN, 1, "nodes"))
        hidden = solve_mate(engine.snapshot(game, 0), attacker=1)
        self.assertEqual((hidden["status"], hidden["reason"]), (UNKNOWN, "attacker_private_cards"))
        with patch("gemulator.ai.bruteforce.solver.perf_counter", side_effect=(0, 1, 1)):
            timed = solve_mate(engine.snapshot(game), max_depth=2, time_limit=0.1)
        self.assertEqual((timed["status"], timed["reason"]), (UNKNOWN, "time"))

    def test_pending_noble_choice_completes_only_one_turn(self):
        game = crowded_game(1)
        for cid in ("c81", "c85", "c89"):
            grant(game, 1, cid)
        game["phase"] = "choose_noble"
        result = solve_mate(engine.snapshot(game), max_depth=1)
        self.assertEqual((result["status"], result["depth"]), (MATE, 1))
        action = result["line"][0]["action"]
        self.assertEqual(action["action"], "choose_noble")
        self.assertEqual(advance(game, action)["winners"], [1])


class PurchaseDefenseTests(unittest.TestCase):
    def test_requires_a_block_in_live_play_and_replay_even_with_a_full_hand(self):
        game = _late_game()
        _show(game, "c23")
        give_tokens(game, 0, {"white": 2, "blue": 1, "green": 2, "red": 2, "black": 2, "gold": 1})
        view = engine.snapshot(game)
        take = next(move for move in legal_moves(game) if move["action"] == "take")
        actual = {"step": 1, "through_step": 1, "action": take, "followups": [], "complete": True}
        model = _TakeFirstModel()
        decision = choose_action(view, "standard", model=model)
        replay = analyze_position(view, "standard", model=model, actual_operation=actual)
        self.assertEqual(decision.stats["defense"], "blocked")
        self.assertEqual(decision.action["card_id"], "c23")
        self.assertEqual(decision.action["action"], "reserve")
        self.assertEqual(sum(decision.action["return_tokens"].values()), 1)
        self.assertEqual(replay["recommendation"]["action"], decision.action)
        self.assertEqual(replay["actual_operation"]["score"], -100.0)
        self.assertEqual(replay["actual_operation"]["visits"], 0)
        self.assertTrue(replay["actual_operation"]["forced_loss"])

    def test_refill_risk_and_blind_reservations_do_not_use_private_identities(self):
        game = _late_game()
        view = engine.snapshot(game)
        plans = legal_moves(game)
        take = next(i for i, move in enumerate(plans) if move["action"] == "take")
        reserve = next(i for i, move in enumerate(plans) if move.get("card_id") == game["market"]["1"][0]
                       and move["action"] == "reserve")
        statuses = purchase_loss_statuses(view)
        self.assertEqual((statuses[take], statuses[reserve]), (SAFE, POSSIBLE_LOSS))

        reports = []
        harmless = next(cid for cid in game["decks"]["1"] if not CARDS[cid]["points"])
        for hidden in ("c23", harmless):
            other = deepcopy(game)
            other["decks"]["1"].remove(hidden)
            other["players"][1]["reserved"] = [hidden]
            detached = engine.snapshot(other)
            expected = purchase_loss_statuses(detached)
            detached["players"][1]["reserved"] = engine.snapshot(other, 1)["players"][1]["reserved"]
            self.assertEqual(purchase_loss_statuses(detached), expected)
            reports.append(expected)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0][take], POSSIBLE_LOSS)

    def test_tie_requires_fewer_cards_for_a_forced_loss(self):
        game = _late_game()
        _show(game, "c23")
        _show(game, "c07", slot=1)
        for cid in ("c80", "c85", "c89"):
            grant(game, 0, cid)
        give_tokens(game, 0, {"red": engine.price(game["players"][0], "c07")["red"]})
        for extra_card, expected_winners, expected_status in ((None, [0, 1], SAFE), ("c21", [1], FORCED_LOSS)):
            with self.subTest(extra_card=extra_card):
                if extra_card:
                    grant(game, 0, extra_card)
                plans = legal_moves(game)
                buy = next(i for i, move in enumerate(plans) if move["action"] == "buy" and move["card_id"] == "c07")
                after = advance(game, plans[buy])
                reply = {"action": "buy", "player_id": 1, "card_id": "c23"}
                self.assertEqual(advance(after, reply)["winners"], expected_winners)
                self.assertEqual(purchase_loss_statuses(engine.snapshot(game))[buy], expected_status)


class WinningMoveTests(unittest.TestCase):
    def test_only_winning_reply_skips_model_inference(self):
        game = _late_game()
        _show(game, "c23")
        game["current_player"] = 1
        view = engine.snapshot(game)
        decision = choose_action(view, "standard", model=object())
        replay = analyze_position(view, "standard", model=_TakeFirstModel())
        self.assertEqual(decision.stats["method"], "bruteforce")
        self.assertEqual(decision.stats["simulations"], 0)
        self.assertEqual(decision.action["card_id"], "c23")
        self.assertEqual(advance(game, decision.action)["winners"], [1])
        self.assertEqual(replay["recommendation"]["action"], decision.action)
        self.assertTrue(replay["recommendation"]["forced_win"])
        self.assertEqual(replay["recommendation"]["score"], 100.0)

    def test_first_seat_checks_possible_ties_from_a_refill_or_blind_reserve(self):
        game = _late_game()
        for cid in ("c80", "c85", "c89"):
            grant(game, 0, cid)
        first, second = game["players"]
        give_tokens(game, 0, {"red": engine.price(first, "c07")["red"]})
        _avoid_scoring_market(game, second)
        _show(game, "c07")
        buy = {"action": "buy", "player_id": 0, "card_id": "c07"}
        harmless = next(cid for cid in game["decks"]["1"] if not CARDS[cid]["points"])
        game["decks"]["1"].remove(harmless)
        game["decks"]["1"].append(harmless)
        self.assertNotIn("c23", advance(game, buy)["market"]["1"])
        self.assertNotIn(buy, winning_moves(engine.snapshot(game)).values())

        row = game["market"]["1"]
        row[row.index("c07")] = game["decks"]["1"].pop()
        first["reserved"].append("c07")
        self.assertIn(buy, winning_moves(engine.snapshot(game)).values())
        second["reserved"].append(next(cid for cid in game["decks"]["1"] if not CARDS[cid]["points"]))
        game["decks"]["1"].remove(second["reserved"][0])
        self.assertNotIn(buy, winning_moves(engine.snapshot(game)).values())

    def test_noble_from_a_quiet_reply_can_prevent_a_win(self):
        game = engine.new_game(seed=42)
        game["nobles"] = ["n08"]
        for cid in ("c80", "c73", "c85"):
            grant(game, 0, cid)
        red = next(cid for cid, card in CARDS.items() if card["bonus"] == "red" and card["points"] == 2)
        for cid in ("c81", "c89", red):
            grant(game, 1, cid)
        for color in ("green", "red", "black"):
            zeroes = [cid for cid, card in CARDS.items() if card["bonus"] == color and not card["points"]]
            for cid in zeroes[:2]:
                grant(game, 1, cid)
        first, second = game["players"]
        for cid in [cid for cid, card in CARDS.items() if not card["points"] and cid not in second["cards"]][:5]:
            grant(game, 0, cid)
        give_tokens(game, 0, {"red": engine.price(first, "c07")["red"]})
        _avoid_scoring_market(game, second)
        _show(game, "c07")
        buy = {"action": "buy", "player_id": 0, "card_id": "c07"}
        reply = advance(game, buy)
        take = next(move for move in legal_moves(reply) if move["action"] == "take")
        self.assertEqual(advance(reply, take)["winners"], [0, 1])
        self.assertTrue(all(advance(reply, move)["winners"] == [0] for move in legal_moves(reply) if move["action"] == "buy"))
        self.assertNotIn(buy, winning_moves(engine.snapshot(game)).values())

    def test_multiple_wins_rank_by_root_evaluation_before_visits(self):
        game = engine.new_game(seed=42)
        for cid in ("c80", "c73", "c85"):
            grant(game, 0, cid)
        first = game["players"][0]
        give_tokens(game, 0, {"blue": engine.price(first, "c23")["blue"], "red": engine.price(first, "c07")["red"]})
        _avoid_scoring_market(game, first)
        _show(game, "c23")
        _show(game, "c07", slot=1)
        view = engine.snapshot(game)
        self.assertEqual({move["card_id"] for move in winning_moves(view).values()}, {"c23", "c07"})

        class Model(_TakeFirstModel):
            def predict_actions(self, board, actions):
                if board[6] == 0:
                    values = (0.5, -0.5)
                else:
                    # At the reply, row 43 contains the first seat's discounts.
                    blue = board[43 * COLUMNS + COLORS.index("blue")]
                    values = (-0.8, 0.8) if blue == 2 else (0.8, -0.8)
                return (1 / len(actions),) * len(actions), values

        model = Model()
        with patch.dict(LEVELS, standard=3):
            decision = choose_action(view, "standard", model=model)
            replay = analyze_position(view, "standard", model=model)
        scored = [item for item in replay["actions"] if item.get("forced_win")]
        self.assertEqual([item["action"]["card_id"] for item in scored], ["c07", "c23"])
        self.assertEqual([item["visits"] for item in scored], [1, 1])
        self.assertEqual(decision.action, replay["recommendation"]["action"])
        self.assertEqual(decision.action["card_id"], "c07")
        self.assertGreater(scored[0]["mcts_score"], scored[1]["mcts_score"])
