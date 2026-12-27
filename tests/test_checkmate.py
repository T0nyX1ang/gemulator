import os
import random
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from gemulator import engine
from gemulator.ai import analyze_position, choose_action
from gemulator.ai.checkmate import winning_moves
from gemulator.ai.checkmate.analysis import LIMITS as CHECKMATE_LIMITS
from gemulator.ai.checkmate.analysis import analyze_tactics, tactics_steps
from gemulator.ai.checkmate.parallel import _batch, default_jobs
from gemulator.ai.checkmate.solver import (
    CHECKMATE,
    NO_CHECKMATE,
    UNKNOWN,
    _annotated,
    _payable_mask,
    _Position,
    _position,
    _refill_answer,
    _root_answers,
    _root_tasks,
    _Search,
    batch_steps,
    checkmate_steps,
    evaluate_batch,
    move_key,
    solve_checkmate,
)
from gemulator.ai.effects import public_effects
from gemulator.ai.mcts.action_ids import action_indices, noble_slots
from gemulator.ai.mcts.search import SIMULATIONS, Decision
from gemulator.catalog import CARDS, COLORS
from gemulator.rules import advance, legal_moves
from gemulator.storage import GameStore
from tests.scenarios import avoid_scoring_market, crowded_game, give_tokens, grant, late_game, two_turn_game


class _TakeFirstModel:
    def predict_position(self, board, actions, slots):
        return (1.0,) + (0.0,) * (len(actions) - 1), (0.1, -0.1)


def _proof_position(view, attacker):
    position, reason = _position(view, attacker)
    if position is None:
        raise AssertionError(f"Expected a provable position, received {reason}")
    return position


def _show(game, cid, slot=0):
    tier = str(CARDS[cid]["level"])
    row, deck = game["market"][tier], game["decks"][tier]
    source = row if cid in row else deck
    source[source.index(cid)], row[slot] = row[slot], cid


class CheckmateSolverTests(unittest.TestCase):
    def test_final_purchase_mask_preserves_payment_and_noble_choices_in_order(self):
        game = crowded_game(0)
        game["players"][0]["cards"].remove("c03")
        game["decks"]["1"].append("c03")
        for cid in ("c79", "c83", "c80"):
            grant(game, 0, cid)
        give_tokens(game, 0, {"white": -2, "black": -1, "red": 2, "gold": 1})
        _show(game, "c07")
        view = engine.snapshot(game)
        position = _proof_position(view, 0)
        search = _Search(0, 0, None)
        expected = [move for move in legal_moves(game) if move["action"] == "buy" and advance(game, move)["final_round"]]
        # c07 can use gold or four red tokens and qualifies for either noble.
        self.assertEqual(sum(move["card_id"] == "c07" for move in expected), 4)
        self.assertEqual([move for _, move in search.plans(position, 1)], expected)
        self.assertEqual(
            [move for move in expected if search.after(position, move, 1)[0] == CHECKMATE],
            list(winning_moves(view).values()),
        )

    def test_payable_card_mask_matches_the_engine_with_shared_gold(self):
        rng = random.Random(27)
        for _ in range(128):
            resources = tuple(rng.randrange(8) for _ in COLORS)
            gold = rng.randrange(6)
            expected = {
                cid
                for cid, card in CARDS.items()
                if sum(max(0, card["cost"][color] - resources[i]) for i, color in enumerate(COLORS)) <= gold
            }
            mask = _payable_mask(resources, gold)
            self.assertEqual({cid for cid in CARDS if mask & (1 << int(cid[1:]))}, expected)

    def test_automatic_search_starts_at_seven_prestige(self):
        game = engine.new_game(seed=42)
        for cid in ("c70", "c82"):
            grant(game, 0, cid)
        skipped = analyze_tactics(engine.snapshot(game), "standard")[1]
        self.assertEqual((skipped["status"], skipped["reason"]), ("skipped", "score_threshold"))

        grant(game, 0, "c23")
        searched = analyze_tactics(engine.snapshot(game), "standard")[1]
        self.assertNotEqual(searched["status"], "skipped")
        self.assertEqual(searched["max_depth"], CHECKMATE_LIMITS["standard"][0])

    def test_proves_and_recommends_the_shortest_win_across_both_turns(self):
        game = two_turn_game()
        view = engine.snapshot(game)
        self.assertEqual(solve_checkmate(view, max_depth=1)["status"], NO_CHECKMATE)
        result = solve_checkmate(view, max_depth=2, time_limit=0)
        self.assertEqual((result["status"], result["depth"], result["checked_depth"]), (CHECKMATE, 2, 1))
        self.assertEqual([entry["action"]["player_id"] for entry in result["line"]], [1, 0, 1])
        self.assertEqual(result["line"][-1]["action"]["card_id"], "c23")

        model = _TakeFirstModel()
        with patch.dict(SIMULATIONS, standard=12), patch.dict(CHECKMATE_LIMITS, standard=(3, 0)):
            decision = choose_action(view, "standard", model=model)
            actual = {"step": 1, "through_step": 1, "action": decision.action, "followups": [], "complete": True}
            with patch("gemulator.ai.checkmate.solver._root_answers", wraps=_root_answers) as searches:
                report = analyze_position(view, "standard", model=model, actual_operation=actual)
        self.assertEqual(max(call.args[2] for call in searches.call_args_list), 2)
        self.assertEqual(decision.stats["checkmate_depth"], 2)
        facts = public_effects(game, advance(game, decision.action), decision.action, decision.stats)
        self.assertIn("2 手内获胜", facts[0])
        self.assertNotIn("c23", str(facts))
        self.assertEqual(report["recommendation"]["action"], decision.action)
        self.assertEqual(report["recommendation"]["score"], 100.0)
        self.assertEqual(report["checkmate"]["attack"]["depth"], 2)
        self.assertEqual(report["win_rate"], {"method": "forced", "probabilities": [0.0, 1.0, 0.0]})
        self.assertEqual(report["recommendation"]["action"], report["checkmate"]["attack"]["line"][0]["action"])
        self.assertTrue(report["recommendation"]["forced_win"])
        self.assertEqual(report["actual_operation"]["checkmate_depth"], 2)
        self.assertEqual(report["actual_operation"]["score"], 100.0)
        self.assertEqual(report["actual_operation"]["checkmate"], {"status": CHECKMATE, "depth": 2})

    def test_replay_keeps_recorded_proof_when_other_openings_time_out(self):
        view = engine.snapshot(two_turn_game())
        proof = solve_checkmate(view, max_depth=2, jobs=1)["proven_actions"][-1]
        actual = {"step": 1, "through_step": 1, "action": proof["action"], "followups": [], "complete": True}

        def limited(search, position, depth, proofs, classify, jobs, preferred_answer=None):
            if depth == 2:
                self.assertIn(move_key(actual["action"]), proofs)
                return (), 1, True
            return (yield from _root_answers(search, position, depth, proofs, classify, jobs, preferred_answer))

        with patch("gemulator.ai.checkmate.solver._root_answers", limited), patch.dict(SIMULATIONS, standard=6):
            report = analyze_position(view, "standard", model=_TakeFirstModel(), actual_operation=actual)
        self.assertEqual(report["checkmate"]["attack"]["reason"], "time")
        self.assertFalse(report["checkmate"]["attack"]["complete"])
        scored = report["actual_operation"]
        self.assertEqual(scored["checkmate"], {"status": CHECKMATE, "depth": 2})
        self.assertEqual((scored["score"], scored["checkmate_depth"]), (100.0, 2))
        self.assertEqual(report["stats"]["selected_visits"], report["recommendation"]["visits"])
        self.assertEqual(report["stats"]["tactical_nodes"], 0)

    def test_all_proven_openings_receive_full_credit_in_replay(self):
        game = crowded_game(0, nobles=False)
        slots = noble_slots(game)
        takes = [move for move in legal_moves(game, distinct=False) if move["action"] == "take"]
        exchanges = {}
        for index, move in zip(action_indices(game, takes, slots), takes, strict=True):
            exchanges.setdefault(index, []).append(move)
        first_index, (first, equivalent, *_) = next((index, moves) for index, moves in exchanges.items() if len(moves) > 1)
        other_moves = (moves[0] for index, moves in exchanges.items() if index != first_index)
        second, later = next(other_moves), next(other_moves)
        view = engine.snapshot(game)
        attack = {
            "status": CHECKMATE,
            "attacker": 0,
            "depth": 2,
            "line": [{"action": first}, {"action": later}],
            "proven_actions": [{"action": first, "depth": 2}, {"action": second, "depth": 2}],
        }

        def tactics(*args, **kwargs):
            yield from ()
            return {}, attack

        def report(actual):
            return analyze_position(
                view,
                "standard",
                model=_TakeFirstModel(),
                actual_operation={"step": 1, "through_step": 1, "action": actual, "followups": [], "complete": True},
            )

        with patch("gemulator.ai.runtime.tactics_steps", tactics), patch.dict(SIMULATIONS, standard=6):
            replay = report(later)
            self.assertCountEqual(
                [(item["action"], item["checkmate_depth"]) for item in replay["actions"] if item.get("forced_win")],
                [(first, 2), (second, 2)],
            )
            self.assertIn(replay["recommendation"]["action"], (first, second))
            self.assertFalse(replay["actual_operation"].get("forced_win"))
            self.assertLess(replay["actual_operation"]["score"], 100.0)
            self.assertTrue(report(first)["actual_operation"]["forced_win"])
            alternative = report(equivalent)["actual_operation"]
            attack.update(status=UNKNOWN, complete=False, reason="time")
            self.assertEqual(report(first)["win_rate"], {"method": "forced", "probabilities": [1.0, 0.0, 0.0]})
            attack["proven_actions"] = []
            self.assertEqual(report(first)["win_rate"]["method"], "mcts")
        self.assertTrue(alternative["forced_win"])
        self.assertEqual(alternative["score"], 100.0)

    def test_reports_a_defense_and_distinguishes_it_from_proven_losses(self):
        game = late_game()
        _show(game, "c23")
        result = solve_checkmate(engine.snapshot(game), attacker=1, max_depth=1, time_limit=0)
        self.assertEqual(result["status"], NO_CHECKMATE)
        self.assertEqual(
            (result["refutation"]["action"]["action"], result["refutation"]["action"]["card_id"]), ("reserve", "c23")
        )
        self.assertTrue(any(item["action"]["action"] == "take" for item in result["proven_actions"]))
        self.assertNotIn(
            move_key(result["refutation"]["action"]), {move_key(item["action"]) for item in result["proven_actions"]}
        )

    def test_last_back_seat_purchase_verifies_all_refills_with_a_legal_witness(self):
        for protected in (False, True):
            with self.subTest(protected=protected):
                game = late_game()
                if protected:
                    game["decks"]["1"].remove("c23")
                    game["players"][1]["reserved"].append("c23")
                position = _proof_position(engine.snapshot(game, 1), 1)
                search = _Search(1, 0, None)
                move = {"action": "reserve", "player_id": 0, "card_id": game["market"]["1"][0]}
                with patch("gemulator.ai.checkmate.solver.advance", side_effect=AssertionError("expected direct verdict")):
                    verdict, line = search.after(position, move, 1)
                draws = {card: child.board for child, card in search.outcomes(position, move)}
                wins = {
                    card
                    for card, board in draws.items()
                    if any(advance(board, reply)["winners"] == [1] for reply in legal_moves(board))
                }
                self.assertEqual(verdict, CHECKMATE if len(wins) == len(draws) else NO_CHECKMATE)
                reveal = line[0]["reveal"]
                if protected:
                    self.assertEqual(verdict, CHECKMATE)
                    self.assertEqual(advance(draws[reveal], line[1]["action"])["winners"], [1])
                else:
                    self.assertIn("c23", wins)
                    self.assertNotIn(reveal, wins)

    def test_last_back_seat_purchase_respects_the_front_seats_noble_choice(self):
        game = crowded_game(0)
        for cid in ("c70", "c79", "c81"):
            grant(game, 1, cid)
        for color in ("blue", "green"):
            cards = [cid for cid, card in CARDS.items() if card["bonus"] == color and not card["points"]]
            for cid in cards[4:7]:
                grant(game, 1, cid)
        grant(game, 1, "c39")
        back = game["players"][1]
        back["reserved"].append(back["cards"].pop())
        give_tokens(game, 1, engine.price(back, "c39"))
        avoid_scoring_market(game, back)

        position = _proof_position(engine.snapshot(game, 1), 1)
        search = _Search(1, 0, None)
        for noble, verdict in (("n04", CHECKMATE), ("n02", NO_CHECKMATE)):
            move = next(
                move
                for move in legal_moves(position.board)
                if move["action"] == "take" and any(step.get("noble_id") == noble for step in move.get("followups", ()))
            )
            after = advance(position.board, move)
            self.assertEqual(
                any(advance(after, reply)["winners"] == [1] for reply in legal_moves(after)), verdict == CHECKMATE
            )
            with patch("gemulator.ai.checkmate.solver.advance", side_effect=AssertionError("expected direct verdict")):
                result, line = search.after(position, move, 1)
            self.assertEqual(result, verdict)
            if verdict == CHECKMATE:
                self.assertEqual(advance(after, line[1]["action"])["winners"], [1])

    def test_split_purchase_refills_preserve_full_proof_and_refutation(self):
        game = late_game()
        cid = game["market"]["1"][0]
        give_tokens(game, 0, engine.price(game["players"][0], cid))
        position = _proof_position(engine.snapshot(game, 1), 1)
        move = {"action": "buy", "player_id": 0, "card_id": cid}
        tasks, parts = _root_tasks([(0, position, move)], 4, True)
        self.assertGreater(len(tasks), 1)
        self.assertCountEqual([card for _, _, _, draws in tasks for card in draws], position.pools["1"])

        batch = evaluate_batch(1, 1, tasks, None)
        steps = batch_steps(1, 1, tasks, None, pause_interval=3)
        pauses = 0
        with self.assertRaises(StopIteration) as stopped:
            while next(steps) is None:
                pauses += 1
        self.assertGreater(pauses, 0)
        self.assertEqual(stopped.exception.value, batch)
        _, results = batch
        verdict, line = _refill_answer(results, parts[0])
        original = _Search(1, 0, None).after(position, move, 1)
        self.assertEqual(verdict, original[0])
        self.assertEqual(verdict, NO_CHECKMATE)
        if not line:
            self.fail("The refutation should identify a counterexample draw.")
        self.assertNotEqual(line[0]["reveal"], "c23")
        _, winning_refill = evaluate_batch(1, 1, [(0, position, move, ("c23",))], None)
        self.assertEqual(winning_refill[0][0], CHECKMATE)
        self.assertEqual(_refill_answer(winning_refill, parts[0])[0], UNKNOWN)

    def test_blank_proof_keeps_a_concrete_witness_and_covers_the_draw_pool(self):
        game = late_game()
        game["decks"]["1"].remove("c23")
        game["players"][1]["reserved"].append("c23")
        position = _proof_position(engine.snapshot(game, 1), 1)
        move = {"action": "reserve", "player_id": 0, "card_id": game["market"]["1"][0]}
        search = _Search(1, 0, None)
        draws = position.pools["1"]
        verdict, line = search.after(position, move, 1, draws)
        self.assertEqual(verdict, CHECKMATE)
        self.assertLess(search.nodes, len(draws))
        child, reveal = next(search.outcomes(position, move))
        self.assertEqual(line[0]["reveal"], reveal)
        self.assertEqual(advance(child.board, line[1]["action"])["winners"], [1])

    def test_blank_failure_falls_back_to_each_concrete_draw(self):
        game = late_game()
        game["nobles"] = []
        second = game["players"][1]
        give_tokens(game, 1, {color: engine.price(second, cid)[color] for color, cid in (("red", "c07"), ("green", "c31"))})
        avoid_scoring_market(game, second)
        position = _proof_position(engine.snapshot(game, 1), 1)
        move = {"action": "reserve", "player_id": 0, "card_id": game["market"]["1"][0]}
        harmless = next(cid for cid in position.pools["1"] if not CARDS[cid]["points"])
        search = _Search(1, 0, None)
        blank = search._blank_refill(position, move, "1")
        self.assertEqual(blank.blanks, (1, 0, 0))
        self.assertEqual(blank.pools, position.pools)
        self.assertFalse(any(advance(blank.board, reply)["winners"] == [1] for reply in legal_moves(blank.board)))
        self.assertEqual(search.after(position, move, 1, ("c07", "c23", "c31"))[0], CHECKMATE)
        verdict, line = search.after(position, move, 1, ("c07", "c23", harmless))
        self.assertEqual((verdict, line[0]["reveal"]), (NO_CHECKMATE, harmless))

    def test_noble_bound_accounts_for_a_possible_defender_blind_purchase(self):
        game = engine.new_game(seed=42)
        game["nobles"] = ["n08"]
        for cid in ("c73", "c79", "c78"):
            grant(game, 1, cid)
        for color in ("green", "red"):
            cards = [cid for cid, card in CARDS.items() if card["bonus"] == color and not card["points"]]
            for seat in (0, 1):
                for cid in cards[3 * seat : 3 * (seat + 1)]:
                    grant(game, seat, cid)
        black = [cid for cid, card in CARDS.items() if card["bonus"] == "black" and not card["points"]]
        for cid in black[:2]:
            grant(game, 0, cid)
        game["players"][1]["reserved"] = ["c23"]
        give_tokens(game, 1, {"blue": engine.price(game["players"][1], "c23")["blue"]})
        game["market"] = {"1": [], "2": [], "3": []}
        game["decks"] = {"1": [], "2": [], "3": []}
        search = _Search(1, 0, None)
        self.assertTrue(search._last_reply_cut(_Position(game, game["decks"], ())))

        hidden = black[2]
        give_tokens(game, 0, engine.price(game["players"][0], hidden))
        placeholder = "c00"
        game["players"][0]["reserved"] = [placeholder]
        game["decks"]["1"] = [hidden]
        future = _Position(game, {"1": (hidden, placeholder), "2": (), "3": ()}, (placeholder,))
        self.assertFalse(search._last_reply_cut(future))
        relaxed = _Search(1, 0, None, ignore_defender_blind=True)
        self.assertTrue(relaxed._last_reply_cut(future))
        self.assertTrue(any(move["action"] == "buy" for _, move in search.plans(future, 1) if move))
        self.assertFalse(any(move["action"] == "buy" for _, move in relaxed.plans(future, 1) if move))
        assigned = future.swapped(0, placeholder, hidden)
        buy = {"action": "buy", "card_id": hidden, "player_id": 0}
        self.assertEqual(advance(assigned.board, buy)["players"][0]["nobles"], ["n08"])

    def test_blind_replies_do_not_split_the_attackers_information(self):
        game = two_turn_game()
        game["current_player"] = 0
        view = engine.snapshot(game, 1)
        position = _proof_position(view, 1)
        search = _Search(1, 0, None)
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
            # A shared successor must match playing each possible deck from scratch.
            deck = child.board["decks"]["1"].copy()
            if cid in child.hidden:
                assigned = child.swapped(search.defender, cid, deck[-1]).board
            else:
                index = deck.index(cid)
                deck[index], deck[-1] = deck[-1], deck[index]
                assigned = deepcopy(child.board)
                assigned["decks"]["1"] = deck
            self.assertEqual(visible.board, advance(assigned, refill))

    def test_each_blind_draw_can_require_a_different_return(self):
        game = engine.new_game(seed=42)
        game["current_player"] = 1
        for cid in ("c78", "c83", "c84"):
            grant(game, 1, cid)
        give_tokens(game, 1, {"blue": 4, "red": 4, "gold": 2})
        game["nobles"] = []
        game["market"] = {"1": [], "2": [], "3": []}
        game["decks"] = {"1": [], "2": [], "3": ["c79", "c87"]}
        position = _Position(game, game["decks"], ())
        search = _Search(1, 0, None)
        move = {"action": "reserve", "player_id": 1, "level": 3}
        for outcome, card in search.outcomes(position, move):
            assigned = deepcopy(game)
            if card != assigned["decks"]["3"][-1]:
                assigned["decks"]["3"].reverse()
            self.assertEqual(outcome.board, advance(assigned, move))
            preserving = [
                repay["tokens"] for repay in legal_moves(outcome.board) if search.after(outcome, repay, 2)[0] == CHECKMATE
            ]
            self.assertEqual(preserving, [{"blue" if card == "c79" else "red": 1}])
        status, line = search.after(position, move, 2)
        self.assertEqual(status, CHECKMATE)
        first = _annotated(line)[0]
        self.assertEqual(first["action"]["return_tokens"], {"blue" if first["reveal"] == "c79" else "red": 1})
        self.assertIn("获得黄金 ×1，归还 ", first["explanation"])
        self.assertEqual(sum(step["action"]["action"] == "return_tokens" for step in _annotated(line)), 0)
        for color in ("blue", "red", "gold"):
            self.assertEqual(search.after(position, dict(move, return_tokens={color: 1}), 2)[0], NO_CHECKMATE)

    def test_parallel_and_serial_classify_the_same_actions(self):
        game = late_game()
        _show(game, "c23")
        game.update(current_player=1, final_round=True)
        for cid in ("c86", "c87", "c89"):
            grant(game, 0, cid)
        view = engine.snapshot(game)
        with patch("gemulator.ai.checkmate.parallel.os.cpu_count", return_value=4):
            serial, parallel = (
                solve_checkmate(view, min_depth=2, max_depth=2, classify=True, jobs=jobs, time_limit=10) for jobs in (1, 2)
            )
        self.assertEqual(parallel["jobs"], 2)
        for field in ("status", "depth", "checked_depth", "proven_actions", "refutation"):
            self.assertEqual(serial[field], parallel[field])

    def test_parallel_deadline_marks_incomplete_proof_unknown(self):
        view = engine.snapshot(two_turn_game())
        known = solve_checkmate(view, max_depth=2, jobs=1)
        action = known["proven_actions"][0]["action"]
        steps = checkmate_steps(view, min_depth=3, max_depth=3, classify=True, jobs=2, time_limit=10)
        _, _, tasks, _, _, deadline, _, ignore_defender_blind = next(steps)
        self.assertFalse(ignore_defender_blind)
        index = next(i for i, _, move, _ in tasks if move_key(move) == move_key(action))
        with self.assertRaises(StopIteration) as stopped:
            steps.send((1, {index: (CHECKMATE, known["line"])}, 2, True))
        result = stopped.exception.value
        self.assertIsNotNone(deadline)
        self.assertEqual((result["status"], result["reason"], result["complete"]), (UNKNOWN, "time", False))
        self.assertEqual(result["proven_actions"], [{"action": action, "depth": 3}])

    def test_native_refutation_skips_only_other_draws_of_the_same_move(self):
        flag = SimpleNamespace(buf=bytearray(2), close=lambda: None)
        opened = []

        def after(search, position, move, depth, refills):
            opened.append((search, move))
            search.nodes += 1
            return (NO_CHECKMATE if move == "refuted" else CHECKMATE), ()

        first = [(0, None, "refuted", ("c00",))]
        later = [(1, None, "same move", ("c01",)), (2, None, "other move", None)]
        with (
            patch("gemulator.ai.checkmate.parallel.SharedMemory", return_value=flag),
            patch("gemulator.ai.checkmate.parallel._worker_search", None),
            patch.object(_Search, "after", after),
        ):
            self.assertEqual(_batch(1, 3, first, "test", None, {0: 1, 1: 1}), (1, {0: (NO_CHECKMATE, ())}))
            self.assertEqual(_batch(1, 3, later, "test", None, {0: 1, 1: 1}), (1, {2: (CHECKMATE, ())}))
        self.assertEqual([move for _, move in opened], ["refuted", "other move"])
        self.assertIs(opened[0][0], opened[1][0])

    def test_native_checkmate_jobs_cannot_exceed_three_quarters_of_logical_cores(self):
        with patch("gemulator.ai.checkmate.parallel.os.cpu_count", return_value=7):
            with patch.dict(os.environ, GEMULATOR_CHECKMATE_JOBS="100"):
                self.assertEqual(default_jobs(), 5)
                self.assertEqual(default_jobs(100), 5)
            with patch.dict(os.environ, GEMULATOR_CHECKMATE_JOBS="2"):
                self.assertEqual(default_jobs(), 2)
        with patch("gemulator.ai.checkmate.parallel.os.cpu_count", return_value=1):
            self.assertEqual(default_jobs(100), 1)

    def test_existing_blind_reservation_and_deck_order_leave_proof_unchanged(self):
        game = two_turn_game()
        results = []
        for offset in (0, -1):
            variant = deepcopy(game)
            variant["players"][0]["reserved"] = [variant["decks"]["1"].pop(offset)]
            variant["decks"]["1"].reverse()
            view = engine.snapshot(variant)
            result = solve_checkmate(view, max_depth=2, jobs=1)
            self.assertEqual(result["status"], CHECKMATE)
            results.append({key: value for key, value in result.items() if key != "elapsed_ms"})
        self.assertEqual(*results)

    def test_timeout_and_unavailable_attacker_information_are_unknown(self):
        game = two_turn_game()
        hidden = solve_checkmate(engine.snapshot(game, 0), attacker=1)
        self.assertEqual((hidden["status"], hidden["reason"]), (UNKNOWN, "attacker_private_cards"))
        with patch("gemulator.ai.checkmate.solver.perf_counter", side_effect=(0, 1, 1)):
            timed = solve_checkmate(engine.snapshot(game), max_depth=2, time_limit=0.1)
        self.assertEqual((timed["status"], timed["reason"]), (UNKNOWN, "time"))

    def test_pending_noble_choice_completes_only_one_turn(self):
        game = crowded_game(1)
        for cid in ("c81", "c85", "c89"):
            grant(game, 1, cid)
        game["phase"] = "choose_noble"
        result = solve_checkmate(engine.snapshot(game), max_depth=1)
        self.assertEqual((result["status"], result["depth"]), (CHECKMATE, 1))
        action = result["line"][0]["action"]
        self.assertEqual(action["action"], "choose_noble")
        self.assertEqual(advance(game, action)["winners"], [1])


class ReplayProofTests(unittest.TestCase):
    def setUp(self):
        for context in (
            patch.dict(SIMULATIONS, fast=16),
            patch.dict(CHECKMATE_LIMITS, fast=(2, 0)),
            patch("gemulator.ai.runtime.search_jobs", return_value=1),
        ):
            context.start()
            self.addCleanup(context.stop)

    @staticmethod
    def table(game):
        store = GameStore(model=_TakeFirstModel())
        store._game = game
        store._controllers = ["human", "human"]
        store._start_history()
        return store

    @staticmethod
    def play(store, action, **options):
        game = store._game
        store.action(dict(action=action, player_id=game["current_player"], revision=game["revision"], **options))

    def test_played_win_survives_a_direct_jump_and_keeps_the_defenders_search(self):
        store = self.table(two_turn_game())
        self.play(store, "take", tokens={"white": 1, "blue": 1, "red": 1})
        view = engine.snapshot(store._game)
        self.play(store, "take", tokens={"black": 2})
        raw = analyze_position(view, "fast", model=_TakeFirstModel(), actual_operation=store._actual_operation(1))
        direct = store.analysis(1, level="fast")
        opening = store.analysis(0, level="fast")
        self.assertTrue(opening["actual_operation"]["forced_win"])
        self.assertEqual(direct["win_rate"], {"method": "forced", "probabilities": [0.0, 1.0, 0.0]})
        self.assertEqual(direct["alternatives"], [])
        self.assertEqual(direct["win_rate"], opening["win_rate"])
        self.assertEqual(direct["root_value"], raw["root_value"])
        self.assertEqual(direct["stats"]["simulations"], 16)
        for field in ("recommendation", "actual_operation"):
            for key in ("action", "visits", "q"):
                self.assertEqual(direct[field][key], raw[field][key])
        replies = [
            direct["actual_operation"],
            direct["recommendation"],
            *direct["actions"],
            *direct["take_options"],
            *direct["decks"].values(),
            *(item for card in direct["cards"].values() for item in card["alternatives"].values()),
        ]
        self.assertTrue(
            all(item["forced_loss"] and item["score"] == -100 and item["win_probability"] == 0 for item in replies)
        )
        self.assertNotIn("'c23'", repr(direct))
        with patch("gemulator.ai.checkmate.solver._check_preferred", side_effect=AssertionError("cached proof")):
            self.assertEqual(store.analysis(1, viewer=1, level="fast")["win_rate"], direct["win_rate"])
        self.assertTrue(store.analysis(2, level="fast")["recommendation"]["forced_win"])

    def test_an_unplayed_winning_option_does_not_force_the_next_position(self):
        store = self.table(two_turn_game())
        self.play(store, "take", tokens={"white": 1, "green": 1, "red": 1})
        opening = store.analysis(0, level="fast")
        self.assertTrue(opening["recommendation"]["forced_win"])
        self.assertFalse(opening["actual_operation"].get("forced_win"))
        self.assertEqual(store.analysis(1, level="fast")["win_rate"]["method"], "mcts")
        store._analysis_cache.clear()
        self.assertEqual(store.analysis(1, level="fast")["win_rate"]["method"], "mcts")

    def test_later_proof_replaces_a_timed_out_estimate_across_levels(self):
        store = self.table(two_turn_game())
        self.play(store, "take", tokens={"white": 1, "blue": 1, "red": 1})
        with (
            patch.dict(CHECKMATE_LIMITS, fast=(2, 0.1)),
            patch("gemulator.ai.checkmate.solver.perf_counter", side_effect=(0, 1)),
        ):
            self.assertEqual(store.analysis(1, level="fast")["win_rate"]["method"], "mcts")
        with patch.dict(SIMULATIONS, standard=8):
            opening = store.analysis(0, level="standard")
        self.assertTrue(opening["actual_operation"]["forced_win"])
        reply = store.analysis(1, level="fast")
        self.assertEqual(reply["win_rate"], opening["win_rate"])
        self.assertTrue(reply["recommendation"]["forced_loss"])
        self.assertEqual(reply["stats"]["nodes"], 16)

    def test_first_seat_win_applies_to_the_last_reply_then_terminal_takes_precedence(self):
        game = two_turn_game()
        game["players"].reverse()
        for seat, player in enumerate(game["players"]):
            player["id"] = seat
        game["current_player"] = 0
        give_tokens(game, 0, {"blue": 1})
        store = self.table(game)
        self.play(store, "buy", card_id="c23")
        self.play(store, "take", tokens={"red": 2})
        self.assertEqual(store.analysis(1, level="fast")["win_rate"], {"method": "forced", "probabilities": [1, 0, 0]})
        self.assertEqual(store.analysis(2, level="fast")["win_rate"], {"method": "terminal", "probabilities": [1, 0, 0]})

    def test_blind_draw_can_make_only_some_returns_winning(self):
        game = late_game()
        game["current_player"] = 1
        # c23 needs three blue. The actual draw gives the second seat a
        # private winning purchase only if it keeps two blue and the gold.
        give_tokens(game, 1, {"blue": -1, "white": 4, "red": 4, "gold": 1})
        avoid_scoring_market(game, game["players"][1])
        give_tokens(game, 1, {"gold": -1})
        game["decks"]["1"].remove("c23")
        game["decks"]["1"].append("c23")
        for color, wins in (("red", True), ("gold", False)):
            with self.subTest(color=color):
                store = self.table(deepcopy(game))
                self.play(store, "reserve", level=1)
                self.play(store, "return_tokens", tokens={color: 1})
                with patch.dict(CHECKMATE_LIMITS, fast=(1, 0)):
                    self.assertEqual(store.analysis(1, level="fast")["win_rate"]["method"], "mcts")
                store._analysis_cache.clear()
                cold = store.analysis(1, level="fast")["win_rate"]
                store._analysis_cache.clear()
                report = store.analysis(0, level="fast")
                self.assertEqual(report["win_rate"]["method"], "mcts")
                self.assertFalse(report["actual_operation"]["opening"].get("forced_win"))
                returned = report["return_decision"]
                self.assertEqual(returned["win_rate"], {"method": "forced", "probabilities": [0, 1, 0]})
                self.assertEqual(returned["actual"].get("forced_win", False), wins)
                self.assertEqual(returned["recommendation"]["checkmate_depth"], 2)
                proof = returned["checkmate"]["attack"]
                self.assertEqual((proof["status"], proof["depth"]), ("checkmate", 2))
                self.assertTrue(proof["line"])
                self.assertEqual(proof["line"][0]["action"]["action"], "return_tokens")
                self.assertGreater(report["stats"]["return_checkmate_nodes"], 0)
                self.assertEqual(store.analysis(1, level="fast")["win_rate"], cold)
                self.assertEqual(cold["method"], "forced" if wins else "mcts")
                public = store.analysis(0, viewer=0, level="fast")
                self.assertEqual(public["stats"]["return_checkmate_nodes"], 0)
                self.assertEqual(public["return_decision"]["win_rate"]["method"], "mcts")
                self.assertIsNone(public["return_decision"]["revealed_card"])
                self.assertEqual(public["return_decision"]["checkmate"]["attack"]["status"], "skipped")
                self.assertNotIn("line", public["return_decision"]["checkmate"]["attack"])

    def test_public_replay_does_not_probe_a_return_as_the_actor(self):
        game = late_game()
        game["current_player"] = 1
        give_tokens(game, 1, {"white": 4, "red": 3})
        store = self.table(game)
        self.play(store, "reserve", card_id=game["market"]["1"][0], return_tokens={"red": 1})
        with patch("gemulator.ai.checkmate.analysis.checkmate_steps") as solver:
            public = store.analysis(0, viewer=0, level="fast")
        solver.assert_not_called()
        self.assertEqual(public["return_decision"]["win_rate"]["method"], "mcts")
        self.assertEqual(public["stats"]["tactical_nodes"], 0)
        self.assertEqual(public["stats"]["return_tactical_nodes"], 0)

    def test_winning_reservation_requires_a_winning_return(self):
        for inline in (True, False):
            for color, expected in (("gold", "mcts"), ("red", "forced")):
                with self.subTest(inline=inline, color=color):
                    game = two_turn_game()
                    give_tokens(game, 1, {"white": 4, "red": 4})
                    avoid_scoring_market(game, game["players"][1])
                    store = self.table(game)
                    if inline:
                        self.play(store, "reserve", level=2, return_tokens={color: 1})
                    else:
                        self.play(store, "reserve", level=2)
                        self.assertEqual(store._game["phase"], "return_tokens")
                        self.play(store, "return_tokens", tokens={color: 1})
                    with patch("gemulator.ai.runtime.tactics_steps", wraps=tactics_steps) as probes:
                        report = store.analysis(0, level="fast")
                    # One proof per decision, even with several guaranteed
                    # returns for a single pre-draw reservation.
                    self.assertEqual(probes.call_count, 2)
                    self.assertEqual(
                        report["stats"]["return_selected_visits"], report["return_decision"]["recommendation"]["visits"]
                    )
                    played = report["actual_operation"]
                    self.assertEqual(played.get("forced_win", False), color == "red")
                    self.assertEqual(played["win_probability"] == 1.0, color == "red")
                    self.assertEqual(played["action"]["return_tokens"], {color: 1})
                    self.assertEqual(played["followups"], [])
                    self.assertTrue(report["decks"]["2"]["forced_win"])
                    openings = report["checkmate"]["attack"]["proven_actions"]
                    reservations = [item for item in openings if item["action"].get("level") == 2]
                    self.assertNotIn("return_tokens", report["decks"]["2"]["action"])
                    self.assertTrue(played["opening"]["forced_win"])
                    self.assertTrue(report["return_decision"]["recommendation"]["forced_win"])
                    self.assertTrue(all(item.get("forced_win") for item in report["return_decision"]["alternatives"]))
                    self.assertEqual(report["return_decision"]["actual"].get("forced_win", False), color == "red")
                    self.assertTrue(any("归还 红宝石 x1" in item["explanation"] for item in reservations))
                    self.assertFalse(any("归还 金币 x1" in item["explanation"] for item in reservations))
                    self.assertEqual(store.analysis(1, level="fast")["win_rate"]["method"], expected)


class AttackOnlyTests(unittest.TestCase):
    def test_opponent_win_does_not_trigger_a_second_probe_or_override_mcts(self):
        game = late_game()
        game["decks"]["1"].remove("c23")
        game["players"][1]["reserved"].append("c23")
        game["players"][1]["public_reserved"].append("c23")
        view = engine.snapshot(game)
        with (
            patch.dict(SIMULATIONS, standard=6),
            patch("gemulator.ai.checkmate.analysis.checkmate_steps") as solver,
        ):
            decision = choose_action(view, "standard", model=_TakeFirstModel())
            replay = analyze_position(view, "standard", model=_TakeFirstModel())
        solver.assert_not_called()
        self.assertNotIn("defense", decision.stats)
        self.assertEqual(set(replay["checkmate"]), {"attack"})
        self.assertEqual(replay["checkmate"]["attack"]["reason"], "score_threshold")
        self.assertEqual(replay["win_rate"]["method"], "mcts")

    def test_private_reservation_is_available_to_the_mover_only(self):
        game = two_turn_game()
        own = engine.snapshot(game, 1)
        other = engine.snapshot(game, 0)
        self.assertEqual(own["players"][1]["reserved"][0]["id"], "c23")
        self.assertNotIn("id", other["players"][1]["reserved"][0])
        with patch.dict(SIMULATIONS, standard=6), patch.dict(CHECKMATE_LIMITS, standard=(3, 0)):
            with patch("gemulator.ai.checkmate.analysis.checkmate_steps", wraps=checkmate_steps) as solver:
                replay = analyze_position(own, "standard", model=_TakeFirstModel())
            solver.assert_called_once()
            self.assertEqual((replay["checkmate"]["attack"]["status"], replay["checkmate"]["attack"]["depth"]), (CHECKMATE, 2))
            with patch("gemulator.ai.checkmate.analysis.checkmate_steps") as solver:
                public_replay = analyze_position(other, "standard", model=_TakeFirstModel())
            solver.assert_not_called()
        self.assertEqual(public_replay["checkmate"]["attack"]["reason"], "actor_view_required")
        self.assertEqual(public_replay["win_rate"]["method"], "mcts")
        self.assertFalse(any(item.get("forced_win") for item in public_replay["actions"]))
        self.assertFalse(any(item["action"].get("card_id") == "c23" for item in public_replay["actions"]))

    def test_ai_chooses_a_return_after_the_actual_reservation(self):
        game = engine.new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        card = game["decks"]["1"][-1]
        store = GameStore()
        store._game = game
        store._controllers = ["ai", "human"]
        store._start_history()

        def decide(view, level, **kwargs):
            if view["phase"] == "action":
                return Decision(
                    {"action": "reserve", "level": 1, "player_id": 0}, "盲预留", {"nodes": 400, "simulations": 400}
                )
            self.assertEqual(view["players"][0]["reserved"][-1]["id"], card)
            return Decision(
                {"action": "return_tokens", "tokens": {"blue": 1}, "player_id": 0}, "归还", {"nodes": 12, "simulations": 0}
            )

        with patch("gemulator.storage.choose_action", side_effect=decide) as choose:
            result = store.ai_step(game["revision"], store._session_id)
        self.assertEqual(choose.call_count, 2)
        self.assertEqual(result["current_player"], 1)
        self.assertEqual(result["history_length"], 1)
        entry = result["log"][-1]
        self.assertEqual(entry["action"]["return_tokens"], {"blue": 1})
        self.assertEqual(entry["message"], "从 1 级牌堆盲抽并预留一张卡牌，获得黄金 ×1，归还 蓝宝石 x1")
        self.assertEqual(result["last_ai"][0]["action"], entry["action"])
        self.assertEqual(result["last_ai"][0]["explanation"], entry["message"])
        self.assertEqual(result["last_ai"][0]["stats"]["nodes"], 412)
        self.assertEqual(store.replay(1)["state"]["current_player"], 1)


class WinningMoveTests(unittest.TestCase):
    def test_strict_win_always_precedes_a_shorter_conditional_win(self):
        view = engine.snapshot(two_turn_game())
        moves = legal_moves(two_turn_game())
        strict, optimistic = moves[1], moves[0]
        calls = []

        def probe(*args, ignore_defender_blind=False, **kwargs):
            yield from ()
            calls.append(ignore_defender_blind)
            i, move, depth = (0, optimistic, 1) if ignore_defender_blind else (1, strict, 2)
            return {i: move}, {
                "status": CHECKMATE,
                "depth": depth,
                "complete": True,
                "nodes": 5,
                "proven_actions": [{"action": move, "depth": depth}],
            }

        with patch("gemulator.ai.runtime.tactics_steps", probe), patch.dict(SIMULATIONS, fast=8):
            decision = choose_action(view, "fast", model=_TakeFirstModel(), ignore_defender_blind=True)
            report = analyze_position(view, "fast", model=_TakeFirstModel())
        self.assertEqual(calls, [False, False])
        self.assertEqual(decision.action, strict)
        self.assertEqual(decision.stats["simulations"], 0)
        self.assertEqual(report["recommendation"]["action"], strict)
        self.assertEqual(report["stats"]["selected_visits"], report["recommendation"]["visits"])
        self.assertNotEqual(report["stats"]["selected_visits"], report["stats"]["raw_mcts_selected_visits"])

    def test_optimistic_probe_only_uses_remaining_time(self):
        view = engine.snapshot(two_turn_game())
        limits = []

        def probe(*args, time_limit=None, **kwargs):
            yield from ()
            limits.append(time_limit)
            return {}, {"status": NO_CHECKMATE, "nodes": 7, "complete": True}

        with (
            patch("gemulator.ai.runtime.tactics_steps", probe),
            patch("gemulator.ai.runtime.perf_counter", side_effect=(0, 0, 8, 10, 0, 0, 11, 12)),
            patch.dict(CHECKMATE_LIMITS, fast=(3, 10)),
            patch.dict(SIMULATIONS, fast=8),
        ):
            first = choose_action(view, "fast", model=_TakeFirstModel(), ignore_defender_blind=True)
            second = choose_action(view, "fast", model=_TakeFirstModel(), ignore_defender_blind=True)
        self.assertEqual(limits, [None, 2, None])
        self.assertEqual(first.stats["nodes"], 8 + 14)
        self.assertEqual(second.stats["nodes"], 8 + 7)

    def test_two_turn_win_with_no_possible_hidden_reply_is_strict(self):
        view = engine.snapshot(two_turn_game())
        with (
            patch.dict(SIMULATIONS, fast=16),
            patch.dict(CHECKMATE_LIMITS, fast=(2, 0)),
            patch("gemulator.ai.runtime.search_jobs", return_value=1),
        ):
            decision = choose_action(view, "fast", model=_TakeFirstModel(), ignore_defender_blind=True)
        self.assertEqual(decision.stats["checkmate_depth"], 2)
        self.assertTrue(decision.stats["forced_win"])
        self.assertNotIn("conditional_checkmate", decision.stats)

    def test_only_winning_reply_skips_model_inference(self):
        game = late_game()
        _show(game, "c23")
        game["current_player"] = 1
        view = engine.snapshot(game)
        decision = choose_action(view, "standard", model=object())
        replay = analyze_position(view, "standard", model=_TakeFirstModel())
        self.assertEqual(decision.stats["method"], "checkmate")
        self.assertEqual(decision.stats["simulations"], 0)
        self.assertEqual(decision.stats["nodes"], analyze_tactics(view, "standard")[1]["nodes"])
        self.assertGreater(decision.stats["nodes"], 0)
        self.assertEqual(decision.action["card_id"], "c23")
        after = advance(game, decision.action)
        self.assertEqual(after["winners"], [1])
        facts = public_effects(game, after, decision.action, decision.stats)
        self.assertEqual([fact.split(" · ")[0] for fact in facts], ["必胜"])
        self.assertEqual(replay["recommendation"]["action"], decision.action)
        self.assertTrue(replay["recommendation"]["forced_win"])
        self.assertEqual(replay["recommendation"]["score"], 100.0)

    def test_first_seat_checks_possible_ties_from_a_refill_or_blind_reserve(self):
        game = late_game()
        for cid in ("c80", "c85", "c89"):
            grant(game, 0, cid)
        first, second = game["players"]
        give_tokens(game, 0, {"red": engine.price(first, "c07")["red"]})
        avoid_scoring_market(game, second)
        _show(game, "c07")
        buy = {"action": "buy", "player_id": 0, "card_id": "c07"}
        harmless = next(cid for cid in game["decks"]["1"] if not CARDS[cid]["points"])
        game["decks"]["1"].remove(harmless)
        game["decks"]["1"].append(harmless)
        self.assertNotIn("c23", advance(game, buy)["market"]["1"])
        self.assertNotIn(buy, winning_moves(engine.snapshot(game)).values())
        self.assertNotIn(buy, winning_moves(engine.snapshot(game), ignore_defender_blind=True).values())

        row = game["market"]["1"]
        row[row.index("c07")] = game["decks"]["1"].pop()
        first["reserved"].append("c07")
        self.assertIn(buy, winning_moves(engine.snapshot(game)).values())
        second["reserved"].append(next(cid for cid in game["decks"]["1"] if not CARDS[cid]["points"]))
        game["decks"]["1"].remove(second["reserved"][0])
        view = engine.snapshot(game)
        self.assertNotIn(buy, winning_moves(view).values())
        self.assertIn(buy, winning_moves(view, ignore_defender_blind=True).values())
        self.assertNotEqual(solve_checkmate(view, max_depth=1, jobs=1)["status"], CHECKMATE)
        self.assertEqual(solve_checkmate(view, max_depth=1, jobs=1, ignore_defender_blind=True)["status"], CHECKMATE)
        with patch.dict(SIMULATIONS, standard=8), patch.dict(CHECKMATE_LIMITS, standard=(1, 0)):
            decision = choose_action(view, "standard", model=_TakeFirstModel(), ignore_defender_blind=True)
            replay = analyze_position(view, "standard", model=_TakeFirstModel())
        self.assertEqual(decision.action, buy)
        self.assertTrue(decision.stats["conditional_checkmate"])
        facts = public_effects(game, advance(game, decision.action), decision.action, decision.stats)
        self.assertIn("乐观胜势", facts[0])
        self.assertEqual(len(facts), 1)
        self.assertNotIn(second["reserved"][0], str(facts))
        self.assertNotIn("必胜", str(facts))
        self.assertFalse(decision.stats["forced_win"])
        self.assertIsNone(decision.stats["value"])
        self.assertNotEqual(replay["checkmate"]["attack"]["status"], CHECKMATE)
        self.assertEqual(replay["recommendation"]["action"], buy)
        self.assertTrue(replay["recommendation"]["conditional_checkmate"])
        self.assertFalse(replay["recommendation"].get("forced_win"))
        self.assertEqual(replay["win_rate"]["method"], "mcts")
        self.assertEqual(replay["stats"]["tactical_simulations"], 0)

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
        avoid_scoring_market(game, second)
        _show(game, "c07")
        buy = {"action": "buy", "player_id": 0, "card_id": "c07"}
        reply = advance(game, buy)
        take = next(move for move in legal_moves(reply) if move["action"] == "take")
        self.assertEqual(advance(reply, take)["winners"], [0, 1])
        self.assertTrue(all(advance(reply, move)["winners"] == [0] for move in legal_moves(reply) if move["action"] == "buy"))
        self.assertNotIn(buy, winning_moves(engine.snapshot(game)).values())

    def test_replay_collects_all_one_turn_wins_and_stops(self):
        game = engine.new_game(seed=42)
        for cid in ("c80", "c73", "c85"):
            grant(game, 0, cid)
        first = game["players"][0]
        give_tokens(game, 0, {"blue": engine.price(first, "c23")["blue"], "red": engine.price(first, "c07")["red"]})
        avoid_scoring_market(game, first)
        _show(game, "c23")
        _show(game, "c07", slot=1)
        view = engine.snapshot(game)
        self.assertEqual({move["card_id"] for move in winning_moves(view).values()}, {"c23", "c07"})

        class Model(_TakeFirstModel):
            def predict_position(self, board, actions, slots):
                if not any(player["turns"] for player in board["players"]):
                    values = (0.5, -0.5)
                else:
                    blue = engine.bonuses(board["players"][0])["blue"]
                    values = (-0.8, 0.8) if blue == 2 else (0.8, -0.8)
                return (1 / len(actions),) * len(actions), values

        model = Model()
        with patch.dict(SIMULATIONS, standard=3):
            decision = choose_action(view, "standard", model=model)
            actual = {"step": 1, "through_step": 1, "action": decision.action, "followups": [], "complete": True}
            with patch("gemulator.ai.checkmate.solver._root_answers", wraps=_root_answers) as searches:
                replay = analyze_position(view, "standard", model=model, actual_operation=actual)
        self.assertEqual(decision.stats["nodes"], 3 + analyze_tactics(view, "standard")[1]["nodes"])
        self.assertEqual(replay["stats"]["tactical_simulations"], 3)
        self.assertEqual(replay["stats"]["tactical_nodes"], 3)
        self.assertEqual(replay["stats"]["eligible_tactical_candidates"], 2)
        self.assertEqual(replay["stats"]["nodes"], 6 + replay["checkmate"]["attack"]["nodes"])
        self.assertEqual(replay["recommendation"]["action"], decision.action)
        self.assertEqual(replay["stats"]["selected_visits"], replay["recommendation"]["visits"])
        self.assertEqual(replay["stats"]["tactical_selected_visits"], decision.stats["selected_visits"])
        self.assertEqual([call.args[2] for call in searches.call_args_list], [1])
        scored = [item for item in replay["actions"] if item.get("forced_win")]
        self.assertCountEqual([item["action"]["card_id"] for item in scored], ["c23", "c07"])
        self.assertTrue(all(item["checkmate_depth"] == 1 and item["score"] == 100.0 for item in scored))
        self.assertEqual(replay["recommendation"]["checkmate_depth"], 1)
        self.assertEqual(decision.action["card_id"], "c07")
        self.assertEqual(decision.stats["mcts_score"], 80.0)
        self.assertNotIn("comparison", decision.stats)
        alternative = replay["alternatives"][0]
        self.assertNotEqual(alternative["action"], replay["recommendation"]["action"])
        self.assertTrue(alternative["forced_win"])
        self.assertEqual(alternative["score"], 100.0)
        self.assertTrue(replay["actual_operation"]["forced_win"])
        self.assertEqual(replay["actual_operation"]["score"], 100.0)
