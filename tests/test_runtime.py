"""Regression coverage for the independent runtime and browser transport."""
import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
import zipfile
from unittest.mock import patch

from build_static import build
from gemulator.ai import core as ai, browser as parallel_browser, parallel as parallel_search, keys, micro
from gemulator.ai.params import normalize_params, player_params
from gemulator.api import Application
from gemulator.compat import asdict
from gemulator.storage import GameStore, StaleStateError
from gemulator.engine import snapshot, new_game
from tests.scenarios import mixed_reservation_position
from tests.test_micro_keys import micro_runtime

ROOT = Path(__file__).resolve().parents[1]


def calculate(job):
    job = deepcopy(job)
    job["params"] = normalize_params(job["params"])
    decision, transitions, followups, _ = GameStore.calculate_ai_step(job)
    return {"decision": asdict(decision), "followups": followups,
            "steps": [{"command": command, "metadata": metadata} for _, _, command, metadata in transitions]}


class BrowserTransportTests(unittest.TestCase):
    def setUp(self):
        self.app = Application()
        self.state = self.app.request("/api/new-game", "POST", body={
            "revision": 1, "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})

    def test_cancelled_calculation_cannot_commit_or_cancel_its_replacement(self):
        first = self.app.begin_ai({"revision": self.state["revision"]})
        result = calculate(first)
        state = self.app.request("/api/ai-control", "POST", body={"revision": self.state["revision"],
                                 "ai_levels": ["standard", "strong"]})
        second = self.app.begin_ai({"revision": state["revision"]})
        self.assertEqual(second["level"], "standard")
        with self.assertRaises(StaleStateError):
            self.app.complete_ai(first["id"], result)
        self.app.cancel_ai(first["id"])
        self.assertEqual(self.app.store._ai_job["id"], second["id"])
        state = self.app.complete_ai(second["id"], calculate(second))
        self.assertEqual(state["history_length"], 1)
        self.assertEqual(state["current_player"], 1)

    def test_restore_preserves_policy_identity_ai_decisions_and_replay_score(self):
        params = json.loads((ROOT / "config/ai_params_best.json").read_text(encoding="utf-8-sig"))
        app = Application(params)
        state = app.request("/api/new-game", "POST", body={
            "revision": 1, "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})
        for _ in range(2):
            job = app.begin_ai({"revision": state["revision"]})
            state = app.complete_ai(job["id"], calculate(job))
        saved = json.loads(json.dumps(app.export_session()))
        restored = Application()
        self.assertEqual(restored.restore_session(saved), state)
        self.assertEqual([p.fingerprint for p in restored.store._ai_params], [p.fingerprint for p in player_params(params)])
        job = restored.begin_analysis({"step": ["0"], "level": ["fast"]})
        score = ai.analyze_position(job["view"], level=job["level"], params=job["params"],
                                    recent_positions=job["recent_positions"], actual_operation=job["actual_operation"])
        analysis = restored.complete_analysis(job["id"], score)
        self.assertEqual(analysis["actual_operation"]["status"], "scored")
        self.assertAlmostEqual(analysis["actual_operation"]["score"], state["last_ai"][0]["stats"]["value"], places=2)
        self.assertEqual(restored.request("/api/replay", query={"step": ["1"]})["state"]["viewer"], 1)
        self.assertTrue(restored.begin_analysis({"step": ["0"], "level": ["fast"]})["cached"]["cached"])

    def test_atomic_full_hand_reservation_and_blind_card_privacy_survive_restore(self):
        # Construct a valid ten-token board without depending on a long sequence.
        game = self.app.store._game
        self.app.store._controllers = ["human", "human"]
        for color in ("white", "blue", "green", "red", "black"):
            game["players"][0]["tokens"][color] = 2
            game["bank"][color] -= 2
        self.app.store._start_history()
        state = self.app.store.read()
        command = {"action": "reserve", "level": 2, "player_id": 0, "revision": state["revision"],
                   "return_tokens": {"blue": 1}}
        after = self.app.request("/api/actions", "POST", body=command)
        self.assertEqual(after["history_length"], 1)
        self.assertEqual(after["phase"], "action")
        self.assertEqual(sum(after["players"][0]["tokens"].values()), 10)
        self.assertEqual(after["log"][-1]["action"]["return_tokens"], {"blue": 1})
        restored = Application()
        restored.restore_session(json.loads(json.dumps(self.app.export_session())))
        own = restored.request("/api/state", query={"viewer": ["0"]})
        other = restored.request("/api/state", query={"viewer": ["1"]})
        self.assertIn("id", own["players"][0]["reserved"][0])
        self.assertEqual(other["players"][0]["reserved"][0], {"hidden": True, "level": 2})
        self.assertEqual(restored.store.read(), after)

    def test_replaced_analysis_cannot_publish_stale_result(self):
        first = self.app.begin_analysis({"step": ["0"], "viewer": ["0"], "level": ["fast"]})
        second = self.app.begin_analysis({"step": ["0"], "viewer": ["1"], "level": ["fast"]})
        with self.assertRaises(StaleStateError):
            self.app.complete_analysis(first["id"], {})
        self.assertEqual(self.app.store._analysis_job["id"], second["id"])
        self.assertFalse(self.app.store._analysis_cache)
        self.app.complete_analysis(second["id"], {"status": "ok"})
        replacement = self.app.begin_analysis({"step": ["0"], "viewer": ["0"], "level": ["fast"]})
        # Returning to a cached position also cancels the intervening task.
        query = {"step": ["0"], "viewer": ["1"], "level": ["fast"]}
        cached = self.app.request("/api/replay-analysis", query=query)
        self.assertTrue(cached["cached"])
        self.assertEqual(self.app.begin_analysis(query)["cached"], cached)
        with self.assertRaises(StaleStateError):
            self.app.complete_analysis(replacement["id"], {})

    def test_native_and_worker_analysis_share_followers_cache_and_cancellation(self):
        entered, release = Event(), Event()

        def delayed(view, *, cancelled, **kwargs):
            entered.set()
            if not release.wait(3):
                raise AssertionError("Analysis was not released")
            self.assertFalse(cancelled())
            return {"status": "ok", "scores": [1.0]}

        with patch("gemulator.storage.analyze_position", side_effect=delayed) as calculate_position, \
                ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(self.app.request, "/api/replay-analysis", query={
                "step": ["0"], "viewer": ["0"], "level": ["fast"], "request_id": ["native"]})
            try:
                self.assertTrue(entered.wait(2))
                joined = self.app.begin_analysis({"step": ["0"], "viewer": ["0"], "level": ["fast"],
                                                  "request_id": ["worker"]})
                self.assertTrue(joined["follower"])
                cancelled = self.app.request("/api/replay-analysis-cancel", "POST", body={
                    "step": 0, "viewer": 0, "level": "fast", "request_id": "native",
                    "game_id": self.state["id"], "session_id": self.state["session_id"]})
                self.assertFalse(cancelled["cancelled"])
            finally:
                release.set()
            score = result.result(3)
        self.assertFalse(score["cached"])
        self.assertEqual(calculate_position.call_count, 1)
        cached = self.app.begin_analysis({"step": ["0"], "viewer": ["0"], "level": ["fast"]})["cached"]
        self.assertTrue(cached["cached"])
        self.assertEqual(cached["scores"], score["scores"])
        score["scores"].append(99)
        self.assertEqual(self.app.store.analysis(0, 0, level="fast")["scores"], [1.0])


class BrowserSearchTests(unittest.TestCase):
    def test_default_and_best_profiles_use_twelve_worlds_and_keep_individual_depths(self):
        best = json.loads((ROOT / 'config/ai_params_best.json').read_text(encoding='utf-8'))
        for name, profiles in (('default', player_params()), ('best', player_params(best))):
            for seat, profile in enumerate(profiles):
                for level, depth in (('fast', 1), ('standard', 2), ('strong', 3), ('extreme', 4)):
                    with self.subTest(profile=name, seat=seat, level=level):
                        self.assertEqual(ai.level_settings(level, profile),
                                         dict(depth=depth, worlds=12, beam=None, roots=None, seconds=None))

    def test_native_many_world_scheduling_keeps_small_two_ply_searches_serial(self):
        from gemulator.ai.runtime import process_candidate
        view = dict(phase='action', final_round=False)
        for depth, worlds, roots, expected in ((1, 12, 200, False), (2, 12, 30, False),
                                              (2, 12, 64, True), (3, 12, 25, True), (3, 12, 2, True),
                                              (3, 3, 25, False), (3, 3, 100, True), (4, 12, 2, True)):
            with self.subTest(depth=depth, worlds=worlds, roots=roots):
                self.assertEqual(process_candidate(depth, worlds, roots, view), expected)
                self.assertFalse(process_candidate(depth, worlds, roots, dict(view, final_round=True)))
                self.assertFalse(process_candidate(depth, worlds, roots, dict(view, phase='return_tokens')))
        full_reply = dict(view, current_player=0, players=[dict(tokens=dict(blue=2)), dict(tokens=dict(gold=1, red=7))])
        self.assertTrue(process_candidate(2, 12, 24, full_reply))
        self.assertFalse(process_candidate(2, 12, 2, full_reply))

    def test_native_worker_budget_matches_browser_rounding_and_allows_overrides(self):
        from gemulator.ai import native
        with patch.dict(os.environ,{},clear=True):
            for logical,expected in ((None,1),(1,1),(2,2),(3,3),(4,3),(6,5),(8,6),(12,9),(16,12),(32,24)):
                with patch.object(native.os,'cpu_count',return_value=logical):
                    self.assertEqual(native.worker_limit(),expected)
                    self.assertEqual(native.available(),expected>=2)
            with patch.object(native.os,'cpu_count',return_value=16):
                for configured,expected in (('1',1),('2',2),('12',12),('24',16),('-2',0),('invalid',0)):
                    os.environ['gemulator_ai_workers']=configured
                    self.assertEqual(native.worker_limit(),expected)
                    self.assertEqual(native.available(),expected>=2)

    def test_many_world_native_decisions_preserve_exact_winners(self):
        for actor in (0, 1):
            game = new_game(seed=42)
            game['current_player'] = actor
            view = snapshot(game,actor)
            worlds = [ai.sample_position(view,random.Random(seed)) for seed in range(6)]
            moves = [dict(action='take',player_id=actor,tokens={color:2})
                     for color in ('white','blue','green','red','black')]
            moves += [dict(action='reserve',player_id=actor,level=level) for level in (1,2,3)]
            search = ai.Search(actor,dict(ai.LEVELS['standard'],worlds=6),None)
            expected = [search.root_value(worlds,[search.transition(w,m) for w in worlds],2) for m in moves]
            search.root_pruning = True
            with patch.dict(os.environ,{'gemulator_ai_workers':'3'}):
                result = parallel_search.run_worlds(worlds,moves,search,2)
            self.assertEqual(result['workers'],3)
            actual = result['root_values']
            flags = result['root_exact']
            self.assertAlmostEqual(max(v for v,exact in zip(actual,flags) if exact),max(expected),places=8)
            for value,exact,wanted in zip(actual,flags,expected):
                if exact:
                    self.assertAlmostEqual(value,wanted,places=8)
                else:
                    self.assertLess(value,max(expected))

    def test_native_four_ply_scout_matches_exact_world_scores_for_both_seats(self):
        from tests.scenarios import narrow_search_position
        for actor in (0, 1):
            game = narrow_search_position(actor)
            for color in ('white', 'blue', 'green', 'red', 'black'):
                bank = 4 if color in ('blue', 'green') else 0
                game['bank'][color] = bank
                for player in game['players']:
                    player['tokens'][color] = (4 - bank) // 2
            for player in game['players']:
                player['tokens']['gold'] = 1
            game['bank']['gold'] = 3
            view = snapshot(game, actor)
            worlds = [ai.sample_position(view, random.Random(seed)) for seed in range(6)]
            moves = [dict(action='take', player_id=actor, tokens=tokens)
                     for tokens in ({'blue': 1, 'green': 1}, {'blue': 2}, {'green': 2})]
            settings = dict(ai.LEVELS['extreme'], worlds=6)
            reference = ai.Search(actor, settings, None)
            expected = [reference.root_value(worlds, [reference.transition(world, move) for world in worlds], 4)
                        for move in moves]
            search = ai.Search(actor, settings, None)
            search.root_pruning = True
            with patch.dict(os.environ, {'gemulator_ai_workers': '2'}):
                result = parallel_search.run_worlds(worlds, moves, search, 4)
            self.assertGreater(result['counters']['root_scouts'], 0)
            self.assertAlmostEqual(max(value for value, exact in zip(result['root_values'], result['root_exact']) if exact),
                                   max(expected), places=8)
            for value, exact, wanted in zip(result['root_values'], result['root_exact'], expected):
                if exact:
                    self.assertAlmostEqual(value, wanted, places=8)
                else:
                    self.assertLess(wanted, max(expected))
            with patch.dict(os.environ, {'gemulator_ai_workers': '1'}):
                policy = dict(levels=dict(extreme=dict(worlds=6)))
                decision = ai.choose_action(view, 'extreme', params=policy)
                analysis = ai.analyze_position(view, 'extreme', params=policy)
            self.assertGreater(decision.stats.get('root_scouts', 0), 0)
            self.assertEqual(analysis['recommendation']['action'], decision.action)
            self.assertEqual(analysis['recommendation']['score'], decision.stats['value'])

    def test_native_and_browser_jobs_preserve_duplicate_commands_and_policy_scores(self):
        policy = normalize_params({"gold_value": 1.75})
        for actor in (0, 1):
            game = new_game(seed=42)
            game["current_player"] = actor
            view = snapshot(game, actor)
            worlds = [ai.sample_position(view, random.Random(seed)) for seed in (3, 5, 7)]
            moves = [{"action": "take", "player_id": actor, "tokens": {color: 2}}
                     for color in ("white", "white", "blue")]
            search = ai.Search(actor, ai.LEVELS["standard"], None, params=policy)
            children = [[search.transition(world, move) for move in moves] for world in worlds]
            keys = [[(ai.public_position_key(child), search.transition_cost(world, child))
                     for child in row] for world, row in zip(worlds, children)]
            expected = [[search.minimax(child, 1) - search.transition_cost(world, child)
                         for child in row] for world, row in zip(worlds, children)]
            with patch.dict(os.environ, {"gemulator_ai_workers": "3"}):
                native = parallel_search.run_worlds(worlds, moves, search, 2, root_keys=keys)
            self.assertEqual(native["values"], expected)
            self.assertEqual(native["tasks"], 6)
            self.assertEqual(native["merged_roots"], 3)
            parallel_browser.configure(6)
            try:
                with self.assertRaises(parallel_browser.DeferredSearch) as deferred:
                    parallel_browser.run_worlds(worlds, moves, search, 2, root_keys=keys)
                packet = deferred.exception.request
                worker = parallel_browser.RootWorker()
                worker.handle(json.dumps({"op": "begin", "payload": packet}))
                records = json.loads(worker.handle(json.dumps({"op": "batch", "tasks": packet["tasks"]})))["records"]
                scores = {(world, move): value for world, move, value in records}
                values = [[scores[world, source] for source in aliases] for world, aliases in enumerate(packet["aliases"])]
                summary = json.loads(worker.handle(json.dumps({"op": "finish"})))
                parallel_browser.complete(dict(native, values=values, counters=summary["counters"],
                                               worker_params_ids=[summary["params_id"]]))
                browser = parallel_browser.run_worlds(worlds, moves, search, 2, root_keys=keys)
            finally:
                parallel_browser.configure()
            self.assertEqual(browser["values"], expected)
            self.assertEqual(browser["worker_params_ids"], native["worker_params_ids"])

    def evaluate(self, actor, incomplete=False):
        game = new_game(seed=42)
        game["current_player"] = actor
        view = snapshot(game, actor)
        policy = {"gold_value": 1.75}
        expected = ai.analyze_position(view, "standard", params=policy)
        parallel_browser.configure(6)
        try:
            with micro_runtime(), \
                    patch.object(parallel_search, "IS_MICROPYTHON", True), \
                    patch.object(ai, "sample_position", wraps=ai.sample_position) as sampled:
                with self.assertRaises(parallel_browser.DeferredSearch) as deferred:
                    ai.analyze_position(view, "standard", params=policy)
                payload = deferred.exception.request
                decoded = parallel_browser.unpack_request(payload)
                self.assertEqual(decoded["moves"], [parallel_browser.unpack_move(row) for row in payload["moves"]])
                worker = parallel_browser.RootWorker()
                worker.handle(json.dumps({"op": "begin", "payload": payload}))
                result = json.loads(worker.handle(json.dumps({"op": "batch", "tasks": payload["tasks"]})))
                summary = json.loads(worker.handle(json.dumps({"op": "finish"})))
                values = [[None] * len(payload["moves"]) for _ in payload["worlds"]]
                for record in result["records"]:
                    values[record[0]][record[1]] = record[2]
                for world, mapping in enumerate(payload["aliases"]):
                    for move, source in enumerate(mapping):
                        values[world][move] = values[world][source]
                answer = {"values": values, "counters": summary["counters"], "workers": 2,
                          "tasks": len(payload["tasks"]), "merged_roots": 0, "cpu_ms": 0,
                          "worker_params_ids": [summary["params_id"]], "worker_tasks": [len(payload["tasks"])]}
                if incomplete:
                    answer["values"][0][0] = None
                parallel_browser.complete(answer)
                parallel_browser.rewind()
                actual = ai.analyze_position(view, "standard", params=policy)
                self.assertEqual(actual["stats"]["search_preparations"], 1)
                self.assertEqual(actual["stats"]["search_resumes"], 1)
                self.assertEqual(sampled.call_count, len(payload["worlds"]))
        finally:
            parallel_browser.configure()
        for field in ("actions", "recommendation", "cards", "decks", "take_options"):
            self.assertEqual(actual[field], expected[field], field)
        return actual

    def test_browser_root_batches_preserve_every_score_and_policy_for_both_seats(self):
        for actor in (0, 1):
            with self.subTest(actor=actor):
                actual = self.evaluate(actor)
                self.assertEqual(actual["stats"]["parallel_workers"], 2)

    def test_incomplete_browser_batch_falls_back_to_complete_serial_scores(self):
        actual = self.evaluate(0, incomplete=True)
        self.assertTrue(actual["stats"]["parallel_fallback"])

    def test_compact_packet_preserves_private_decks_history_and_atomic_commands(self):
        game = mixed_reservation_position()
        actor = game["current_player"]
        view = snapshot(game, actor)
        worlds = [ai.sample_position(view, random.Random(seed)) for seed in (3, 5, 7)]
        moves = [{"action": "take", "player_id": actor, "tokens": {"white": 1, "blue": 0}, "return_tokens": {"gold": 1}},
                 {"action": "buy", "card_id": "c001", "payment": {"gold": 1, "red": 0}},
                 {"action": "reserve", "level": 2, "return_tokens": {"gold": 1},
                  "followups": [{"action": "choose_noble", "noble_id": "n01"}]},
                 {"action": "reserve", "card_id": "c002"}, {"action": "return_tokens", "tokens": {}},
                 {"action": "pass"}]
        raw = {"worlds": worlds, "moves": moves, "recent": [(actor, ai.public_position_key(worlds[0]))]}
        packet = parallel_browser.pack_request(raw)
        restored = parallel_browser.unpack_request(json.loads(json.dumps(packet)))
        for field in ("worlds", "moves", "recent"):
            self.assertEqual(restored[field], raw[field], field)
        self.assertLess(len(json.dumps(packet)), len(json.dumps(raw)))

    def test_worker_cache_requires_matching_decks_policy_and_repetition_history(self):
        view = snapshot(new_game(seed=42), 0)
        worlds = [ai.sample_position(view, random.Random(seed)) for seed in (3, 5)]
        policy = normalize_params({"gold_value": 1.75})
        search = ai.Search(0, ai.LEVELS["standard"], None, params=policy)
        packet = parallel_browser.pack_request({"worlds": worlds, "moves": search.candidates(worlds[0])[:2],
            "root": 0, "depth": 2, "settings": search.settings, "params": policy.to_dict(),
            "params_id": policy.fingerprint, "recent": [], "large_search": False})
        worker = parallel_browser.RootWorker()

        def run(value):
            begin = json.loads(worker.handle(json.dumps({"op": "begin", "payload": value})))
            result = json.loads(worker.handle(json.dumps({"op": "batch", "tasks": [[0, 0], [1, 1]]})))
            summary = json.loads(worker.handle(json.dumps({"op": "finish"})))
            return begin, result, summary

        first = run(packet)
        cached_packet = dict(packet)
        cached_packet.pop("params")
        second = run(cached_packet)
        self.assertTrue(second[0]["cache_reused"])
        self.assertEqual(second[1], first[1])
        self.assertEqual(second[2]["root_score_hits"], 2)
        changed = deepcopy(packet)
        deck = changed["worlds"][0][0][0]
        deck[-1], deck[-2] = deck[-2], deck[-1]
        self.assertFalse(run(changed)[0]["cache_reused"])
        changed = deepcopy(packet)
        changed["recent"] = parallel_browser.pack_request(dict(worlds=worlds, moves=[], recent=[(0, ai.public_position_key(worlds[0]))]))["recent"]
        self.assertFalse(run(changed)[0]["cache_reused"])
        changed = deepcopy(packet)
        policy = normalize_params({"gold_value": 2.0})
        changed.update(params=policy.to_dict(), params_id=policy.fingerprint)
        self.assertFalse(run(changed)[0]["cache_reused"])

    def test_later_position_can_resume_after_an_earlier_result_was_cached(self):
        view = snapshot(new_game(seed=42), 0)
        worlds = [ai.sample_position(view, random.Random(seed)) for seed in (3, 5)]
        first = ai.Search(0, ai.LEVELS["standard"], None)
        second = ai.Search(1, ai.LEVELS["standard"], None)
        moves = first.candidates(worlds[0])[:2]
        parallel_browser.configure(6)
        try:
            for index, search in enumerate((first, second)):
                with self.assertRaises(parallel_browser.DeferredSearch):
                    parallel_browser.run_worlds(worlds, moves, search, 2)
                parallel_browser.complete({"values": [[index+1.0]*2 for _ in worlds],
                                           "worker_params_ids": [search.params.fingerprint]})
            parallel_browser.rewind()
            result = parallel_browser.run_worlds(worlds, moves, second, 2)
            self.assertEqual(result["values"], [[2.0, 2.0], [2.0, 2.0]])
        finally:
            parallel_browser.configure()

    def test_grouped_decisions_preserve_exact_winner_and_later_review_scores(self):
        for actor in (0, 1):
            game = new_game(seed=42)
            game["current_player"] = actor
            view = snapshot(game, actor)
            expected = ai.choose_action(view, "standard")
            review = ai.analyze_position(view, "standard")
            parallel_browser.configure(6)
            try:
                with micro_runtime(), \
                        patch.object(parallel_search, "IS_MICROPYTHON", True):
                    with self.assertRaises(parallel_browser.DeferredSearch) as deferred:
                        ai.choose_action(view, "standard")
                    packet = deferred.exception.request
                    self.assertTrue(packet["root_pruning"])
                    worker = parallel_browser.RootWorker()
                    worker.handle(json.dumps({"op": "begin", "payload": packet}))
                    values, exact, best = [], [], None
                    for index, row in enumerate(packet["moves"]):
                        record = json.loads(worker.handle(json.dumps({"op": "roots", "best": best,
                                                "tasks": [[index, row]]})))["records"][0]
                        values.append(record[1])
                        exact.append(record[2])
                        if record[2]:
                            best = record[1] if best is None else max(best, record[1])
                    counts = json.loads(worker.handle(json.dumps({"op": "finish"})))["counters"]
                    self.assertGreater(counts["root_cutoffs"], 0)
                    parallel_browser.complete({"root_values": values, "root_exact": exact, "counters": counts,
                        "workers": 2, "tasks": len(values), "merged_roots": 0, "cpu_ms": 0,
                        "worker_params_ids": [packet["params_id"]], "worker_tasks": [len(values)]})
                    parallel_browser.rewind()
                    actual = ai.choose_action(view, "standard")
                    self.assertEqual(actual.action, expected.action)
                    self.assertEqual(actual.stats["value"], expected.stats["value"])
                    # Reusing decision bounds must still produce exact scores
                    # when the same worker is subsequently used for a review.
                    worker.handle(json.dumps({"op": "begin", "payload": packet}))
                    all_scores = json.loads(worker.handle(json.dumps({"op": "batch", "tasks": packet["tasks"]})))["records"]
                    decoded = parallel_browser.unpack_request(packet)
                    search = ai.Search(actor, ai.level_settings("standard"), None)
                    search.configure_workload(len(decoded["moves"]), decoded["worlds"][0])
                    for world, index, score in all_scores:
                        child = search.transition(decoded["worlds"][world], decoded["moves"][index])
                        expected_score = search.minimax(child, 1) - search.transition_cost(decoded["worlds"][world], child)
                        self.assertAlmostEqual(score, expected_score, places=8)
                    self.assertEqual(actual.stats["value"], review["recommendation"]["score"])
            finally:
                parallel_browser.configure()

    def test_suspended_roots_keep_windows_iterators_and_exact_search_counters(self):
        from tests.scenarios import narrow_search_position
        for actor in (0, 1):
            for depth in (2, 4):
                game = new_game(seed=42) if depth == 2 else narrow_search_position(actor)
                game["current_player"] = actor
                if depth == 4:
                    for color in ('white', 'blue', 'green', 'red', 'black'):
                        bank = 4 if color in ('blue', 'green') else 0
                        game['bank'][color] = bank
                        for player in game['players']:
                            player['tokens'][color] = (4 - bank) // 2
                    for player in game['players']:
                        player['tokens']['gold'] = 1
                    game['bank']['gold'] = 3
                view = snapshot(game, actor)
                settings = ai.level_settings("standard" if depth == 2 else "extreme")
                seeds = (3, 5, 7) if depth == 2 else (3, 5, 7, 11, 13, 17)
                worlds = [ai.sample_position(view, random.Random(seed)) for seed in seeds]
                search = ai.Search(actor, settings, None)
                packet = parallel_browser.pack_request({"worlds": worlds, "moves": search.candidates(worlds[0])[:4],
                    "root": actor, "depth": depth, "settings": settings, "params": search.params.to_dict(),
                    "params_id": search.params.fingerprint, "recent": [], "large_search": False})
                synchronous = parallel_browser.RootWorker()
                resumed = parallel_browser.RootWorker(slice_steps=2)
                for worker in (synchronous, resumed):
                    worker.handle(json.dumps({"op": "begin", "payload": packet}))
                best, slices = None, 0
                for index, move in enumerate(packet["moves"]):
                    message = {"op": "roots", "best": best, "tasks": [[index, move]]}
                    expected = json.loads(synchronous.handle(json.dumps(message)))
                    actual = resumed.handle(json.dumps(dict(message, cooperative=True)))
                    while actual is None:
                        previous_nodes = resumed.search.nodes
                        actual = resumed.handle('{"op":"resume"}')
                        self.assertGreaterEqual(resumed.search.nodes, previous_nodes)
                        slices += 1
                    self.assertEqual(json.loads(actual), expected)
                    value, exact = expected["records"][0][1:]
                    if exact:
                        best = value if best is None else max(best, value)
                self.assertGreater(slices, 0)
                expected = json.loads(synchronous.handle('{"op":"finish"}'))
                actual = json.loads(resumed.handle('{"op":"finish"}'))
                self.assertEqual(actual["counters"], expected["counters"])
                self.assertEqual(actual["root_score_hits"], expected["root_score_hits"])
                if depth == 4:
                    self.assertGreater(actual['counters']['root_scouts'], 0)

    def test_suspended_review_batches_reuse_only_completed_exact_results(self):
        view = snapshot(new_game(seed=42), 0)
        worlds = [ai.sample_position(view, random.Random(seed)) for seed in (3, 5)]
        search = ai.Search(0, ai.level_settings("standard"), None)
        packet = parallel_browser.pack_request({"worlds": worlds, "moves": search.candidates(worlds[0])[:2],
            "root": 0, "depth": 2, "settings": search.settings, "params": search.params.to_dict(),
            "params_id": search.params.fingerprint, "recent": [], "large_search": False})
        begin = json.dumps({"op": "begin", "payload": packet})
        tasks = {"op": "batch", "tasks": [[0, 0], [1, 1]]}
        reference, worker = parallel_browser.RootWorker(), parallel_browser.RootWorker(slice_steps=1)
        reference.handle(begin)
        worker.handle(begin)
        expected = json.loads(reference.handle(json.dumps(tasks)))
        actual = worker.handle(json.dumps(dict(tasks, cooperative=True)))
        self.assertIsNone(actual)
        with self.assertRaises(parallel_browser.WorkerError):
            worker.handle(begin)
        with self.assertRaises(parallel_browser.WorkerError):
            worker.handle('{"op":"finish"}')
        while actual is None:
            actual = worker.handle('{"op":"resume"}')
        self.assertEqual(json.loads(actual), expected)
        self.assertTrue(json.loads(worker.handle(begin))["cache_reused"])
        self.assertEqual(json.loads(worker.handle(json.dumps(dict(tasks, cooperative=True)))), expected)
        summary = json.loads(worker.handle('{"op":"finish"}'))
        self.assertEqual(summary["root_score_hits"], 2)
        self.assertEqual(summary["counters"]["nodes"], 0)

    def test_unproven_root_cannot_win_or_enter_an_exact_review(self):
        view = snapshot(new_game(seed=42), 0)
        worlds = [ai.sample_position(view, random.Random(3))]
        for pruning, values, exact in ((True, [2.0, 3.0], [True, False]),
                                       (True, [2.0, 2.0], [True, False]),
                                       (False, [2.0, 1.0], [True, False])):
            search = ai.Search(0, ai.level_settings("standard"), None)
            search.root_pruning = pruning
            moves = search.candidates(worlds[0])[:2]
            parallel_browser.configure(6)
            try:
                with self.assertRaises(parallel_browser.DeferredSearch):
                    parallel_browser.run_worlds(worlds, moves, search, 2)
                parallel_browser.complete({"root_values": values, "root_exact": exact,
                                          "worker_params_ids": [search.params.fingerprint]})
                with self.assertRaises(parallel_browser.WorkerError):
                    parallel_browser.run_worlds(worlds, moves, search, 2)
            finally:
                parallel_browser.configure()

    def test_simulated_children_do_not_inherit_cached_micro_keys(self):
        from tests.scenarios import crowded_game
        game = crowded_game(0)
        with micro_runtime():
            old = ai._search_key(game)
            self.assertIs(ai._search_key(game), old)
            saved = deepcopy(game)
            resources = ai._resource_copy(game)
            resources["players"][0]["tokens"]["white"] -= 1
            resources["bank"]["white"] += 1
            self.assertNotEqual(ai._position_key(resources), saved["_ai_keys"][0])
            search = ai.Search(0, ai.level_settings("standard"), None)
            moves = search.candidates(game)
            for kind in ("take", "buy", "reserve"):
                move = next(move for move in moves if move["action"] == kind)
                child = search.transition(game, move)
                key = ai._search_key(child)
                self.assertIs(ai._search_key(child), key)
                self.assertIsNot(child["_ai_keys"], game["_ai_keys"])
                self.assertEqual(micro.cache_key_value(key), keys.search_key(child))
            self.assertEqual(game, saved)

    def test_shared_collection_rate_preserves_exact_player_value_with_gold(self):
        from itertools import product
        for bank in product(range(5), repeat=5):
            maximum = max((sum(row.values()) for row in ai.legal_takes(dict(zip(ai.COLORS, bank)))), default=0)
            self.assertEqual(ai._collection_rate(bank), max(1, min(ai.DEFAULT_AI_PARAMS.collection_rate_cap, maximum)))
        from tests.scenarios import crowded_game
        for actor in (0, 1):
            game = crowded_game(actor, nobles=True)
            player, other = game["players"][actor], game["players"][1-actor]
            tokens = (2, 1, 2, 1, 2, 2)
            bank = (2, 3, 2, 3, 2)
            market = tuple(card for row in game["market"].values() for card in row)
            args = (ai._player_stats(player), ai._player_stats(other), market,
                    tuple(player["reserved"]), tuple(game["nobles"]), tokens, bank)
            self.assertIs(ai._eta_vector(args[0][0], tokens, bank),
                          ai._eta_vector(args[0][0], tokens, bank, ai.DEFAULT_AI_PARAMS))
            expected = ai._player_value_cached(*args)
            ai._player_value_fast_cached.cache_clear()
            ai._eta_vector.cache_clear()
            with patch.object(ai, "_collection_rate", wraps=ai._collection_rate) as rate:
                self.assertAlmostEqual(ai._player_value_fast_cached(*args), expected, places=9)
                self.assertEqual(rate.call_count, 1)

    def test_full_hand_root_exchanges_merge_before_scoring_with_same_tie_choice(self):
        from tests.scenarios import crowded_game
        for actor in (0, 1):
            view = snapshot(crowded_game(actor, nobles=False), actor)
            expected = ai.choose_action(view, "fast")
            with micro_runtime():
                actual = ai.choose_action(view, "fast")
            self.assertEqual(actual.action, expected.action)
            self.assertEqual(actual.stats["value"], expected.stats["value"])
            self.assertEqual(actual.stats["candidate_actions"], expected.stats["candidate_actions"])
            self.assertLess(actual.stats["nodes"], expected.stats["nodes"])


class RuntimePackagingTests(unittest.TestCase):
    def test_game_sources_target_python310_use_flat_fstrings_and_keep_training_isolated(self):
        sources = list(ROOT.glob("*.py"))
        for folder in ("gemulator", "static/web"):
            sources.extend((ROOT / folder).rglob("*.py"))
        sources.extend(ROOT / "scripts" / name for name in (
            "check_compat.py", "check_static.py", "vendor_runtime.py", "http_client.py"))
        for path in sources:
            with self.subTest(file=path):
                tree = ast.parse(path.read_text(encoding="utf-8-sig"), feature_version=(3, 10))
                if path == ROOT / "gemulator/ai/core.py":
                    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
                    self.assertFalse(names & {"IS_MICROPYTHON", "_micro_key", "browser_parallel_available", "sys"})
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse((node.module or "").startswith("training"))
                    elif isinstance(node, ast.Import):
                        self.assertTrue(all(not name.name.startswith("training") for name in node.names))
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                            self.assertNotIn(node.func.attr, ("format", "format_map"))
                    elif isinstance(node, ast.FormattedValue):
                        self.assertFalse(any(isinstance(part, ast.JoinedStr) for part in ast.walk(node.value)))
                        if node.format_spec is not None:
                            self.assertFalse(any(isinstance(part, ast.FormattedValue) for part in ast.walk(node.format_spec)))

    def test_static_build_is_isolated_relative_and_rejects_unrelated_output_files(self):
        for protected in (ROOT, ROOT / "static", ROOT / "static/generated", ROOT / "gemulator", ROOT / "training"):
            with self.subTest(protected=protected), self.assertRaises(ValueError):
                build(protected, ROOT / "config/ai_params_best.json")
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "site"
            params = ROOT / "config/ai_params_best.json"
            site, archive = build(output, params)
            manifest = json.loads((site / "build-manifest.json").read_text())
            compat_files = {"python/gemulator/compat/" + name for name in (
                "__init__.py", "_runtime.py", "bounded_cache.py", "micro_stdlib.py", "records.py")}
            self.assertTrue(compat_files.issubset(manifest["files"]))
            self.assertTrue({"python/gemulator/ai/" + name for name in (
                "__init__.py", "core.py", "params.py", "keys.py", "runtime.py", "micro.py", "parallel.py", "browser.py", "cooperative.py", "leaf.py")}.issubset(manifest["files"]))
            self.assertTrue(all("python/gemulator/" + name not in manifest["files"] for name in (
                "ai.py", "ai_params.py", "parallel_search.py", "parallel_browser.py", "parallel_native.py",
                "browser_api.py", "compat.py", "bounded_cache.py", "micro_stdlib.py", "records.py", "ai/reservations.py")))
            configuration = json.loads((site / "pyscript.json").read_text())
            self.assertEqual(configuration["files"]["./python/gemulator/compat/__init__.py"],
                             "./gemulator/compat/__init__.py")
            self.assertEqual(manifest["params_ids"], [p.fingerprint for p in player_params(json.loads(params.read_text(encoding="utf-8-sig")))])
            self.assertFalse(manifest["training_included"])
            self.assertFalse(any("training" in name or name == "python/gemulator/ai/native.py" for name in manifest["files"]))
            html = (site / "index.html").read_text(encoding="utf-8")
            self.assertIn('./bridge.mjs', html)
            self.assertNotIn('"/static/', html)
            with zipfile.ZipFile(archive) as bundle:
                self.assertIn("index.html", bundle.namelist())
                self.assertIn("vendor/micropython/micropython.wasm", bundle.namelist())
                self.assertEqual(set(bundle.namelist()), set(manifest["files"]) | {"build-manifest.json"})
            build(output, params)  # A reproducible rebuild remains supported.
            unrelated = site / "do-not-publish.txt"
            unrelated.write_text("user data")
            with self.assertRaisesRegex(ValueError, "unrelated file"):
                build(output, params)
            self.assertEqual(unrelated.read_text(), "user data")


if __name__ == "__main__":
    unittest.main()
