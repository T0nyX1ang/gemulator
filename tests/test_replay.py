"""Replay and portable game records."""

import json
import random
import unittest
from copy import deepcopy
from unittest.mock import patch

from gemulator.ai import Decision, choose_action
from gemulator.ai.checkmate import winning_moves
from gemulator.ai.checkmate.solver import _card_mask
from gemulator.ai.mcts.action_ids import action_indices
from gemulator.ai.runtime import _ratings, _search, analyze_position, load_model
from gemulator.ai.training.search import TrainingMCTSSearch, TrainingSearchSettings
from gemulator.api import Application, RequestError
from gemulator.catalog import CARDS, COLOR_NAMES, COLORS
from gemulator.engine import new_game, snapshot
from gemulator.rules import advance, legal_moves, public_view
from gemulator.storage import StaleStateError
from tests.http_client import HTTPTestCase
from tests.scenarios import act, assert_components, give_tokens, grant


def _analysis_job(store):
    job, _, cached = store.begin_analysis(0, level="standard")
    if job is None:
        raise AssertionError(f"Expected a pending analysis job, received {cached!r}")
    return job


class ReplayTests(HTTPTestCase):
    def setUp(self):
        super().setUp()
        self.server.store._controllers = ["human", "human"]

    def post_action(self, state, **action):
        response = self.client.post(
            "/api/actions",
            json={
                **action,
                "revision": state["revision"],
                "player_id": state["current_player"],
                "session_id": state["session_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def reservation_history(self, controllers):
        store = self.server.store
        state = store.reset(
            ["先手", "后手"], store.read()["revision"], seed=42, controllers=controllers, ai_levels=["standard", "standard"]
        )
        cards = store._game["market"]["1"][:2]
        commands = [
            {"action": "reserve", "card_id": cards[0]},
            {"action": "reserve", "level": 2},
            {"action": "reserve", "level": 3},
            {"action": "take", "tokens": {"white": 2}},
            {"action": "reserve", "card_id": cards[1]},
            {"action": "take", "tokens": {"blue": 2}},
        ]
        for command in commands:
            actor = state["current_player"]
            if controllers[actor] == "ai":
                decision = Decision(
                    {**command, "player_id": actor},
                    "fixture",
                    {"nodes": 1, "elapsed_ms": 0, "simulations": 800, "samples": 1, "value": 1},
                )
                with patch("gemulator.storage.choose_action", return_value=decision):
                    state = store.ai_step(state["revision"])
            else:
                state = self.post_action(state, **command)
        return store

    def test_default_replay_tracks_the_historical_actor_in_every_controller_mode(self):
        for controllers in (["ai", "human"], ["human", "ai"], ["ai", "ai"], ["human", "human"]):
            store = self.reservation_history(controllers)
            live = store.read()
            for step in (0, 2, 3, 4, 6):
                with self.subTest(controllers=controllers, step=step):
                    historical = store._history[step]
                    actor = historical["current_player"]
                    result = self.client.get(f"/api/replay?step={step}").json()["state"]
                    self.assertEqual(result["viewer"], actor)
                    self.assertEqual(
                        [card["id"] for card in result["players"][actor]["reserved"]], historical["players"][actor]["reserved"]
                    )
                    self.assertEqual(
                        [card["id"] for card in result["players"][1 - actor]["reserved"] if not card.get("hidden")],
                        historical["players"][1 - actor]["public_reserved"],
                    )
                    explicit = self.client.get(f"/api/replay?step={step}&viewer={1 - actor}").json()["state"]
                    self.assertEqual(explicit["viewer"], 1 - actor)
                    self.assertEqual(
                        [card["id"] for card in explicit["players"][actor]["reserved"] if not card.get("hidden")],
                        historical["players"][actor]["public_reserved"],
                    )
            self.assertEqual(store.read(), live)

    def test_each_operation_has_an_immutable_board_and_blind_cards_stay_private(self):
        initial = self.client.get("/api/state?viewer=0").json()
        first = self.post_action(initial, action="take", tokens={"white": 2})
        first_view = self.client.get("/api/state?viewer=0").json()
        live = self.post_action(first, action="reserve", level=3)
        secret = (
            live["players"][1]["reserved"][0]
            if live["viewer"] == 1
            else self.client.get("/api/state?viewer=1").json()["players"][1]["reserved"][0]
        )
        self.assertEqual(live["history_length"], 2)
        self.assertEqual([entry["step"] for entry in live["log"]], [0, 1, 2])
        for step, expected in ((0, initial), (1, first_view)):
            history = self.client.get(f"/api/replay?step={step}&viewer=0").json()
            self.assertEqual(history["total_steps"], 2)
            for key in ("id", "revision", "bank", "players", "market", "nobles", "deck_counts", "turn", "phase"):
                self.assertEqual(history["state"][key], expected[key], (step, key))
            self.assertFalse(any(history["state"]["legal_actions"].values()))
        private = self.client.get("/api/replay?step=2&viewer=0").json()
        self.assertEqual(private["state"]["players"][1]["reserved"], [{"hidden": True, "level": 3}])
        # A game or session UUID can contain the same substring as a card ID.
        self.assertNotRegex(json.dumps(private), rf"\b{secret['id']}\b")
        self.assertNotIn("decks", private["state"])
        owned = self.client.get("/api/replay?step=2&viewer=1").json()
        self.assertEqual(owned["state"]["players"][1]["reserved"][0]["id"], secret["id"])
        detached = self.server.store.replay(1, 0)
        detached["state"]["bank"]["white"] = 999
        detached["state"]["log"][1]["action"]["tokens"]["white"] = 999
        self.assertEqual(self.server.store.replay(1, 0)["state"]["bank"]["white"], 2)
        self.assertEqual(self.server.store.replay(1, 0)["state"]["log"][1]["action"]["tokens"]["white"], 2)
        self.assertEqual(self.client.get("/api/state").json(), live)

    def test_public_reservation_and_return_update_the_same_replay_step(self):
        store = self.server.store
        store._game = new_game(seed=42)
        give_tokens(store._game, 0, dict.fromkeys(COLORS, 2))
        store._start_history()
        card = store._game["market"]["1"][0]
        pending = self.post_action(store.read(), action="reserve", card_id=card)
        self.assertEqual((pending["history_length"], pending["phase"]), (1, "return_tokens"))
        operation = store._actual_operation(0)
        if operation is None:
            self.fail("The pending reservation is missing from the replay.")
        self.assertFalse(operation["complete"])
        finished = self.post_action(pending, action="return_tokens", tokens={"gold": 1})
        self.assertEqual((finished["history_length"], finished["current_player"]), (1, 1))
        entry = finished["log"][1]
        self.assertEqual(entry["action"]["return_tokens"], {"gold": 1})
        self.assertTrue(entry["message"].startswith(f"预留 {card}（"))
        self.assertTrue(entry["message"].endswith("，获得黄金 ×1，归还 金币 x1"))
        self.assertEqual(entry["parts"], [entry["message"].rsplit("，归还", 1)[0], "归还 金币 x1"])
        operation = store._actual_operation(0)
        if operation is None:
            self.fail("The completed reservation is missing from the replay.")
        self.assertTrue(operation["complete"])
        self.assertEqual((operation["step"], operation["through_step"]), (1, 1))
        record = self.server.application.export_session()
        self.assertEqual([action["action"] for action in record["actions"]], ["reserve", "return_tokens"])
        imported = Application()
        self.assertEqual(imported.restore_session(record, strict=False)["log"], finished["log"])
        self.assertEqual(imported.store.replay(1)["state"]["current_player"], 1)
        middle = self.client.get("/api/replay?step=1&stage=return").json()
        self.assertEqual((middle["step"], middle["total_steps"], middle["stage"]), (1, 1, "return"))
        self.assertEqual(middle["state"]["phase"], "return_tokens")
        self.assertEqual(middle["state"]["market"], pending["market"])
        self.assertEqual(middle["state"]["players"], pending["players"])
        self.assertNotIn("return_tokens", middle["state"]["log"][1]["action"])
        self.assertEqual(imported.store.replay(1, stage="return")["state"]["market"], pending["market"])
        inline = dict(record, actions=[dict(record["actions"][0], return_tokens={"gold": 1})])
        imported.restore_session(inline, strict=False)
        rebuilt = imported.store.replay(1, stage="return")["state"]
        self.assertEqual(rebuilt["market"], pending["market"])
        self.assertEqual(rebuilt["players"], pending["players"])

    def test_complete_game_replays_every_operation_and_reports_actual_payments(self):
        state = self.server.store.reset(["甲", "乙"], 1, seed=42, controllers=["human", "human"])
        rng = random.Random(4)
        boards = [self.server.store.read(0)]
        purchases = returns = nobles = 0
        for _ in range(600):
            if state["phase"] == "finished":
                break
            if state["phase"] == "return_tokens":
                remaining = state["tokens_to_return"]
                tokens = {}
                for color, count in state["players"][state["current_player"]]["tokens"].items():
                    tokens[color] = min(count, remaining)
                    remaining -= tokens[color]
                command = {"action": "return_tokens", "tokens": tokens}
                returns += 1
            elif state["phase"] == "choose_noble":
                command = {"action": "choose_noble", "noble_id": state["eligible_nobles"][0]}
            elif returns == 0 and state["legal_actions"]["take"]:
                command = {
                    "action": "take",
                    "tokens": max(state["legal_actions"]["take"], key=lambda tokens: sum(tokens.values())),
                }
            elif returns == 0 and state["legal_actions"]["reserve"]:
                command = {"action": "reserve", "card_id": state["legal_actions"]["reserve"][0]}
            elif state["legal_actions"]["buy"]:
                target = max(state["legal_actions"]["buy"], key=lambda card_id: (CARDS[card_id]["points"], rng.random()))
                command = {"action": "buy", "card_id": target}
                purchases += 1
            elif state["legal_actions"]["take"]:
                command = {"action": "take", "tokens": rng.choice(state["legal_actions"]["take"])}
            elif state["legal_actions"]["reserve"]:
                command = {"action": "reserve", "card_id": state["legal_actions"]["reserve"][0]}
            else:
                command = {"action": "pass"}
            previous = deepcopy(state)
            state = self.post_action(state, **command)
            if state["history_length"] == previous["history_length"]:
                boards[-1] = self.server.store.read(0)
            else:
                boards.append(self.server.store.read(0))
            entry = state["log"][-1]
            self.assertTrue(all(not line.endswith("。") for line in entry["message"].splitlines()))
            if command["action"] == "buy":
                actor = previous["current_player"]
                spent = {
                    color: count - state["players"][actor]["tokens"][color]
                    for color, count in previous["players"][actor]["tokens"].items()
                }
                self.assertEqual(entry["action"]["payment"], spent)
                for color, count in spent.items():
                    if count:
                        self.assertIn(f"{COLOR_NAMES[color]} x{count}", entry["message"])
                if not any(spent.values()):
                    self.assertIn("0 枚宝石", entry["message"])
            if "来访" in entry["message"]:
                nobles += 1
        else:
            self.fail("Seeded game did not finish")
        self.assertGreater(purchases, 0)
        self.assertGreater(returns, 0)
        self.assertGreater(nobles, 0)
        self.assertGreater(state["history_length"], 30)
        self.assertEqual(len(state["log"]), len(boards))
        self.assertNotIn("对局结束", state["log"][-1]["message"])
        winners = "、".join(state["players"][seat]["name"] for seat in state["winners"])
        self.assertEqual(state["result_message"], f"对局结束：{winners}获胜")
        for step, board in enumerate(boards):
            historical = self.server.store.replay(step, 0)["state"]
            for key in ("players", "bank", "market", "deck_counts", "nobles", "phase", "turn", "final_round", "winners"):
                self.assertEqual(historical[key], board[key], (step, key))
        self.assertEqual(self.client.get("/api/state").json(), state)
        self.assertEqual(
            self.server.store.replay(state["history_length"], 0)["state"]["result_message"], state["result_message"]
        )
        finished = self.server.store.analysis(state["history_length"], 0)
        self.assertEqual(finished["status"], "finished")
        self.assertIsNone(finished["recommendation"])


class GameRecordTests(HTTPTestCase):
    def setUp(self):
        super().setUp()
        self.source = Application()
        state = self.source.request(
            "/api/new-game", "POST", body={"revision": 1, "seed": 42, "controllers": ["human", "human"]}
        )
        market = state["market"]
        if not isinstance(market, dict):
            self.fail("The new game response must include the market.")
        for command in (
            {"action": "take", "tokens": {"white": 2}},
            {"action": "reserve", "level": 2},
            {"action": "reserve", "card_id": market["1"][0]["id"]},
        ):
            state = self.source.request(
                "/api/actions", "POST", body=dict(command, revision=state["revision"], player_id=state["current_player"])
            )
        self.record = json.loads(json.dumps(self.source.request("/api/record/export")))

    def upload(self, record, **fields):
        state = self.server.store.read()
        return self.client.post(
            "/api/record/import",
            json=dict(record=record, revision=state["revision"], session_id=state["session_id"], **fields),
        )

    def test_http_roundtrip_preserves_every_board_private_cards_and_strengths(self):
        before = self.server.store.read()
        original = deepcopy(self.record)
        response = self.upload(self.record)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        self.assertGreater(state["revision"], before["revision"])
        self.assertNotEqual(state["id"], self.source.store._game["id"])
        self.assertEqual(state["session_id"], before["session_id"])
        self.assertEqual(state["ai_levels"], self.record["ai_levels"])
        self.assertFalse(state["ai_running"])
        self.assertEqual(state["history_length"], 3)
        self.assertEqual(self.record, original)
        for step in range(4):
            for viewer in (0, 1):
                expected = self.source.request("/api/replay", query={"step": [str(step)], "viewer": [str(viewer)]})["state"]
                if not isinstance(expected, dict):
                    self.fail("The replay response must include a board.")
                actual = self.client.get(f"/api/replay?step={step}&viewer={viewer}").json()["state"]
                for key in ("bank", "market", "players", "nobles", "current_player", "phase", "log", "deck_counts"):
                    self.assertEqual(actual[key], expected[key], (step, viewer, key))
        public = self.client.get("/api/state?viewer=0").json()
        self.assertTrue(public["players"][1]["reserved"][0]["hidden"])
        saved = self.client.get("/api/record/export").json()
        third = Application()
        result = third.request("/api/record/import", "POST", body={"revision": 1, "record": saved})
        self.assertEqual(result["history_length"], 3)
        self.assertEqual(third.store._game["decks"], self.source.store._game["decks"])

    def test_integer_schema_imports_and_reexports_with_the_named_schema(self):
        response = self.upload(dict(self.record, schema=3))
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.client.get("/api/record/export").json()
        self.assertEqual(saved, dict(self.record, schema="gemulator-record-3"))

    def test_only_explicit_python_fixtures_can_start_midgame(self):
        app = Application()
        before = self.server.application.export_session()
        for change in (
            lambda b: b.update(turn=3),
            lambda b: b.update(current_player=1),
            lambda b: b["players"][1].update(turns=1),
            lambda b: b.update(idle_takes=1),
            lambda b: b.update(_pending_take={"red": 2}),
            lambda b: b.update(take_history=[[0, 0, 0]]),
            lambda b: b["decks"]["1"].append(b["market"]["1"].pop()),
            lambda b: give_tokens(b, 1, {"gold": 1}),
            lambda b: b["players"][0]["cards"].append(b["decks"]["1"].pop()),
            lambda b: b["players"][1]["reserved"].append(b["decks"]["2"].pop()),
            lambda b: b["players"][0]["nobles"].append(b["nobles"].pop()),
        ):
            saved = dict(deepcopy(self.record), actions=[], strict=False)
            change(saved["initial"])
            with self.subTest(initial=saved["initial"]):
                with self.assertRaises(RequestError):
                    app.restore_session(saved)
                response = self.upload(saved)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(
                    response.json()["detail"], "游玩记录无效：文件格式不受支持、内容不完整，或历史操作与局面不一致。"
                )
                self.assertEqual(self.server.application.export_session(), before)

        game = new_game(seed=42)
        give_tokens(game, 0, dict.fromkeys(COLORS, 2))
        saved = record(game, [{"action": "reserve", "level": 2}])
        for invalid in (False, None, 0, "false"):
            self.assertEqual(self.upload(saved, strict=invalid).status_code, 422)
        state = app.restore_session(saved, strict=False)
        self.assertEqual(state["phase"], "return_tokens")
        with self.assertRaises(RequestError):
            app.restore_session(dict(saved, actions=[{"action": "buy", "card_id": "invalid"}]), strict=False)
        self.assertEqual(app.store.read(), state)

    def test_strict_import_validates_the_opening_not_the_last_position(self):
        saved = public_pass_record()
        saved["actions"] = saved["actions"][:8] + [{"action": "reserve", "level": 1}]
        response = self.upload(saved)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["phase"], "return_tokens")
        self.assertEqual(self.server.application.export_session(resume=False)["actions"], saved["actions"])

    def test_player_names_match_from_creation_to_replay_and_export(self):
        names = ["\u3000" + "💎" * 20 + " ", "\t甲  乙\xa0"]
        expected = ["💎" * 20, "甲  乙"]
        created = self.client.post("/api/new-game", json={"revision": 1, "names": names}).json()
        for player, name in zip(self.record["initial"]["players"], names, strict=True):
            player["name"] = name
        restored = self.upload(self.record).json()
        replay = self.client.get("/api/replay?step=0").json()["state"]
        exported = self.client.get("/api/record/export").json()["initial"]
        for board in (new_game(names), created, restored, replay, exported):
            self.assertEqual([p["name"] for p in board["players"]], expected)
        self.assertEqual(replay["log"][0]["message"], f"对局开始，{expected[0]}先手。")

    def test_invalid_player_names_leave_the_table_unchanged(self):
        before = self.client.get("/api/state").json()
        for name in (None, 7, "", " \u3000", "💎" * 21, "甲\n乙", "甲\x00乙", chr(0xD800)):
            self.record["initial"]["players"][1]["name"] = name
            for path, data in (("new-game", {"names": ["甲", name]}), ("record/import", {"record": self.record})):
                with self.subTest(path=path, name=name):
                    response = self.client.post(
                        "/api/" + path,
                        body=json.dumps(dict(data, revision=before["revision"])).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/state").json(), before)

    def test_bad_record_does_not_partially_overwrite_or_cancel_work(self):
        store = self.server.store
        store.reset(["甲", "乙"], 1, controllers=["ai", "ai"], ai_level="standard")
        job = store.begin_ai_step(store.read()["revision"])
        analysis = _analysis_job(store)
        before = self.server.application.export_session()
        variants = []
        for change in (
            lambda r: r.update(schema=2),
            lambda r: r.update(schema="3"),
            lambda r: r.update(schema=3.0),
            lambda r: r.update(schema="gemulator-record-4"),
            lambda r: r["actions"][1].update(player_id=0),
            lambda r: r["initial"]["bank"].update(white=99),
            lambda r: r["actions"][0].update(tokens={"gold": 1}),
            lambda r: r["initial"].update(revision=True),
            lambda r: r["initial"].update(revision=1 << 53),
            lambda r: r.update(resume={"revision": 1 << 53}),
            lambda r: r["initial"].update(turn=1 << 32),
            lambda r: r["initial"]["players"][1].update(turns=(1 << 32) - 1),
            lambda r: r["initial"].update(idle_takes="0"),
            lambda r: r["initial"].update(idle_takes=False),
            lambda r: r["initial"].update(idle_takes=-1),
            lambda r: r["initial"].update(idle_takes=1 << 32),
            lambda r: r["initial"].update(nobles=dict.fromkeys(r["initial"]["nobles"])),
            lambda r: r["actions"].append({"action": "pass"}),
            lambda r: r.update(resume={"revision": 0}),
            lambda r: r.update(resume={"ai_running": []}),
            lambda r: r.update(actions={}),
            lambda r: r.update(controllers=["human"]),
            lambda r: r.update(ai_levels=["wrong", "standard"]),
        ):
            record = deepcopy(self.record)
            change(record)
            variants.append(record)
        for phase in ("choose_noble", "return_tokens", "finished"):
            record = deepcopy(self.record)
            record["initial"]["phase"] = phase
            record["actions"] = []
            variants.append(record)
        variants.extend((None, [], {}))
        for index, record in enumerate(variants):
            with self.subTest(case=index, record_type=type(record).__name__):
                response = self.upload(record)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(self.server.application.export_session(), before)
                self.assertIs(store._ai_job, job)
                self.assertIs(store._analysis_job, analysis)
                self.assertFalse(analysis["event"].is_set())

    def test_zero_return_is_not_a_separate_replay_stage(self):
        command = {"action": "reserve", "level": 1, "return_tokens": {"white": 0}}
        record = dict(self.record, actions=[command])
        for imported in (True, False):
            with self.subTest(imported=imported):
                app = Application()
                if imported:
                    app.restore_session(record)
                else:
                    app.request("/api/actions", "POST", body=dict(command, player_id=0, revision=1))
                self.assertNotIn("parts", app.store.read()["log"][-1])
                self.assertNotIn("return_tokens", app.export_session()["actions"][0])

    def test_browser_cancellation_only_releases_the_matching_job(self):
        query = {"step": ["0"], "level": ["fast"]}
        first = self.source.begin_analysis(query)
        self.assertTrue(self.source.cancel_analysis_job(first["id"])["cancelled"])
        replacement = self.source.begin_analysis(query)
        self.assertNotEqual(replacement["id"], first["id"])
        self.assertFalse(self.source.cancel_analysis_job(first["id"])["cancelled"])
        self.assertEqual(self.source.begin_analysis(query), {"id": replacement["id"], "follower": True})
        self.assertTrue(self.source.cancel_analysis_job(replacement["id"])["cancelled"])

    def test_browser_abort_only_releases_its_own_subscription(self):
        first = self.source.begin_analysis({"request_id": ["first"]})
        second = self.source.begin_analysis({"request_id": ["second"]})
        self.assertEqual(second, {"id": first["id"], "follower": True})
        self.assertFalse(self.source.cancel_analysis_job(first["id"], "first")["cancelled"])
        self.assertFalse(self.source.cancel_analysis_job(first["id"], "first")["cancelled"])
        self.assertTrue(self.source.cancel_analysis_job(second["id"], "second")["cancelled"])

    def test_import_invalidates_old_ai_and_analysis_results(self):
        store = self.server.store
        state = store.reset(["甲", "乙"], 1, controllers=["ai", "ai"], ai_level="standard")
        job = store.begin_ai_step(state["revision"])
        calculation = choose_action(job["view"], job["level"])
        analysis = _analysis_job(store)
        self.assertEqual(self.upload(self.record).status_code, 200)
        self.assertIsNone(store._ai_job)
        self.assertIsNone(store._analysis_job)
        self.assertTrue(analysis["event"].is_set())
        with self.assertRaises(StaleStateError):
            store.complete_ai_step(job, calculation)
        with self.assertRaises(StaleStateError):
            store.complete_analysis(analysis["id"], {"status": "ready"})

    def test_stale_upload_is_rejected_and_export_is_detached(self):
        before = self.server.application.export_session()
        for fields in ({"revision": 999}, {"session_id": "old-server"}):
            body = {"record": self.record, "revision": 1, "session_id": self.server.store.read()["session_id"]}
            body.update(fields)
            response = self.client.post("/api/record/import", json=body)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(self.server.application.export_session(), before)
        detached = self.server.application.export_session()
        detached["initial"]["bank"]["white"] = 99
        self.assertEqual(self.server.application.export_session(), before)

    def test_initial_record_and_files_over_one_mebibyte_are_supported(self):
        record = Application().export_session()
        record["note"] = "x" * (1024 * 1024)
        response = self.upload(record)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["history_length"], 0)
        self.assertEqual(self.client.get("/api/replay?step=0").status_code, 200)

    def test_strength_changes_keep_live_summaries_and_export_current_settings(self):
        source = self.source
        state = source.request(
            "/api/new-game",
            "POST",
            body={
                "revision": source.store.read()["revision"],
                "seed": 42,
                "controllers": ["ai", "ai"],
                "ai_levels": ["standard", "standard"],
            },
        )
        for _ in range(2):
            state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        recent = state["last_ai"]
        for levels in (["strong", "standard"], ["standard", "extreme"]):
            state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "ai_levels": levels})
            self.assertEqual(state["last_ai"], recent)
            if levels[0] == "strong":
                state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
                recent = state["last_ai"]
                if not isinstance(recent, list) or len(recent) != 2 or not isinstance(recent[0], dict):
                    self.fail("Expected a first-seat AI decision in the two-seat summary.")
                self.assertEqual(recent[0]["level"], "strong")
        for resume in (False, True):
            record = json.loads(json.dumps(source.export_session(resume=resume)))
            self.assertEqual(record["ai_levels"], ["standard", "extreme"])
            self.assertNotIn("ai_method", record)
            self.assertNotIn("ai_decisions", record)
            restored = Application()
            after = restored.restore_session(record)
            self.assertEqual(after["ai_levels"], state["ai_levels"])
            self.assertEqual(after["history_length"], 3)
            self.assertEqual(after["log"], state["log"])

    def test_ai_controls_between_operations_and_after_last_move_preserve_import(self):
        source = Application()
        state = source.request(
            "/api/new-game",
            "POST",
            body={"revision": 1, "seed": 42, "controllers": ["human", "ai"], "ai_levels": ["standard", "standard"]},
        )
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        state = source.request(
            "/api/actions",
            "POST",
            body={"revision": state["revision"], "player_id": 0, "action": "take", "tokens": {"white": 2}},
        )
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": True})
        state = source.request("/api/ai-step", "POST", body={"revision": state["revision"], "automatic": True})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        record = source.export_session()
        original = deepcopy(record)
        self.assertGreater(record["resume"]["revision"], record["initial"]["revision"] + len(record["actions"]))
        restored = Application()
        self.assertEqual(restored.restore_session(record), dict(state, last_ai=[None, None]))
        response = self.upload(record)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["history_length"], 2)
        self.assertEqual(self.server.store._game["bank"], source.store._game["bank"])
        self.assertEqual(self.server.store._game["players"], source.store._game["players"])
        self.assertEqual(response.json()["controllers"], state["controllers"])
        self.assertEqual(record, original)
        for step in range(3):
            expected = source.store.replay(step)["state"]
            actual = self.server.store.replay(step)["state"]
            for key in ("bank", "players", "market", "phase", "turn", "log"):
                self.assertEqual(actual[key], expected[key], (step, key))
        self.assertEqual(self.upload(self.server.application.export_session()).status_code, 200)

    def test_controls_before_first_move_can_be_restored_but_revisions_cannot_go_backwards(self):
        source = Application()
        state = source.request(
            "/api/new-game",
            "POST",
            body={"revision": 1, "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["standard", "standard"]},
        )
        source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        self.assertEqual(self.upload(source.export_session()).status_code, 200)
        self.assertEqual(self.server.store.read()["history_length"], 0)
        before = self.server.application.export_session()
        for invalid in (True, 0, 1):
            record = deepcopy(self.record)
            record["resume"] = {"revision": invalid}
            with self.subTest(revision=invalid):
                self.assertEqual(self.upload(record).status_code, 422)
                self.assertEqual(self.server.application.export_session(), before)

    def test_ai_action_survives_import_and_actual_reanalysis(self):
        source = self.source
        state = source.request(
            "/api/new-game",
            "POST",
            body={
                "revision": source.store.read()["revision"],
                "seed": 42,
                "controllers": ["ai", "ai"],
                "ai_levels": ["standard", "standard"],
            },
        )
        state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        record = source.export_session()
        self.assertEqual(self.upload(record).status_code, 200)
        result = self.client.get("/api/replay-analysis?step=0&level=standard").json()
        actual = result["actual_operation"]
        self.assertEqual(actual["status"], "scored")
        self.assertNotIn("decision", actual)
        log = state["log"]
        if not isinstance(log, list) or len(log) < 2:
            self.fail("Expected an opening and the AI's first action in the game log.")
        self.assertEqual(actual["action"], log[1]["action"])
        self.assertGreaterEqual(actual["visits"], 100)
        self.assertEqual(actual["score"], round(100 * actual["q"], 2))

    def test_portable_record_is_opening_and_actions_only_with_regenerated_messages(self):
        record = self.source.request("/api/record/export")
        opening, actions = record["initial"], record["actions"]
        if not isinstance(opening, dict) or not isinstance(actions, list):
            self.fail("A portable record must include an opening board and a list of actions.")
        self.assertEqual(record["schema"], "gemulator-record-3")
        self.assertNotIn("resume", record)
        self.assertNotIn("state", record)
        self.assertNotIn("id", opening)
        self.assertNotIn("revision", opening)
        encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(encoded.count('"decks"'), 1)
        self.assertEqual(encoded.count('"market"'), 1)
        self.assertNotIn('"message"', encoded)
        self.assertNotIn('"log"', encoded)
        self.assertEqual(len(actions), 3)
        self.assertTrue(all(not (set(action) & {"player_id", "revision", "turn", "message"}) for action in actions))
        self.assertEqual(self.upload(record).status_code, 200)
        for step in range(4):
            expected = self.source.store.replay(step)["state"]
            actual = self.server.store.replay(step)["state"]
            for key in ("bank", "players", "market", "nobles", "phase", "log"):
                self.assertEqual(actual[key], expected[key], (step, key))

    def test_incremental_autosave_preserves_live_control_and_revision(self):
        source = Application()
        state = source.request(
            "/api/new-game",
            "POST",
            body={"revision": 1, "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["standard", "standard"]},
        )
        for _ in range(2):
            state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": True})
            state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        saved = json.loads(json.dumps(source.export_session()))
        self.assertEqual(saved["schema"], "gemulator-record-3")
        self.assertNotIn("last_ai", saved["resume"])
        for schema in (saved["schema"], 3):
            restored = Application()
            self.assertEqual(restored.restore_session(dict(saved, schema=schema)), dict(state, last_ai=[None, None]))

    def test_import_preserves_strengths_and_ignores_legacy_ai_fields(self):
        expected = dict(self.record, controllers=["ai", "human"], ai_levels=["fast", "strong"])
        for decisions in ({"1": {"level": "fast", "simulations": 100, "score": 13.2}}, {"999": {"score": 2401}}):
            with self.subTest(decisions=decisions):
                response = self.upload(dict(expected, ai_method="mcts", ai_decisions=decisions))
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                self.assertEqual(state["ai_levels"], expected["ai_levels"])
                self.assertEqual(state["history_length"], 3)
                self.assertEqual(state["last_ai"], [None, None])
                self.assertEqual(self.client.get("/api/record/export").json(), expected)


def _stock(game, market, draws, nobles=("n06", "n00", "n03")):
    game["market"] = market
    game["nobles"] = list(nobles)
    used = set(sum(market.values(), []))
    for player in game["players"]:
        used.update(player["cards"] + player["reserved"])
    for level in market:
        draw = draws.get(level, [])
        game["decks"][level] = [
            c for c in CARDS if str(CARDS[c]["level"]) == level and c not in used and c not in draw
        ] + list(reversed(draw))
    assert_components(game)
    return game


def record(game, actions=(), controllers=("human", "human")):
    return {
        "schema": "gemulator-record-3",
        "initial": game,
        "actions": list(actions),
        "controllers": list(controllers),
        "ai_levels": ["fast", "fast"],
    }


def _take(*colors, returned=None):
    command = {"action": "take", "tokens": dict.fromkeys(colors, 1)}
    if returned:
        command["return_tokens"] = returned
    return command


def _reserve(cid=None, level=None, returned=False):
    command = {}
    command["action"] = "reserve"
    if cid:
        command["card_id"] = cid
    if level:
        command["level"] = level
    if returned:
        command["return_tokens"] = {"gold": 1}
    return command


def public_pass_record():
    game = _stock(
        new_game(seed=42),
        {
            "1": ["c00", "c04", "c36", "c08"],
            "2": ["c45", "c46", "c47", "c43"],
            "3": ["c70", "c71", "c75", "c76"],
        },
        {"1": ["c23"], "2": ["c44", "c41", "c42"], "3": ["c73", "c74"]},
    )
    return record(
        game,
        [
            _take("white", "blue", "red"),
            _take("white", "blue", "green"),
            _take("green", "red", "black"),
            _take("white", "blue", "black"),
            _take("blue", "green", "red"),
            _take("white", "green", "black"),
            _reserve("c70"),
            _reserve("c45"),
            _reserve("c71", returned=True),
            _reserve("c46", returned=True),
            _reserve(level=1, returned=True),
            _reserve("c47", returned=True),
            _take("red", "black", returned={"red": 1, "gold": 1}),
            _take("red", returned={"gold": 1}),
            {"action": "pass"},
        ],
    )


def duplicate_record():
    game = new_game(seed=42)
    for seat, cards in enumerate((("c80", "c85", "c89"), ("c79", "c81", "c73"))):
        for card in cards:
            grant(game, seat, card)
    for seat, card in enumerate(("c07", "c23")):
        grant(game, seat, card)
        player = game["players"][seat]
        player["reserved"].append(player["cards"].pop())
        player["public_reserved"].append(card)
    give_tokens(game, 0, {"red": 4})
    give_tokens(game, 1, {"blue": 3})
    _stock(
        game,
        {
            "1": ["c14", "c01", "c17", "c15"],
            "2": ["c51", "c67", "c69", "c59"],
            "3": ["c76", "c75", "c74", "c87"],
        },
        {},
    )
    game["turn"] = 55
    for player in game["players"]:
        player["turns"] = 27
    return record(game)


class UniformModel:
    def predict_position(self, board, actions, slots):
        del board, slots
        return (1 / len(actions),) * len(actions), (0.0, 0.0)

    def predict_batch(self, positions):
        return [self.predict_position(*position) for position in positions]


class ReserveModel(UniformModel):
    def __init__(self, move):
        self.move = move

    def predict_position(self, board, actions, slots):
        if board["turn"] == 1:
            (target,) = action_indices(board, (self.move,), slots)
            return tuple(float(action == target) for action in actions), (0.0, 0.0)
        return super().predict_position(board, actions, slots)


class ChanceTrace(TrainingMCTSSearch):
    def __init__(self, model, *, settings):
        super().__init__(model, settings=settings)
        self.events = []
        self.samples = []

    def _sample_outcome(self, branch, node, board, action, seed, observer):
        before = len(branch.outcomes)
        entry = super()._sample_outcome(branch, node, board, action, seed, observer)
        self.samples.append((branch, entry, before, branch.visits, seed, board))
        return entry

    def _simulate(self, world, seed, observer, cancelled, choices, opening, pending):
        self.samples = []
        accepted = super()._simulate(world, seed, observer, cancelled, choices, opening, pending)
        for branch, entry, before, visits, chance_seed, board in self.samples:
            if not accepted:
                # Aborted simulation never commits an expansion or visit.
                assert len(branch.outcomes) == before
                assert branch.visits == visits
            else:
                assert branch.visits == visits + 1
                assert any(entry is item for item in branch.outcomes)
            if board["turn"] == 1 and visits == 7:
                card = (
                    entry[1]["players"][0]["reserved"][-1]
                    if "level" in branch.move
                    else next(c for c in entry[1]["market"]["3"] if c not in board["market"]["3"])
                )
                self.events.append((chance_seed, card, accepted, before, len(branch.outcomes)))
        return accepted


class ReplayRegressionTests(unittest.TestCase):
    def test_card_keeps_tactical_payment_when_recorded_win_gets_more_visits(self):
        game = new_game(seed=0)
        for cid in ("c77", "c81", "c85"):
            grant(game, 0, cid)
        for cid in ("c79", "c83", "c73", "c00", "c08", "c16", "c24", "c32", "c09", "c33", "c07"):
            grant(game, 1, cid)
        game.update(current_player=1, turn=48, final_round=True)
        game["players"][0]["turns"] = 24
        game["players"][1]["turns"] = 23
        give_tokens(game, 1, {"white": 1, "blue": 1, "green": 1, "red": 2, "black": 1, "gold": 4})
        move = {"action": "buy", "player_id": 1, "card_id": "c48", "payment": {"gold": 3}}
        actual = {"step": 48, "through_step": 48, "action": move, "followups": [], "complete": True}
        report = analyze_position(snapshot(game), "fast", model=UniformModel(), actual_operation=actual)
        recommendation = report["recommendation"]
        played = report["actual_operation"]
        card = report["cards"]["c48"]
        self.assertTrue(played["forced_win"] and recommendation["forced_win"])
        self.assertGreater(played["visits"], recommendation["visits"])
        self.assertEqual(recommendation["action"]["card_id"], "c48")
        self.assertEqual(card["best_action"], "buy")
        purchase = card["alternatives"]["buy"]
        self.assertEqual(purchase["action"]["payment"]["gold"], 2)
        self.assertEqual(purchase["visits"], recommendation["visits"])

    def test_public_refill_can_refute_a_win_in_both_play_and_replay(self):
        game = new_game(seed=42)
        game["turn"] = 55
        first, second = game["players"]
        first.update(
            cards=["c79", "c81", "c24", "c25", "c26", "c27", "c00", "c01", "c02", "c03"],
            reserved=["c42"],
            public_reserved=["c42"],
            turns=27,
        )
        second.update(cards=["c77", "c89", "c28", "c29", "c16", "c17", "c18"], turns=27)
        give_tokens(game, 0, {"white": 3, "blue": 1})
        give_tokens(game, 1, {"black": 3})
        _stock(
            game,
            {
                "1": ["c10", "c11", "c12", "c13"],
                "2": ["c40", "c41", "c46", "c47"],
                "3": ["c71", "c74", "c75", "c78"],
            },
            {"3": ["c85"]},
            nobles=("n00", "n01", "n02"),
        )
        # Neither player has a blind reservation. A public refill lets the
        # second player tie on points and win on the number of cards bought.
        after = act(game, "buy", card_id="c71")
        after = act(after, "take", tokens={"white": 1, "blue": 1, "black": 1})
        after = act(after, "buy", card_id="c42")
        self.assertEqual(act(after, "buy", card_id="c85")["winners"], [1])

        app = Application()
        state = app.restore_session(record(game, controllers=("ai", "ai")), strict=False)
        model = UniformModel()
        app.store._model = model
        with patch("gemulator.ai.runtime.search_jobs", return_value=1):
            replay = app.store.analysis(0, viewer=0, level="fast")
            response = app.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        recent = response["last_ai"]
        if not isinstance(recent, list):
            self.fail("Expected AI decisions by seat")
        played = recent[0]
        tree = _search(model, "fast")
        ordinary = tree.search(snapshot(game)).decision
        # Live records include an explicit payment even when the search uses the default.
        self.assertEqual(advance(game, played["action"]), advance(game, ordinary.action))
        self.assertEqual(played["stats"]["method"], "mcts")
        self.assertEqual(played["stats"]["simulations"], tree.settings.simulations)
        self.assertEqual(played["stats"]["selected_visits"], ordinary.stats["selected_visits"])
        self.assertNotIn("checkmate_depth", played["stats"])
        self.assertEqual(replay["checkmate"]["attack"]["status"], "no_checkmate")
        self.assertEqual(replay["recommendation"]["action"], ordinary.action)
        self.assertEqual(replay["root_value"], tree.root_value())
        self.assertEqual(replay["win_rate"]["method"], "mcts")
        self.assertEqual(replay["stats"]["tactical_nodes"], 0)

    def test_public_pass_from_other_world_is_scored_without_revealing_private_cards(self):
        app = Application()
        app.restore_session(public_pass_record())
        result = app.store.analysis(14, viewer=1, level="fast")
        actual = result["actual_operation"]
        self.assertEqual(actual["status"], "scored")
        self.assertEqual(actual["action"], {"action": "pass", "player_id": 0})
        self.assertGreater(actual["visits"], 0)
        self.assertEqual(result["status"], "limited")
        self.assertIsNone(result["recommendation"])
        # It must be the shared root statistic, not a fabricated score.
        view = public_view(app.store.replay(14, viewer=1)["state"])
        tree = _search(load_model(), "fast")
        tree.search(view, root_visit_floor=(actual["action"], 50))
        self.assertFalse(any(move["action"] == "pass" for move in tree.root.moves))
        (index,) = action_indices(tree.root.board, (actual["action"],), tree.root.slots)
        self.assertEqual((actual["visits"], actual["q"]), tree.root_action_values()[index])
        self.assertEqual(_ratings(tree, set())[index]["action"], actual["action"])
        self.assertTrue(all(c not in json.dumps(result["actions"]) for c in ("c35", "c11", "c06", "c23")))

    def test_chance_expansion_is_committed_once_after_retry(self):
        game = new_game(seed=10)
        for move in (
            {"action": "reserve", "player_id": 0, "card_id": "c87"},
            {"action": "reserve", "player_id": 0, "level": 3},
        ):
            with self.subTest(move=move):
                tree = ChanceTrace(
                    ReserveModel(move),
                    settings=TrainingSearchSettings(
                        simulations=400,
                        worlds=3,
                        prior_temperature=1,
                        dirichlet_epsilon=0,
                        chance_alpha=0.35,
                        leaf_batch_size=8,
                    ),
                )
                tree.search(snapshot(game))
                if "card_id" in move:
                    self.assertIn((14142, "c78", False, 1, 1), tree.events)
                    self.assertIn((14142, "c78", True, 1, 2), tree.events)
                self.assertTrue(all(n.in_flight == 0 for n in tree._tree_nodes))
                self.assertEqual(sum(n for n, _ in tree.root_action_values().values()), 399)
                assert_components(game)

    def test_duplicate_public_reserve_rejected_and_strict_tie_not_proven(self):
        app = Application()
        good = duplicate_record()
        board = good["initial"]
        app.restore_session(good, strict=False)
        self.assertEqual(_card_mask(("c23", "c23")), _card_mask(("c23",)))
        self.assertNotIn("c07", [m.get("card_id") for m in winning_moves(snapshot(board)).values()])
        first = next(m for m in legal_moves(board) if m.get("card_id") == "c07")
        after = advance(board, first)
        reply = next(m for m in legal_moves(after) if m.get("card_id") == "c23")
        self.assertEqual(advance(after, reply)["winners"], [0, 1])
        bad = duplicate_record()
        bad["initial"]["players"][1]["public_reserved"].append("c23")
        state = app.store.read()
        with self.assertRaises(RequestError):
            app.restore_session(bad, revision=state["revision"], strict=False)
        self.assertEqual(app.store.read(), state)

    def test_legacy_missing_public_reserve_is_normalized_and_ai_completes(self):
        game = new_game(seed=42)
        game["players"][1].pop("public_reserved")
        app = Application()
        app.restore_session(record(game, controllers=("ai", "human")))
        app.store._model = UniformModel()
        before = app.store.read()
        after = app.request("/api/ai-step", "POST", body={"revision": before["revision"]})
        self.assertEqual(after["turn"], before["turn"] + 1)
        self.assertEqual(after["revision"], before["revision"] + 1)
        self.assertEqual(after["history_length"], 1)
        recent = after["last_ai"]
        if not isinstance(recent, list):
            self.fail("Expected AI decisions by seat")
        self.assertIsNotNone(recent[0]["effects"])
        exported = app.export_session()
        self.assertEqual(exported["initial"]["players"][1]["public_reserved"], [])
        other = Application()
        other.restore_session(exported)
        self.assertEqual(other.store.read()["bank"], after["bank"])

    def test_explanation_failure_does_not_commit_move_or_invalidate_cached_replay(self):
        app = Application()
        app.restore_session(record(new_game(seed=42), controllers=("ai", "human")))
        app.store._model = UniformModel()
        before = app.store.read()
        cached = app.store.analysis(0, viewer=0, level="fast")
        with (
            patch("gemulator.storage.public_effects", side_effect=RuntimeError("injected")),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            app.request("/api/ai-step", "POST", body={"revision": before["revision"]})
        self.assertEqual(app.store.read(), before)
        self.assertEqual(app.store.analysis(0, viewer=0, level="fast"), dict(cached, cached=True))
        after = app.request("/api/ai-step", "POST", body={"revision": before["revision"]})
        self.assertEqual(after["history_length"], 1)

    def test_irrelevant_card_field_normalized_for_api_and_import(self):
        game = new_game(seed=42)
        card = next(c for c in CARDS if c not in sum(game["market"].values(), []))
        move = {"action": "take", "tokens": {"white": 2}, "card_id": card, "level": 1, "payment": {"gold": 1}}
        for imported in (False, True):
            with self.subTest(imported=imported):
                app = Application()
                app.store._model = UniformModel()
                if imported:
                    app.restore_session(record(game, [move]))
                    app.store._model = UniformModel()
                else:
                    app.restore_session(record(game))
                    state = app.store.read()
                    app.request("/api/actions", "POST", body=dict(move, player_id=0, revision=state["revision"]))
                actual = app.store.analysis(0, viewer=1, level="fast")["actual_operation"]
                self.assertEqual(actual["status"], "scored")
                self.assertEqual(actual["action"], {"action": "take", "player_id": 0, "tokens": {"white": 2}})
                self.assertEqual(app.export_session()["actions"], [{"action": "take", "tokens": {"white": 2}}])


if __name__ == "__main__":
    unittest.main()
