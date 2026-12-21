"""Replay and portable game records."""

import json
import random
import unittest
from copy import deepcopy
from threading import Thread
from unittest.mock import patch

from gemulator.ai import Decision, choose_action
from gemulator.api import Application
from gemulator.catalog import CARDS, COLOR_NAMES, COLORS
from gemulator.engine import new_game
from gemulator.storage import StaleStateError
from main import create_server
from tests.http_client import Client
from tests.scenarios import give_tokens


def _analysis_job(store):
    job, _, cached = store.begin_analysis(0, level="standard")
    if job is None:
        raise AssertionError(f"Expected a pending analysis job, received {cached!r}")
    return job


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(port=0, quiet=True)
        self.server.store._controllers = ["human", "human"]
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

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
        self.assertEqual(imported.restore_session(record)["log"], finished["log"])
        self.assertEqual(imported.store.replay(1)["state"]["current_player"], 1)
        middle = self.client.get("/api/replay?step=1&stage=return").json()
        self.assertEqual((middle["step"], middle["total_steps"], middle["stage"]), (1, 1, "return"))
        self.assertEqual(middle["state"]["phase"], "return_tokens")
        self.assertEqual(middle["state"]["market"], pending["market"])
        self.assertEqual(middle["state"]["players"], pending["players"])
        self.assertNotIn("return_tokens", middle["state"]["log"][1]["action"])
        self.assertEqual(imported.store.replay(1, stage="return")["state"]["market"], pending["market"])
        inline = dict(record, actions=[dict(record["actions"][0], return_tokens={"gold": 1})])
        imported.restore_session(inline)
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


class GameRecordTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(port=0, quiet=True)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}")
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

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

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
            lambda r: r.update(controllers=["human"]),
            lambda r: r.update(ai_levels=["wrong", "standard"]),
        ):
            record = deepcopy(self.record)
            change(record)
            variants.append(record)
        variants.extend((None, [], {}))
        for record in variants:
            with self.subTest(record_type=type(record).__name__):
                response = self.upload(record)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(self.server.application.export_session(), before)
                self.assertIs(store._ai_job, job)
                self.assertIs(store._analysis_job, analysis)
                self.assertFalse(analysis["event"].is_set())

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

    def test_invalid_incremental_actions_or_opening_keep_current_game(self):
        before = self.server.application.export_session()
        for change in (
            lambda r: r["actions"][0].update(tokens={"gold": 1}),
            lambda r: r["actions"][1].update(player_id=0),
            lambda r: r["actions"].append({"action": "pass"}),
            lambda r: r["initial"]["bank"].update(white=99),
            lambda r: r.update(resume={"revision": 0}),
            lambda r: r.update(resume={"ai_running": []}),
            lambda r: r.update(actions={}),
        ):
            record = self.source.request("/api/record/export")
            change(record)
            response = self.upload(record)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(self.server.application.export_session(), before)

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

    def test_fast_strength_is_preserved_and_historical_scores_are_skipped(self):
        record = deepcopy(self.record)
        decision = {"level": "fast", "simulations": 100, "score": 13.2}
        record.update(
            controllers=["ai", "human"], ai_levels=["fast", "strong"], ai_method="mcts", ai_decisions={"1": decision}
        )
        response = self.upload(record)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        self.assertEqual(state["ai_levels"], ["fast", "strong"])
        self.assertEqual(state["history_length"], 3)
        self.assertEqual(state["last_ai"], [None, None])
        saved = self.client.get("/api/record/export").json()
        self.assertEqual(saved["ai_levels"], ["fast", "strong"])
        self.assertNotIn("ai_decisions", saved)

    def test_import_rebuilds_the_board_and_ignores_invalid_legacy_ai_fields(self):
        record = deepcopy(self.record)
        record.update(ai_method="mcts", ai_decisions={"999": {"score": 2401}})
        after = self.upload(record)
        self.assertEqual(after.status_code, 200)
        self.assertEqual(after.json()["history_length"], 3)
        self.assertEqual(self.client.get("/api/record/export").json(), self.record)


if __name__ == "__main__":
    unittest.main()
