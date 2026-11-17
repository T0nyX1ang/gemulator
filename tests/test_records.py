"""Portable record imports are validated and replace a live game atomically."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Thread
import unittest

from gemulator.api import Application
from gemulator.storage import GameStore, StaleStateError
from main import create_server
from scripts.http_client import Client


class GameRecordTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(port=0, quiet=True)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}")
        params = json.loads((Path(__file__).resolve().parents[1] / "config/ai_params_best.json").read_text(encoding="utf-8"))
        self.source = Application(params)
        state = self.source.request("/api/new-game", "POST", body={"revision": 1, "seed": 42,
                                    "controllers": ["human", "human"]})
        for command in ({"action": "take", "tokens": {"white": 2}},
                        {"action": "reserve", "level": 2},
                        {"action": "reserve", "card_id": state["market"]["1"][0]["id"]}):
            state = self.source.request("/api/actions", "POST", body=dict(command,
                                       revision=state["revision"], player_id=state["current_player"]))
        self.record = json.loads(json.dumps(self.source.request("/api/record/export")))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def upload(self, record, **fields):
        state = self.server.store.read()
        return self.client.post("/api/record/import", json=dict(record=record, revision=state["revision"],
                                                              session_id=state["session_id"], **fields))

    def test_http_roundtrip_preserves_every_board_private_cards_and_seat_policies(self):
        before = self.server.store.read()
        original = deepcopy(self.record)
        response = self.upload(self.record)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        self.assertGreater(state["revision"], before["revision"])
        self.assertNotEqual(state["id"], self.source.store._game["id"])
        self.assertEqual(state["session_id"], before["session_id"])
        self.assertEqual(state["ai_params"], self.record["ai_params"])
        self.assertFalse(state["ai_running"])
        self.assertEqual(state["history_length"], 3)
        self.assertEqual(self.record, original)
        for step in range(4):
            for viewer in (0, 1):
                expected = self.source.request("/api/replay", query={"step": [str(step)], "viewer": [str(viewer)]})["state"]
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

    def test_bad_record_does_not_partially_overwrite_or_cancel_work(self):
        store = self.server.store
        store.reset(["甲", "乙"], 1, controllers=["ai", "ai"], ai_level="fast")
        job = store.begin_ai_step(store.read()["revision"])
        analysis, _, _ = store.begin_analysis(0, level="fast")
        before = self.server.application.export_session()
        variants = []
        for change in (
            lambda r: r.update(schema=1),
            lambda r: r["actions"][1].update(player_id=0),
            lambda r: r["initial"]["bank"].update(white=99),
            lambda r: r["actions"][0].update(tokens={"gold": 1}),
            lambda r: r["initial"].update(revision=True),
            lambda r: r.update(controllers=["human"]),
            lambda r: r.update(ai_decisions={"999": {}}),
            lambda r: r["ai_params"][0].update(unknown_parameter=1),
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
        state = store.reset(["甲", "乙"], 1, controllers=["ai", "ai"], ai_level="fast")
        job = store.begin_ai_step(state["revision"])
        calculation = GameStore.calculate_ai_step(job)
        analysis, _, _ = store.begin_analysis(0, level="fast")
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
            body = dict(record=self.record, revision=1, session_id=self.server.store.read()["session_id"])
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

    def test_strength_changes_keep_historical_decisions_and_compact_roundtrips(self):
        source = self.source
        state = source.request("/api/new-game", "POST", body={"revision": source.store.read()["revision"],
                               "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})
        for _ in range(2):
            state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        decisions = {step: source.store._decision(step) for step in (1, 2)}
        for levels in (["standard", "strong"], ["fast", "extreme"]):
            state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "ai_levels": levels})
            for step, metadata in decisions.items():
                self.assertEqual(source.store._decision(step), metadata)
            if levels[0] == "standard":
                state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
                decisions[3] = source.store._decision(3)
                self.assertEqual(decisions[3]["level"], "standard")
        for resume in (False, True):
            record = json.loads(json.dumps(source.export_session(resume=resume)))
            self.assertEqual(record["ai_levels"], ["fast", "extreme"])
            self.assertNotIn("level", record["ai_decisions"]["1"])
            self.assertEqual(record["ai_decisions"]["2"]["level"], "fast")
            self.assertEqual(record["ai_decisions"]["3"]["level"], "standard")
            restored = Application()
            after = restored.restore_session(record)
            self.assertEqual(after["ai_levels"], state["ai_levels"])
            self.assertEqual(after["history_length"], 3)
            for step, metadata in decisions.items():
                self.assertEqual(restored.store._decision(step), metadata)

    def test_ai_controls_between_operations_and_after_last_move_preserve_import(self):
        source = Application()
        state = source.request("/api/new-game", "POST", body={"revision": 1, "seed": 42,
                               "controllers": ["human", "ai"], "ai_levels": ["fast", "fast"]})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        state = source.request("/api/actions", "POST", body={"revision": state["revision"], "player_id": 0,
                               "action": "take", "tokens": {"white": 2}})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": True})
        state = source.request("/api/ai-step", "POST", body={"revision": state["revision"], "automatic": True})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        record = source.export_session()
        original = deepcopy(record)
        self.assertGreater(record["resume"]["revision"], record["initial"]["revision"] + len(record["actions"]))
        restored = Application()
        self.assertEqual(restored.restore_session(record), state)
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
        state = source.request("/api/new-game", "POST", body={"revision": 1, "seed": 42,
                               "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})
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

    def test_ai_decision_metadata_survives_import_and_actual_reanalysis(self):
        source = self.source
        state = source.request("/api/new-game", "POST", body={"revision": source.store.read()["revision"],
                               "seed": 42, "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})
        source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        record = source.export_session()
        self.assertEqual(self.upload(record).status_code, 200)
        self.assertEqual(self.server.store._ai_decisions, record["ai_decisions"])
        result = self.client.get("/api/replay-analysis?step=0&level=fast").json()
        self.assertEqual(result["actual_operation"]["status"], "scored")
        self.assertNotIn("params_id", record["ai_decisions"][1])
        self.assertEqual(result["actual_operation"]["decision"]["params_id"], source.store._ai_params[0].fingerprint)

    def test_portable_record_is_opening_and_actions_only_with_regenerated_messages(self):
        record = self.source.request("/api/record/export")
        self.assertEqual(record["schema"], 2)
        self.assertNotIn("resume", record)
        self.assertNotIn("state", record)
        self.assertNotIn("id", record["initial"])
        self.assertNotIn("revision", record["initial"])
        encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(encoded.count('"decks"'), 1)
        self.assertEqual(encoded.count('"market"'), 1)
        self.assertNotIn('"message"', encoded)
        self.assertNotIn('"log"', encoded)
        self.assertEqual(len(record["actions"]), 3)
        self.assertTrue(all(not (set(action) & {"player_id", "revision", "turn", "message"}) for action in record["actions"]))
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
            lambda r: r.update(ai_decisions={"999": {}}),
            lambda r: r.update(resume={"revision": 0}),
            lambda r: r.update(resume={"last_ai": []}),
            lambda r: r.update(actions={}),
        ):
            record = self.source.request("/api/record/export")
            change(record)
            response = self.upload(record)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(self.server.application.export_session(), before)

    def test_incremental_autosave_preserves_live_control_revision_and_full_ai_metadata(self):
        source = Application()
        state = source.request("/api/new-game", "POST", body={"revision": 1, "seed": 42,
                               "controllers": ["ai", "ai"], "ai_levels": ["fast", "fast"]})
        for _ in range(2):
            state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": True})
            state = source.request("/api/ai-step", "POST", body={"revision": state["revision"]})
        state = source.request("/api/ai-control", "POST", body={"revision": state["revision"], "running": False})
        saved = json.loads(json.dumps(source.export_session()))
        self.assertEqual(saved["schema"], 2)
        self.assertIsInstance(saved["ai_params"], dict)
        self.assertTrue(all("params_id" not in item for item in saved["ai_decisions"].values()))
        self.assertTrue(all(item is None or "params_id" not in item["stats"] for item in saved["resume"]["last_ai"]))
        restored = Application()
        self.assertEqual(restored.restore_session(saved), state)
        self.assertEqual(restored.store._ai_decisions, source.store._ai_decisions)
        portable = source.request("/api/record/export")
        imported = Application()
        imported.request("/api/record/import", "POST", body={"revision": 1, "record": portable})
        self.assertEqual(imported.store._ai_decisions, source.store._ai_decisions)
        self.assertEqual(imported.store._last_ai[1]["stats"]["value"], state["last_ai"][1]["stats"]["value"])

    def test_decision_defaults_derive_from_each_seat_and_preserve_actual_overrides(self):
        source = self.source
        record = source.request("/api/record/export")
        default = {"level": "strong", "budget_seconds": None, "params_id": source.store._ai_params[0].fingerprint,
                   "search_scope": "all_actions", "private": False, "score": 2.25, "depth": 1,
                   "samples": 1, "elapsed_ms": 31, "root_candidates": 9, "candidate_actions": 9}
        override = dict(default, level="standard", budget_seconds=0.25, params_id="not-a-recorded-policy",
                        search_scope="candidates", private=True, candidate_actions=11)
        record["ai_decisions"] = {"1": default, "2": override}
        self.assertEqual(self.upload(record).status_code, 200)
        compact = self.server.application.request("/api/record/export")
        first = compact["ai_decisions"][1]
        self.assertEqual(set(first), {"score", "depth", "samples", "elapsed_ms", "root_candidates"})
        self.assertEqual(first["depth"], 1)  # Measured completion, rather than the configured three plies.
        self.assertEqual(first["samples"], 1)
        for step, expected in ((1, default), (2, override)):
            result = self.server.store._actual_operation(step - 1)["decision"]
            self.assertEqual(result["params_id"], source.store._ai_params[step - 1].fingerprint)
            self.assertEqual(result["candidate_actions"], expected["candidate_actions"])
            for key in expected.keys() - {"params_id", "candidate_actions"}:
                self.assertEqual(result[key], expected[key], (step, key))
        self.assertNotIn("params_id", compact["ai_decisions"][2])
        self.assertEqual(compact["ai_decisions"][2]["level"], "standard")
        self.assertEqual(compact["ai_decisions"][2]["candidate_actions"], 11)


if __name__ == "__main__":
    unittest.main()
