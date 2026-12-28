"""HTTP API and desktop server startup."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import main
from gemulator.ai import Decision
from gemulator.api import API_ERRORS, error_response
from main import create_server
from tests.http_client import HTTPTestCase


class APITests(HTTPTestCase):
    def test_state_and_static_routes(self):
        response = self.client.get("/api/state")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["current_player"], 0)
        self.assertEqual(response.json()["viewer"], 0)
        self.assertEqual(response.json()["controllers"], ["human", "ai"])
        self.assertFalse(response.json()["ai_running"])
        self.assertEqual(response.json()["bank"]["gold"], 5)
        self.assertNotIn("decks", response.json())
        for path, content_type in (
            ("/", "text/html"),
            ("/static/app.js", "text/javascript"),
            ("/static/styles.css", "text/css"),
        ):
            with self.subTest(path=path):
                result = self.client.get(path)
                self.assertEqual(result.status_code, 200)
                self.assertTrue(result.headers["content-type"].startswith(content_type))
        for path in ("/docs", "/static/api.html"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
        created = self.client.post("/api/new-game", json={"revision": response.json()["revision"]}).json()
        self.assertEqual(created["controllers"], ["human", "ai"])
        self.assertEqual(created["viewer"], 0)
        self.assertFalse(created["ai_running"])

    def test_json_shapes_and_malformed_payloads_are_rejected_without_mutation(self):
        before = self.client.get("/api/state").json()
        for raw, status in (
            (b"null", 422),
            (b"[]", 422),
            (b'"text"', 422),
            (b"{}", 422),
            (b"{bad", 400),
            (b"\xff", 400),
            (b"NaN", 400),
            (b"Infinity", 400),
            (b"", 400),
        ):
            with self.subTest(raw=raw):
                response = self.client.post("/api/actions", body=raw, headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, status)
                self.assertIn("detail", response.json())
        self.assertEqual(self.client.get("/api/state").json(), before)

    def test_empty_reservation_card_id_is_rejected_without_consuming_a_draw(self):
        before = self.client.get("/api/state").json()
        move = {"action": "reserve", "player_id": 0, "level": 1, "revision": before["revision"]}
        response = self.client.post("/api/actions", json=dict(move, card_id=""))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("detail", response.json())
        self.assertEqual(self.client.get("/api/state").json(), before)
        response = self.client.post("/api/actions", json=dict(move, card_id=None))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get("/api/record/export").json()["actions"], [{"action": "reserve", "level": 1}])

    def test_http_and_worker_requests_share_routes_validation_and_errors(self):
        cases = [
            ("GET", path, 200)
            for path in ("/api/state?viewer=0", "/api/state?viewer=1", "/api/replay?step=0", "/api/record/export")
        ]
        cases += [
            ("GET", path, 422)
            for path in (
                "/api/state?viewer=2",
                "/api/state?viewer=0&viewer=1",
                "/api/replay?step=",
                "/api/replay?step=1&step=2",
                "/api/replay?step=%EF%BC%90",
                "/api/replay?unknown=1",
                "/api/replay?game_id=",
                "/api/replay-analysis?level=nope",
                "/api/replay-analysis?request_id=",
            )
        ]
        cases += [("POST", path, 405) for path in ("/api/state", "/api/replay", "/api/replay-analysis", "/api/record/export")]
        cases += [
            ("GET", path, 405)
            for path in (
                "/api/actions",
                "/api/new-game",
                "/api/ai-step",
                "/api/ai-control",
                "/api/replay-analysis-cancel",
                "/api/record/import",
            )
        ]
        cases += [
            ("POST", path, 422)
            for path in (
                "/api/actions",
                "/api/new-game",
                "/api/ai-step",
                "/api/ai-control",
                "/api/replay-analysis-cancel",
                "/api/record/import",
            )
        ]
        cases += [(method, "/api/missing", 404) for method in ("GET", "POST", "DELETE")]
        cases += [("GET", "/api/replay?step=999", 400), ("GET", "/api/replay?game_id=old", 409)]
        before = self.server.store.read()
        for method, target, status in cases:
            with self.subTest(method=method, target=target):
                response = self.client.request(method, target, json={} if method == "POST" else None)
                self.assertEqual(response.status_code, status, response.text)
                url = urlsplit(target)
                try:
                    direct = self.server.application.request(url.path, method, parse_qs(url.query, keep_blank_values=True), {})
                except API_ERRORS as error:
                    actual_status, direct = error_response(error)
                    self.assertEqual(actual_status, status)
                self.assertEqual(response.json(), direct)
        # An unsupported route/method must be rejected before parsing its body.
        for path, status in (("/api/missing", 404), ("/api/state", 405)):
            self.assertEqual(
                self.client.post(path, body=b"{bad", headers={"Content-Type": "application/json"}).status_code, status
            )
        head = self.client.request("HEAD", "/api/state")
        self.assertEqual(head.status_code, 200)
        self.assertEqual(head.content, b"")
        self.assertEqual(self.server.store.read(), before)

    def create_ai_game(self, controllers):
        before = self.client.get("/api/state").json()
        response = self.client.post(
            "/api/new-game",
            json={"revision": before["revision"], "controllers": controllers, "ai_level": "standard", "seed": 42},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_human_vs_ai_works_in_both_seats_and_keeps_human_view(self):
        for human in (0, 1):
            with self.subTest(human=human):
                state = self.create_ai_game(["human" if i == human else "ai" for i in (0, 1)])
                self.assertFalse(state["ai_running"])
                self.assertFalse(state["ai_thinking"])
                self.assertEqual(state["viewer"], human)
                if human == 0:
                    state = self.client.post(
                        "/api/actions",
                        json={
                            "action": "take",
                            "tokens": {"white": 1, "blue": 1, "green": 1},
                            "player_id": 0,
                            "revision": state["revision"],
                        },
                    ).json()
                rejected = self.client.post(
                    "/api/actions",
                    json={"action": "take", "tokens": {"black": 2}, "player_id": 1 - human, "revision": state["revision"]},
                )
                self.assertEqual(rejected.status_code, 400)
                self.assertEqual(
                    self.client.post("/api/ai-step", json={"revision": state["revision"], "automatic": True}).status_code, 409
                )
                state = self.client.post("/api/ai-control", json={"revision": state["revision"], "running": True}).json()
                response = self.client.post("/api/ai-step", json={"revision": state["revision"], "automatic": True})
                self.assertEqual(response.status_code, 200)
                after = response.json()
                self.assertEqual(after["current_player"], human)
                self.assertEqual(after["viewer"], human)
                self.assertFalse(after["ai_thinking"])
                self.assertIsNotNone(after["last_ai"][1 - human])
                self.assertEqual(after["last_ai"][1 - human]["stats"]["simulations"], 800)
                self.assertGreater(after["last_ai"][1 - human]["stats"]["nodes"], 0)

    def test_live_ai_uses_aggressive_verification_by_default_and_accepts_an_override(self):
        state = self.create_ai_game(["ai", "ai"])
        application = self.server.application
        for options, expected in (({}, True), ({"ignore_defender_blind": False}, False)):
            with self.subTest(options=options):
                body = {"revision": state["revision"], **options}
                job = application.begin_ai(body)
                application.cancel_ai(job["id"])
                self.assertIs(job["ignore_defender_blind"], expected)

                action = {
                    "action": "take",
                    "tokens": {"white": 1, "blue": 1, "green": 1},
                    "player_id": state["current_player"],
                }
                decision = Decision(action, "test", {})
                with patch("gemulator.storage.choose_action", return_value=decision) as choose:
                    response = self.client.post("/api/ai-step", json=body)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIs(choose.call_args.kwargs["ignore_defender_blind"], expected)
                state = response.json()

    def test_pause_cancels_inflight_ai_and_keeps_state_readable(self):
        state = self.create_ai_game(["ai", "ai"])
        entered, release = Event(), Event()

        def delayed(*args, **kwargs):
            entered.set()
            release.wait(timeout=3)
            return Decision({"action": "take", "tokens": {"white": 2}, "player_id": 0}, "test", {"nodes": 1, "elapsed_ms": 0})

        with patch("gemulator.storage.choose_action", side_effect=delayed), ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.client.post, "/api/ai-step", json={"revision": state["revision"]})
            try:
                self.assertTrue(entered.wait(timeout=2))
                thinking = self.client.get("/api/state").json()
                self.assertTrue(thinking["ai_thinking"])
                self.assertEqual(self.client.post("/api/ai-step", json={"revision": state["revision"]}).status_code, 409)
                paused = self.client.post("/api/ai-control", json={"revision": state["revision"], "running": False}).json()
                self.assertFalse(paused["ai_thinking"])
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3).status_code, 409)
        after = self.client.get("/api/state").json()
        self.assertEqual(after["turn"], 1)
        self.assertEqual(after["bank"], state["bank"])
        self.assertFalse(after["ai_thinking"])
        self.assertEqual(after["history_length"], 0)

    def test_live_strength_change_cancels_old_search_and_preserves_autoplay(self):
        state = self.create_ai_game(["ai", "ai"])
        state = self.client.post("/api/ai-control", json={"revision": state["revision"], "running": True}).json()
        entered, release = Event(), Event()

        def delayed(*args, **kwargs):
            entered.set()
            release.wait(timeout=3)
            self.assertTrue(kwargs["cancelled"]())
            return Decision(
                {"action": "take", "tokens": {"white": 2}, "player_id": 0}, "old search", {"nodes": 1, "elapsed_ms": 0}
            )

        with patch("gemulator.storage.choose_action", side_effect=delayed), ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.client.post, "/api/ai-step", json={"revision": state["revision"], "automatic": True})
            try:
                self.assertTrue(entered.wait(timeout=2))
                changed = self.client.post(
                    "/api/ai-control",
                    json={
                        "revision": state["revision"],
                        "session_id": state["session_id"],
                        "ai_levels": ["fast", "extreme"],
                    },
                )
                self.assertEqual(changed.status_code, 200, changed.text)
                after = changed.json()
                self.assertEqual(after["ai_levels"], ["fast", "extreme"])
                self.assertTrue(after["ai_running"])
                self.assertFalse(after["ai_thinking"])
                for field in ("id", "turn", "bank", "players", "history_length"):
                    self.assertEqual(after[field], state[field])
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3).status_code, 409)
        response = self.client.post("/api/ai-step", json={"revision": after["revision"], "automatic": True})
        self.assertEqual(response.status_code, 200, response.text)
        after = response.json()
        self.assertEqual(after["last_ai"][0]["level"], "fast")
        self.assertEqual(after["last_ai"][0]["stats"]["simulations"], 400)
        self.assertEqual(after["history_length"], 1)
        job = self.server.store.begin_ai_step(after["revision"], automatic=True)
        self.assertEqual(job["level"], "extreme")

    def test_live_strength_validation_and_unchanged_settings_do_not_cancel_work(self):
        state = self.create_ai_game(["ai", "human"])
        job = self.server.store.begin_ai_step(state["revision"])
        for values in (
            {},
            {"ai_levels": None},
            {"ai_levels": ["standard"]},
            {"ai_levels": ["standard", "unknown"]},
            {"ai_levels": [True, "standard"]},
            {"ai_levels": ["standard", "strong"], "running": 1},
        ):
            with self.subTest(values=values):
                response = self.client.post("/api/ai-control", json=dict(values, revision=state["revision"]))
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIs(self.server.store._ai_job, job)
        before = self.client.get("/api/state").json()
        same = self.client.post("/api/ai-control", json={"revision": before["revision"], "ai_levels": before["ai_levels"]})
        self.assertEqual(same.json(), before)
        self.assertIs(self.server.store._ai_job, job)
        stale = self.client.post(
            "/api/ai-control", json={"revision": before["revision"] - 1, "ai_levels": ["standard", "strong"]}
        )
        self.assertEqual(stale.status_code, 409)
        self.assertIs(self.server.store._ai_job, job)


class DesktopTests(unittest.TestCase):
    def test_port_conflict_preserves_the_existing_table_and_opens_the_new_address(self):
        created = []

        def serve(*args, **kwargs):
            server = create_server(*args, **kwargs)
            server.serve_forever = Mock(side_effect=KeyboardInterrupt)
            created.append(server)
            return server

        class ImmediateTimer:
            def __init__(self, delay, callback, args):
                self.callback, self.args = callback, args

            def start(self):
                self.callback(*self.args)

            def cancel(self):
                pass

        with create_server(port=0, quiet=True) as existing:
            original = existing.store.read()
            with (
                patch.dict(os.environ, {"HOST": "0.0.0.0", "PORT": str(existing.server_port)}),
                patch.object(main, "create_server", side_effect=serve),
                patch.object(main, "Timer", ImmediateTimer),
                patch.object(main.webbrowser, "open") as browser,
                patch("builtins.print"),
            ):
                main.main([])
            self.assertEqual(len(created), 1)
            self.assertNotEqual(existing.server_port, created[0].server_port)
            browser.assert_called_once_with(f"http://127.0.0.1:{created[0].server_port}")
            self.assertEqual(existing.store.read(), original)

    def test_cli_opens_browser_by_default_and_passes_backend(self):
        for options, opened in (([], True), (["--no-browser"], False)):
            with patch.object(main, "launch") as launch:
                main.main(["--ai-backend", "numpy", *options])
                self.assertEqual(launch.call_args.kwargs["open_browser"], opened)
                self.assertEqual(launch.call_args.kwargs["backend"], "numpy")
                self.assertEqual(launch.call_args.kwargs["model_path"].name, "entity-v3.bin.gz")

    def test_missing_model_fails_before_server_start(self):
        with patch.object(main, "create_server") as create:
            with self.assertRaises(OSError):
                main.launch(model_path=Path("missing-model.json.gz"), backend="numpy")
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
