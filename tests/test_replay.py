"""Replay storage and HTTP checks; historical reads never change the live game."""

import json
import random
import unittest
from copy import deepcopy
from threading import Thread
from unittest.mock import patch

from gemulator.ai import Decision
from gemulator.api import Application
from gemulator.catalog import CARDS, COLORS, COLOR_NAMES
from gemulator.engine import new_game
from main import create_server
from scripts.http_client import Client
from tests.scenarios import give_tokens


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
                    {"nodes": 1, "elapsed_ms": 0, "simulations": 400, "samples": 1, "value": 1},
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
        self.assertNotIn(secret["id"], json.dumps(private))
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
        self.assertFalse(store._actual_operation(0)["complete"])
        finished = self.post_action(pending, action="return_tokens", tokens={"gold": 1})
        self.assertEqual((finished["history_length"], finished["current_player"]), (1, 1))
        entry = finished["log"][1]
        self.assertEqual(entry["action"]["return_tokens"], {"gold": 1})
        self.assertTrue(entry["message"].startswith(f"预留 {card}（"))
        self.assertTrue(entry["message"].endswith("，获得黄金 ×1，归还 金币 x1"))
        operation = store._actual_operation(0)
        self.assertTrue(operation["complete"])
        self.assertEqual((operation["step"], operation["through_step"]), (1, 1))
        record = self.server.application.export_session()
        self.assertEqual([action["action"] for action in record["actions"]], ["reserve", "return_tokens"])
        imported = Application()
        self.assertEqual(imported.restore_session(record)["log"], finished["log"])
        self.assertEqual(imported.store.replay(1)["state"]["current_player"], 1)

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
        self.assertIn("对局结束", state["log"][-1]["message"])
        for step, board in enumerate(boards):
            historical = self.server.store.replay(step, 0)["state"]
            for key in ("players", "bank", "market", "deck_counts", "nobles", "phase", "turn", "final_round", "winners"):
                self.assertEqual(historical[key], board[key], (step, key))
        self.assertEqual(self.client.get("/api/state").json(), state)
        finished = self.server.store.analysis(state["history_length"], 0)
        self.assertEqual(finished["status"], "finished")
        self.assertIsNone(finished["recommendation"])


if __name__ == "__main__":
    unittest.main()
