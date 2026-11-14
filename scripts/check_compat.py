"""Dependency-free native acceptance checks for CPython 3.10 or later."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from threading import Thread
from http.client import HTTPConnection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gemulator import engine
from gemulator.ai import core as ai, parallel as parallel_search
from gemulator.ai.params import player_params
from gemulator.compat import FrozenInstanceError
from gemulator.storage import GameStore
# ROOT was inserted first: this is the independently copied main.py.
from main import create_server


def check():
    with (ROOT / "config/ai_params_best.json").open(encoding="utf-8-sig") as stream:
        policies = player_params(json.load(stream))
    checks = []
    for operation in (lambda: setattr(policies[0], "gold_value", 1), lambda: delattr(policies[0], "gold_value")):
        try:
            operation()
        except FrozenInstanceError:
            pass
        else:
            raise AssertionError("AI policies must remain immutable")
    checks.append("policy_records_are_immutable")
    game = engine.new_game(seed=42)
    assert game["market"]["1"] == ["c008", "c002", "c018", "c016"]
    checks.append("seeded_decks_keep_original_order")
    game = engine.apply_action(game, {"action": "take", "player_id": 0, "tokens": {"white": 2}})
    game = engine.apply_action(game, {"action": "reserve", "player_id": 1, "level": 3})
    assert "id" in engine.snapshot(game, 1)["players"][1]["reserved"][0]
    assert engine.snapshot(game, 0)["players"][1]["reserved"][0] == {"hidden": True, "level": 3}
    checks.append("rules_and_blind_reservation_privacy")

    world = engine.new_game(seed=42)
    search = ai.Search(0, ai.LEVELS["extreme"], None, params=policies[0])
    moves = search.candidates(world)[:2]
    expected = [search.minimax(search.transition(world, move), 1) for move in moves]
    previous = os.environ.get("gemulator_ai_workers")
    try:
        os.environ["gemulator_ai_workers"] = "3"
        result = parallel_search.run_worlds([world] * 3, moves, search, 2, ai.__file__, engine.__file__)
    finally:
        if previous is None:
            os.environ.pop("gemulator_ai_workers", None)
        else:
            os.environ["gemulator_ai_workers"] = previous
    assert all(abs(a - b) < 1e-9 for values in result["values"] for a, b in zip(values, expected))
    checks.append("real_subprocess_worlds_match_serial_search")

    store = GameStore(ai_params=policies)
    state = store.reset(["First", "Second"], seed=42, revision=1, controllers=["ai", "ai"], ai_levels=["fast", "fast"])
    for turn in range(240):
        if state["phase"] == "finished":
            break
        state = store.ai_step(state["revision"], state["session_id"])
    assert state["phase"] == "finished" and state["winners"]
    assert state["history_length"] >= 20
    analysis = store.analysis(0, level="fast")
    assert analysis["actual_operation"]["status"] == "scored"
    assert analysis["stats"]["full_width"] and analysis["stats"]["depth"] == 1
    checks.append("complete_best_policy_selfplay_and_actual_replay_score")

    server = create_server(port=0, store=store, quiet=True)
    thread = Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    try:
        for method, path, body, status in (("GET", "/api/state", None, 200),
                                          ("GET", "/static/app.js", None, 200),
                                          ("POST", "/api/actions", b"{bad", 400)):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
                response = connection.getresponse()
                payload = response.read()
                assert response.status == status, (path, response.status, payload)
            finally:
                connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)
    checks.append("http_state_static_assets_and_invalid_json")
    assert not any(name == "training" or name.startswith("training.") for name in sys.modules)
    checks.append("no_training_imports_or_third_party_dependencies")
    trace = [{"action": entry["action"], "score": store._ai_decisions[entry["step"]]["score"]}
             for entry in store._entries[1:]]
    return {"python": sys.version, "game_root": str(ROOT), "checks": checks,
            "params_ids": [policy.fingerprint for policy in policies],
            "parallel_workers": result["workers"], "selfplay_turns": turn,
            "scores": [player["score"] for player in state["players"]], "winners": state["winners"],
            "trace_sha256": hashlib.sha256(json.dumps(trace, sort_keys=True).encode("utf-8")).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = check()
    if args.output:
        with io.open(args.output, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
