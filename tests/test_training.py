"""Evolution logic uses cheap synthetic outcomes; worker checks use real rules."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest

from gemulator import ai
from gemulator.ai.params import DEFAULT_AI_PARAMS
from training.training import DEFAULT_SPACE, Gene, TrainingConfig, _requests, initialize, load_run, status, train
from training.training_common import read_json
from training.training_matches import MatchBatch, TrainingStopped, game_spec, play_game


class SyntheticBatch:
    """Deterministic test arena: higher gold weight wins, equal weights draw."""
    calls = []

    def __init__(self, run, source_id, **kwargs):
        self.source_id = source_id

    def evaluate(self, requests):
        self.calls.extend(deepcopy(requests))
        games = []
        for request in requests:
            spec = request["spec"]
            values = [player["params"]["gold_value"] for player in spec["players"]]
            winners = [0, 1] if values[0] == values[1] else [int(values[1] > values[0])]
            games.append({"match_id": spec["id"], "source_id": spec["source_id"], "seed": spec["seed"],
                          "candidate_seat": request["candidate_seat"], "status": "finished", "winners": winners,
                          "scores": [round(value * 10, 8) for value in values], "turns": 1})
        return games


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        SyntheticBatch.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def config(self, **kwargs):
        return TrainingConfig(**{"generations": 2, "population": 4, "screen_pairs": (1, 2),
                                 "anchor_pairs": 2, "validation_pairs": 3, "test_pairs": 24,
                                 "mutations": 1, "workers": 1, "seed": 42, **kwargs})

    def create(self, name="run", **kwargs):
        path = self.directory / name
        initialize(path, self.config(**kwargs), space=(Gene("gold_value", 0.4, 4),))
        return path


    def test_complete_evolution_export_and_unopened_test_split(self):
        run = self.create()
        result = train(run, batch_factory=SyntheticBatch)
        manifest, _ = load_run(run)
        self.assertEqual(result["generation"], 2)
        self.assertEqual(result["status"], "complete")
        self.assertNotEqual(result["champion"]["id"], manifest["initial"]["id"])
        self.assertIsNone(result["test_model_id"])
        self.assertEqual(read_json(run / "best-params.json"), result["champion"]["params"])
        self.assertTrue(all(entry["spec"]["seed"] % 8 in (1, 2, 6) for entry in SyntheticBatch.calls))
        self.assertTrue(all([p["level"] for p in entry["spec"]["players"]] == ["standard", "standard"]
                            for entry in SyntheticBatch.calls))
        for generation in (1, 2):
            report = read_json(run / "generations" / f"{generation:04}" / "result.json")
            self.assertEqual(report["training_mode"], "self_play")
            self.assertEqual(report["opponent_level"], "standard")
            self.assertEqual(set(report["anchor"]), set(report["finalist_ids"]))
            if report["confirmation"]:
                old = report["confirmation"][report["champion_before"]]["summary"]
                new = report["confirmation"][report["champion_after"]]["summary"]
                self.assertTrue(all(a["score_rate"] >= b["score_rate"] for a, b in zip(new["seats"], old["seats"])))


    def test_interrupted_generation_resumes_the_identical_population_and_evolution(self):
        class InterruptedBatch(SyntheticBatch):
            count = 0

            def evaluate(self, requests):
                self.count += 1
                if self.count == 2:
                    raise TrainingStopped()
                return super().evaluate(requests)

        run, control = self.create("resumed"), self.create("control")
        interrupted = train(run, batch_factory=InterruptedBatch)
        self.assertEqual(interrupted["status"], "stopped")
        self.assertEqual(interrupted["generation"], 0)
        pending = interrupted["pending"]
        resumed = train(run, batch_factory=SyntheticBatch)
        uninterrupted = train(control, batch_factory=SyntheticBatch)
        self.assertEqual(read_json(run / "generations/0001/population.json"), pending)
        self.assertEqual(resumed["champion"], uninterrupted["champion"])
        self.assertEqual(resumed["history"], uninterrupted["history"])
        self.assertEqual(resumed["sigma"], uninterrupted["sigma"])


class RealTrainingMatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def spec(self, levels=("fast", "fast"), max_turns=2):
        return game_spec("test-source", 42, [{"level": level, "params": DEFAULT_AI_PARAMS} for level in levels], max_turns)

    def test_real_game_progress_cancellation_and_resume_do_not_repeat_a_turn(self):
        spec = self.spec()
        stopped = Event()

        def choose(*args, **kwargs):
            result = ai.choose_action(*args, **kwargs)
            stopped.set()
            return result

        with self.assertRaises(TrainingStopped):
            play_game(spec, self.directory, stopped.is_set, chooser=choose)
        self.assertEqual(read_json(self.directory / (spec["id"] + ".progress.json"))["turns"], 1)
        resumed = play_game(spec, self.directory)
        control = self.directory / "control"
        control.mkdir()
        normal = play_game(spec, control)
        self.assertEqual(resumed["status"], "unfinished")
        self.assertEqual(resumed["turns"], 2)
        self.assertEqual(resumed["scores"], normal["scores"])
        self.assertEqual(read_json(self.directory / (spec["id"] + ".progress.json"))["game"],
                         read_json(control / (spec["id"] + ".progress.json"))["game"])


    def test_frozen_real_workers_two_layers_vs_four_layers_and_game_cache(self):
        run = self.directory / "run"
        manifest, state = initialize(run, TrainingConfig(generations=1, population=1, screen_pairs=(1,), workers=1, max_turns=2))
        requests = _requests(manifest, state["champion"], [(manifest["reference"], "extreme")], [42])
        batch = MatchBatch(run, manifest["source_id"], workers=1)
        results = batch.evaluate(requests)
        for result, request in zip(results, requests):
            self.assertEqual(result["status"], "unfinished")
            self.assertEqual(result["turns"], 2)
            seat = request["candidate_seat"]
            self.assertEqual(result["stats"][seat]["depths"], {"2": 1})
            self.assertEqual(result["stats"][1 - seat]["depths"], {"4": 1})
        self.assertEqual(batch.evaluate(requests), results)
        self.assertEqual(status(run)["unfinished_games"], 2)

    def test_cli_initialization_and_frozen_resume_work_without_site_packages(self):
        root = Path(__file__).resolve().parents[1]
        run = self.directory / "cli"
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        initialized = subprocess.run([sys.executable, "-S", "-m", "scripts.train_ai", "init", "--run", str(run), "--workers", "1"],
                                     cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=15)
        self.assertEqual(initialized.returncode, 0, initialized.stderr)
        self.assertEqual(json.loads(initialized.stdout)["status"], "initialized")
        self.assertEqual(json.loads(initialized.stdout)["space_dimensions"], 43)
        self.assertEqual(read_json(run / "manifest.json")["space"], [vars(g) for g in DEFAULT_SPACE])
        resumed = subprocess.run([sys.executable, "-S", "-m", "scripts.train_ai", "train", "--run", str(run), "--resume", "--generations", "0"],
                                 cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=15)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(json.loads(resumed.stdout)["status"], "complete")
        self.assertEqual(json.loads(resumed.stdout)["space_dimensions"], 43)


if __name__ == "__main__":
    unittest.main()
