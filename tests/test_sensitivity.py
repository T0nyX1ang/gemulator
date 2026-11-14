"""Behavioral checks for parameter isolation, paired effects, and resume."""

from pathlib import Path
import tempfile
import unittest

from gemulator.ai.params import DEFAULT_AI_PARAMS, player_params
from training.sensitivity import SensitivityConfig, execute, initialize, load_run
from training.training import Gene
from training.training_common import read_json, write_json
from training.training_matches import TrainingStopped


def result(spec, winners=(0, 1), status="finished"):
    return {"match_id": spec["id"], "source_id": spec["source_id"], "seed": spec["seed"],
            "policy_ids": [p.fingerprint for p in player_params([p["params"] for p in spec["players"]])],
            "status": status, "winners": list(winners) if status == "finished" else [], "scores": [15, 15], "turns": 1}


class SyntheticBatch:
    calls, limit = [], None

    def __init__(self, run, source_id, **kwargs):
        self.directory = Path(run) / "games"
        self.directory.mkdir(exist_ok=True)

    def evaluate(self, requests):
        rows = []
        for request in requests:
            spec = request["spec"]
            path = self.directory / (spec["id"] + ".json")
            if not path.exists():
                if self.limit is not None and len(self.calls) >= self.limit:
                    raise TrainingStopped()
                self.calls.append(spec["id"])
                values = [player["params"]["gold_value"] for player in spec["players"]]
                winners = (0, 1) if values[0] == values[1] else (int(values[1] > values[0]),)
                write_json(path, result(spec, winners))
            rows.append({**read_json(path), "candidate_seat": request["candidate_seat"]})
        return rows


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.baseline = [DEFAULT_AI_PARAMS.to_dict(), DEFAULT_AI_PARAMS.to_dict()]
        SyntheticBatch.calls, SyntheticBatch.limit = [], None

    def tearDown(self):
        self.temporary.cleanup()

    def create(self, name="run", **kwargs):
        config = kwargs.pop("config", SensitivityConfig(pairs=2, jobs=1, seed=123))
        space = kwargs.pop("space", (Gene("gold_value", .4, 4), Gene("token_soft_cap", 1, 4)))
        directory = self.root / name
        manifest, plan = initialize(directory, config, self.baseline, space, **kwargs)
        return directory, manifest, plan


    def test_interruption_and_resume_keep_completed_games_seeds_and_frozen_baseline(self):
        directory, manifest, plan = self.create()
        source = directory / "manifest.json"
        before = source.read_bytes()
        SyntheticBatch.limit = 3
        state = execute(directory, batch_factory=SyntheticBatch)
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(read_json(directory / "summary.json")["completed_games"], 3)
        SyntheticBatch.limit = None
        state = execute(directory, batch_factory=SyntheticBatch)
        self.assertEqual(state["status"], "complete")
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(len(SyntheticBatch.calls), len(set(SyntheticBatch.calls)))
        self.assertEqual(len(SyntheticBatch.calls), len(plan["games"]))
        summary = read_json(directory / "summary.json")
        self.assertEqual(summary["rankings"][0]["parameter"], "gold_value")
        self.assertEqual(summary["rankings"][0]["max_abs_delta"], 1)
        calls = list(SyntheticBatch.calls)
        execute(directory, batch_factory=SyntheticBatch)
        self.assertEqual(calls, SyntheticBatch.calls)
        self.assertEqual(load_run(directory)[0]["seeds"], manifest["seeds"])


if __name__ == "__main__":
    unittest.main()
