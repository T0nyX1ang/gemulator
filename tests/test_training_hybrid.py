"""Seat-isolated SPSA screening, frozen protocols and exact interrupted resumes."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from training.training import Gene, TrainingConfig, initialize, train
from training.training_common import read_json
from training.training_matches import TrainingStopped
from tests.test_training import SyntheticBatch


class HybridTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        SyntheticBatch.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def create(self, name="run", *, space=None, **overrides):
        config = TrainingConfig(**{
            "optimizer": "hybrid_spsa", "generations": 1, "population": 8,
            "screen_pairs": (2, 4), "finalists": 1, "anchor_pairs": 4,
            "promotion_pairs": 16, "spsa_fraction": .75, "spsa_probe_pairs": 2,
            "behavior_samples": 0, "mutations": 1, "workers": 1, "seed": 42,
            **overrides,
        })
        run = self.root / name
        manifest, state = initialize(run, config, initial={"gold_value": 1.0},
                                     space=(Gene("gold_value", .4, 4),) if space is None else space)
        return run, manifest, state

    @staticmethod
    def stop_at(residue):
        class StopStage(SyntheticBatch):
            def evaluate(self, requests):
                if any(request["spec"]["seed"] % 8 == residue for request in requests):
                    raise TrainingStopped()
                return super().evaluate(requests)

        return StopStage

    def result(self, run, generation=1):
        return read_json(run / f"generations/{generation:04}/result.json")


    def test_random_only_candidates_change_exactly_their_own_seat(self):
        run, manifest, initial = self.create(population=4, spsa_fraction=0)
        stopped = train(run, batch_factory=self.stop_at(1))
        self.assertEqual(stopped["status"], "stopped")
        pools = stopped["pending"]["seat_population"]
        self.assertEqual([len(pool) for pool in pools], [2, 2])
        for seat, pool in enumerate(pools):
            self.assertEqual(len({candidate["id"] for candidate in pool}), 2)
            for candidate in pool:
                self.assertEqual(candidate["params"][1 - seat], initial["champion"]["params"][1 - seat])
                self.assertNotEqual(candidate["params"][seat], initial["champion"]["params"][seat])
        self.assertFalse(any(request["spec"]["seed"] % 8 == 5 for request in SyntheticBatch.calls))
        train(run, batch_factory=SyntheticBatch)
        for request in SyntheticBatch.calls:
            if request["spec"]["seed"] % 8 != 1:
                continue
            seat = request["candidate_seat"]
            self.assertNotEqual(request["spec"]["players"][seat]["params"], initial["champion"]["params"][seat])
            self.assertEqual(request["spec"]["players"][1 - seat]["params"], initial["champion"]["params"][1 - seat])
        self.assertEqual(manifest["config"]["population"], 4)


    def test_interruptions_resume_identical_optimizer_candidates_and_champion(self):
        control, _, _ = self.create("control")
        uninterrupted = train(control, batch_factory=SyntheticBatch)
        for residue in (5, 1, 6):
            with self.subTest(stage=residue):
                run, _, initial = self.create(f"interrupted-{residue}")
                stopped = train(run, batch_factory=self.stop_at(residue))
                self.assertEqual(stopped["status"], "stopped")
                self.assertEqual(stopped["spsa"], initial["spsa"])
                self.assertEqual(stopped["sigma"], initial["sigma"])
                self.assertEqual(stopped["pending"]["opponent_id"], initial["champion"]["id"])
                pending = deepcopy(stopped["pending"])
                start = len(SyntheticBatch.calls)
                resumed = train(run, batch_factory=SyntheticBatch)
                self.assertEqual(resumed["champion"], uninterrupted["champion"])
                self.assertEqual(resumed["spsa"], uninterrupted["spsa"])
                self.assertEqual(resumed["history"], uninterrupted["history"])
                self.assertEqual(resumed["sigma"], uninterrupted["sigma"])
                self.assertIsNone(resumed["pending"])
                self.assertEqual(self.result(run), self.result(control))
                if residue != 5:
                    self.assertIn("spsa_results", pending)
                    self.assertFalse(any(request["spec"]["seed"] % 8 == 5
                                         for request in SyntheticBatch.calls[start:]))
                before = deepcopy(resumed["spsa"])
                self.assertEqual(train(run, batch_factory=SyntheticBatch)["spsa"], before)


if __name__ == "__main__":
    unittest.main()
