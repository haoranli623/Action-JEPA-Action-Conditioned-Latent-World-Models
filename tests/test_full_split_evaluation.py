from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import torch

from action_jepa.evaluation import WeightedMetricAccumulator, evaluate_full_split
from action_jepa.config import load_json_config
from action_jepa.data import (LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset,
                              WindowConfig, dataset_config_from_dict, generate_dataset, make_dataloader)
from action_jepa.models import JEPA, MLPDynamics, SmallConvEncoder
from tests.test_models_and_training import make_batch


class FullSplitEvaluationTest(unittest.TestCase):
    def test_weighted_aggregation_uses_effective_target_counts(self) -> None:
        accumulator = WeightedMetricAccumulator()
        accumulator.update({"loss": 2.0}, 1)
        accumulator.update({"loss": 5.0}, 3)
        self.assertEqual(accumulator.weights["loss"], 4)
        self.assertAlmostEqual(accumulator.mean()["loss"], 4.25)
        with self.assertRaises(ValueError):
            accumulator.update({"loss": 1.0}, -1)

    def test_evaluation_consumes_more_than_one_batch_and_reports_progress(self) -> None:
        model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=3),
                     MLPDynamics(8, hidden_dim=12, seed=4))
        batches = [make_batch(batch=2, horizon=3), make_batch(batch=1, horizon=3),
                   make_batch(batch=2, horizon=3)]
        batches[1]["target_valid_mask"][:, 2] = False
        progress = []
        result = evaluate_full_split(model, batches, (1, 2, 3, 5), "cpu",
                                     include_action_sensitivity=False, progress=progress.append)
        self.assertEqual(result["num_batches"], 3)
        self.assertEqual(result["num_samples"], 5)
        self.assertEqual(len(progress), 3)
        self.assertEqual(progress[-1]["num_batches_processed"], 3)
        self.assertEqual(result["horizons"]["1"]["effective_valid_targets"], 5)
        self.assertEqual(result["horizons"]["3"]["effective_valid_targets"], 4)
        self.assertEqual(result["horizons"]["5"]["status"], "unavailable")
        self.assertEqual(result["aggregation"], "dataset_mean")
        self.assertTrue(torch.isfinite(torch.tensor(result["horizons"]["2"]["latent_mse"])))

    def test_tiny_dataset_fixture_is_evaluated_in_full(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            generation = dataset_config_from_dict(load_json_config(root / "configs/data/tiny_fixture.json"))
            generate_dataset(generation, directory)
            trajectories = ShardedTrajectoryDataset(directory, "val_normal")
            dataset = SequenceWindowDataset(trajectories, WindowConfig(2, 2))
            loader = make_dataloader(dataset, LoaderConfig(batch_size=3, num_workers=0, shuffle=False))
            model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=7),
                         MLPDynamics(8, hidden_dim=12, seed=8))
            result = evaluate_full_split(model, loader, (1, 2), "cpu", include_action_sensitivity=False)
            self.assertGreater(result["num_batches"], 1)
            self.assertEqual(result["num_samples"], len(dataset))
            self.assertEqual(result["horizons"]["2"]["effective_valid_targets"], len(dataset))


if __name__ == "__main__":
    unittest.main()
