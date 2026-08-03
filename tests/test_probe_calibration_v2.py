from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from action_jepa.probes import (coordinate_error_distribution,
    collision_risk_metrics, fit_calibrated_collision_probe, fit_calibrated_coordinate_probe,
    load_calibrated_collision_probe, load_calibrated_coordinate_probe,
    save_calibrated_collision_probe, save_calibrated_coordinate_probe)


class ProbeCalibrationV2Test(unittest.TestCase):
    def fixture(self):
        generator = torch.Generator().manual_seed(7)
        train = torch.randn(160, 6, generator=generator)
        validation = torch.randn(48, 6, generator=generator)
        transform = torch.tensor([[0.3, -0.2, 0.1, 0.0, 0.2, -0.1],
                                  [-0.1, 0.4, 0.0, 0.2, -0.3, 0.1]])
        return train, train @ transform.T, validation, validation @ transform.T

    def test_tiny_frozen_feature_calibration_is_deterministic_and_versioned(self) -> None:
        train, train_targets, validation, validation_targets = self.fixture()
        sets = {"observed_h1": (validation, validation_targets),
                "recurrent_h1": (validation + 0.01, validation_targets)}
        first = fit_calibrated_coordinate_probe(train, train_targets, sets,
            hidden_dims=(0, 16), epochs=30, learning_rate=0.01, batch_size=32, seed=3)
        second = fit_calibrated_coordinate_probe(train, train_targets, sets,
            hidden_dims=(0, 16), epochs=30, learning_rate=0.01, batch_size=32, seed=3)
        for key, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
        self.assertLess(first.selection_metric, 0.10)
        distribution = coordinate_error_distribution(first.model, validation, validation_targets)
        self.assertEqual(distribution["count"], len(validation))
        self.assertIn("p95", distribution)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coordinate-calibrated-v2.pt"
            save_calibrated_coordinate_probe(path, first, {"train_split": "train_in_distribution",
                                                            "selection_split": "val_normal"})
            loaded = load_calibrated_coordinate_probe(path)
            torch.testing.assert_close(loaded(validation), first.model(validation))

    def test_missing_calibrated_probe_has_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "required calibrated coordinate probe is absent"):
            load_calibrated_coordinate_probe(Path("does-not-exist.pt"))

    def test_recurrent_collision_calibration_is_unweighted_deterministic_and_versioned(self) -> None:
        generator = torch.Generator().manual_seed(19)
        train = torch.randn(240, 5, generator=generator)
        validation = torch.randn(80, 5, generator=generator)
        train_labels = (train[:, 0] + 0.5 * train[:, 1] > 0.8).bool()
        validation_labels = (validation[:, 0] + 0.5 * validation[:, 1] > 0.8).bool()
        sets = {"recurrent_h10": (validation, validation_labels)}
        first = fit_calibrated_collision_probe(train, train_labels, sets,
            hidden_dims=(0, 16), epochs=30, learning_rate=0.01, batch_size=48, seed=5)
        second = fit_calibrated_collision_probe(train, train_labels, sets,
            hidden_dims=(0, 16), epochs=30, learning_rate=0.01, batch_size=48, seed=5)
        for key, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
        metrics = collision_risk_metrics(first.model, validation, validation_labels)
        self.assertLess(metrics["binary_cross_entropy"], 0.30)
        self.assertAlmostEqual(metrics["positive_rate"], float(validation_labels.float().mean()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "collision-recurrent-v2_1.pt"
            save_calibrated_collision_probe(path, first, {"train_feature_source": "recurrent_predicted"})
            loaded = load_calibrated_collision_probe(path)
            torch.testing.assert_close(loaded(validation), first.model(validation))


if __name__ == "__main__":
    unittest.main()
