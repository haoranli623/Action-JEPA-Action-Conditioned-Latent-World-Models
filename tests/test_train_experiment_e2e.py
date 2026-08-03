from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import ShardedTrajectoryDataset, dataset_config_from_dict, fit_normalization, generate_dataset
from action_jepa.experiment import load_experiment_config, run_id
from action_jepa.models import JEPAOutput
from train_experiment import build


class TrainExperimentEndToEndTest(unittest.TestCase):
    def test_validation_artifacts_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            dataset_root = temporary / "dataset"
            generation = dataset_config_from_dict(load_json_config(ROOT / "configs/data/tiny_fixture.json"))
            generate_dataset(generation, dataset_root)
            normalization_path = dataset_root / "normalization.json"
            fit_normalization(ShardedTrajectoryDataset(dataset_root, "train_in_distribution")).save(normalization_path)

            raw = load_json_config(ROOT / "configs/experiments/cpu_smoke_mlp.json")
            raw["experiment"]["name"] = "train_experiment_regression"
            raw["data"].update({"dataset_root": str(dataset_root), "prediction_horizon": 2,
                                "allowed_horizons": [1, 2], "normalization_path": str(normalization_path)})
            raw["training"]["max_steps"] = 1
            raw["validation"]["every_steps"] = 1
            raw["checkpointing"]["output_root"] = str(temporary / "outputs")
            config_path = temporary / "experiment.json"
            config_path.write_text(json.dumps(raw))
            config = load_experiment_config(config_path)

            run_output = Path(config.checkpointing.output_root) / config.experiment.name / run_id(config)
            self.assertIsInstance(run_output, Path)
            model = build(config)
            model_output = model(torch.zeros(1, 2, 2, 32, 32), torch.zeros(1, 2, 2, 32, 32),
                                 torch.zeros(1, 2, 2), torch.ones(1, 2, dtype=torch.bool))
            self.assertIsInstance(model_output, JEPAOutput)
            self.assertIsInstance(run_output, Path)

            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(ROOT / "src")
            command = [sys.executable, str(ROOT / "scripts/train_experiment.py"), "--config", str(config_path)]
            subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)

            last = run_output / "checkpoints/last.pt"
            best = run_output / "checkpoints/best.pt"
            derived = run_output / "derived.json"
            summary_path = run_output / "run_summary.json"
            for artifact in (last, best, derived, summary_path, run_output / "COMPLETED"):
                self.assertTrue(artifact.exists(), artifact)
            self.assertGreaterEqual(derived.stat().st_mtime_ns, last.stat().st_mtime_ns)
            self.assertGreaterEqual(derived.stat().st_mtime_ns, best.stat().st_mtime_ns)

            rows = [json.loads(line) for line in (run_output / "metrics/train.jsonl").read_text().splitlines()]
            self.assertTrue(any(row.get("split") == "train" for row in rows))
            validation = [row for row in rows if row.get("split") == "validation"
                          and row.get("aggregation") == "dataset_mean"]
            self.assertTrue(validation)
            self.assertIsNotNone(validation[-1]["latent_prediction_metrics"])
            self.assertIsNotNone(validation[-1]["action_sensitivity"])
            summary = json.loads(summary_path.read_text())
            self.assertEqual(summary["status"], "complete")
            self.assertIsNotNone(summary["latent_prediction_metrics"])
            self.assertIsNotNone(summary["action_sensitivity"])

            resume = command + ["--resume", str(last), "--overwrite"]
            subprocess.run(resume, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
            resumed_summary = json.loads(summary_path.read_text())
            self.assertEqual(resumed_summary["status"], "complete")
            self.assertTrue(last.exists())


if __name__ == "__main__":
    unittest.main()
