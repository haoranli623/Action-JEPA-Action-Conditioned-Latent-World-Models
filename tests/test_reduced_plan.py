from __future__ import annotations

import json
import unittest
from pathlib import Path

from action_jepa.experiment import load_experiment_config, run_id


ROOT = Path(__file__).resolve().parents[1]


class ReducedPlanTest(unittest.TestCase):
    def test_exact_matrix_learning_rates_and_evaluation_scope(self) -> None:
        manifest = json.loads((ROOT / "reports/baseline_execution/reduced_core_manifest.json").read_text())
        expected = {(name, seed) for name in ("agnostic_mlp_1step", "action_mlp_1step",
            "capacity_mlp", "capacity_gru", "capacity_transformer") for seed in (101, 202, 303)}
        expected.add(("research_transformer", 101))
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["stage"], "reduced_core")
        self.assertEqual({(job["name"], job["seed"]) for job in manifest["jobs"]}, expected)
        self.assertEqual(len(manifest["jobs"]), 16)
        learning_rates = {"mlp": 3e-4, "gru": 1e-3, "transformer": 3e-4,
                          "research_transformer": 3e-4}
        essential = {"val_normal", "val_wall_collision", "val_long_horizon", "val_unseen_wall_position"}
        expanded_names = {"capacity_gru", "capacity_transformer", "research_transformer"}
        expanded = essential | {"val_unseen_door_position", "val_unseen_door_width", "val_planning"}
        for job in manifest["jobs"]:
            config = load_experiment_config(ROOT / job["config"])
            self.assertEqual(run_id(config), job["run_id"])
            self.assertEqual(config.runtime.seed, job["seed"])
            self.assertEqual(config.optimizer.learning_rate, learning_rates[job["family"]])
            self.assertIn("lr_frozen", config.experiment.tags)
            self.assertIn("reduced_core", config.experiment.tags)
            self.assertEqual(set(config.evaluation.splits), expanded if job["name"] in expanded_names else essential)
            self.assertEqual(config.probes.train_sources, ("online_observed",))
            self.assertFalse(config.probes.cross_source)
        self.assertFalse({job["name"] for job in manifest["jobs"]} &
            {"tier_a_gru", "tier_a_transformer", "action_mlp_multi"})

    def test_full_research_plan_is_preserved(self) -> None:
        full = json.loads((ROOT / "reports/baseline_execution/core_manifest.json").read_text())
        self.assertEqual(full["stage"], "core")
        self.assertEqual(len(full["jobs"]), 27)


if __name__ == "__main__":
    unittest.main()
