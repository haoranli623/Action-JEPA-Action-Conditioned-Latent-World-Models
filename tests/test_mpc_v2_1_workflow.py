from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_mpc_v2_1_diagnostic import (SELECTED_VARIANT, VARIANTS,
    calibration_command, evaluate_outcome_gate, planning_command)
from run_mpc_v2_diagnostic import selected_jobs


class MPCV21WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        manifest = json.loads((ROOT / "reports/baseline_execution/reduced_core_manifest.json").read_text())
        cls.jobs = selected_jobs(manifest, "diagnostic")

    def test_comparison_is_fixed_small_and_uses_same_three_models(self) -> None:
        self.assertEqual(len(self.jobs), 3)
        self.assertEqual(set(VARIANTS), {"h20_observed_w2", "h10_observed_w2",
            "h10_recurrent_w2", "h10_recurrent_w1"})
        self.assertEqual(SELECTED_VARIANT, "h10_recurrent_w1")
        for job in self.jobs:
            calibration = " ".join(calibration_command(job))
            self.assertIn("calibrated_v2_1", calibration)
            for name, variant in VARIANTS.items():
                command = planning_command(job, name)
                self.assertEqual(command[command.index("--planning-horizon") + 1], str(variant["horizon"]))
                self.assertEqual(command[command.index("--collision-weight") + 1], str(variant["collision_weight"]))
                self.assertEqual(command[command.index("--max-episodes") + 1], "8")
                self.assertEqual(command[command.index("--max-steps") + 1], "64")

    def test_outcome_gate_rejects_structurally_correct_but_collapsed_policy(self) -> None:
        v1 = {"collision_rate": 0.85, "planning_success": 0.125}
        selected = {"collision_rate": 0.20, "planning_success": 0.125,
                    "mean_true_goal_progress": 0.10, "deterministic": True,
                    "oracle_state_used_for_learned_scoring": False}
        moving = [{"model_name": name, "mean_chosen_action_norm": 0.04,
                   "near_zero_action_fraction": 0.1} for name in ("gru", "transformer", "research")]
        self.assertTrue(all(item["passed"] for item in evaluate_outcome_gate(v1, selected, moving).values()))
        moving[1]["mean_chosen_action_norm"] = 0.0; moving[1]["near_zero_action_fraction"] = 1.0
        gate = evaluate_outcome_gate(v1, selected, moving)
        self.assertFalse(gate["no_near_zero_collapse"]["passed"])
        selected["planning_success"] = 0.0
        self.assertFalse(evaluate_outcome_gate(v1, selected, moving)["success_not_reduced"]["passed"])

    def test_v2_1_runner_emits_required_diagnostic_metrics(self) -> None:
        source = (ROOT / "scripts/run_mpc_v2_evaluation.py").read_text()
        for field in ("median_goal_distance", "wall_crossing_attempts",
                      "doorway_traversal_rate", "objective_term_distributions",
                      "cem_iteration_diagnostics"):
            self.assertIn(field, source)


if __name__ == "__main__":
    unittest.main()
