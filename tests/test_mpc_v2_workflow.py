from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_mpc_v2_diagnostic import (DIAGNOSTIC_MATRIX, FULL_MATRIX, calibration_command,
    planning_command, selected_jobs, validate_required_artifacts)


class MPCV2WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((ROOT / "reports/baseline_execution/reduced_core_manifest.json").read_text())

    def test_exact_stage_matrices_and_commands(self) -> None:
        diagnostic = selected_jobs(self.manifest, "diagnostic")
        full = selected_jobs(self.manifest, "full")
        self.assertEqual({(job["name"], job["seed"]) for job in diagnostic}, DIAGNOSTIC_MATRIX)
        self.assertEqual({(job["name"], job["seed"]) for job in full}, FULL_MATRIX)
        self.assertEqual(len(diagnostic), 3); self.assertEqual(len(full), 7)
        for job in full:
            calibration = calibration_command(job); planning = planning_command(job, "full")
            self.assertIn("train_in_distribution", (ROOT / job["config"]).read_text())
            self.assertIn("--collision-probe", planning)
            self.assertIn("--coordinate-probe", planning)
            self.assertIn("calibrated_v2", " ".join(calibration + planning))
            self.assertIn("planning_v2", " ".join(planning))

    def test_missing_checkpoint_and_collision_probe_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"run_id": "missing-s101", "output": str(root), "config": "unused.json"}
            with self.assertRaisesRegex(FileNotFoundError, "required checkpoint is absent"):
                validate_required_artifacts([job])
            checkpoint = root / "checkpoints/best.pt"; checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(FileNotFoundError, "required collision probe is absent"):
                validate_required_artifacts([job])


if __name__ == "__main__":
    unittest.main()
