from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_external_jobs import recover_job, repo_relative, run_worker_threads, write_manifest


def fake_config(root: Path, *, save_last: bool = True, save_best: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        checkpointing=SimpleNamespace(output_root=str(root / "outputs"), save_last=save_last, save_best=save_best),
        experiment=SimpleNamespace(name="test_run"),
        runtime=SimpleNamespace(seed=101),
        to_dict=lambda: {"test": True},
    )


class RepositoryPathTest(unittest.TestCase):
    def test_relative_and_absolute_completion_marker_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "outputs/model/run/COMPLETED"
            marker.parent.mkdir(parents=True)
            marker.write_text("ok\n")
            expected = "outputs/model/run/COMPLETED"
            self.assertEqual(repo_relative(Path(expected), root), expected)
            self.assertEqual(repo_relative(marker, root), expected)
            with self.assertRaisesRegex(ValueError, "outside repository root"):
                repo_relative(root.parent / "unexpected/COMPLETED", root)

    def test_manifest_serialization_is_atomic_and_repository_relative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            data = {"schema_version": 1, "jobs": [{"output": repo_relative(root / "outputs/run", root),
                                                     "completion_marker": "outputs/run/COMPLETED"}]}
            write_manifest(manifest, data)
            self.assertEqual(json.loads(manifest.read_text()), data)
            self.assertFalse(manifest.with_suffix(".json.tmp").exists())


class WorkerAndRecoveryTest(unittest.TestCase):
    def test_worker_exception_propagates_to_caller(self) -> None:
        def worker(gpu: int) -> None:
            if gpu == 1:
                raise ValueError("bookkeeping failed")

        with self.assertRaisesRegex(RuntimeError, "GPU worker 1 failed"):
            run_worker_threads(worker)

    def test_completed_job_is_recovered_after_bookkeeping_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = fake_config(root)
            output = root / "outputs/test_run/test-id-s101"
            (output / "checkpoints").mkdir(parents=True)
            (output / "metrics").mkdir()
            (output / "COMPLETED").write_text("ok\n")
            (output / "checkpoints/last.pt").write_bytes(b"last")
            (output / "checkpoints/best.pt").write_bytes(b"best")
            (output / "run_summary.json").write_text(json.dumps({"status": "complete", "nan_or_inf_detected": False}))
            (output / "metrics/train.jsonl").write_text(json.dumps({"total_loss": 1.0}) + "\n")
            log = root / "logs/baselines/dev_trials/test-id-s101.log"
            log.parent.mkdir(parents=True)
            log.write_text("outputs/test_run/test-id-s101\n")
            job = {"run_id": "test-id-s101", "status": "running", "pid": 999999999,
                   "log": repo_relative(log, root)}

            with patch("run_external_jobs.run_id", return_value="test-id-s101"):
                self.assertTrue(recover_job(job, config, root))
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["exit_code"], 0)
            self.assertEqual(job["completion_marker"], "outputs/test_run/test-id-s101/COMPLETED")
            self.assertEqual(job["run_summary"], "outputs/test_run/test-id-s101/run_summary.json")
            self.assertEqual(job["last_checkpoint"], "outputs/test_run/test-id-s101/checkpoints/last.pt")

    def test_incomplete_job_remains_restartable_and_stale_pid_file_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = fake_config(root)
            pid_file = root / "logs/baselines/dev_trials/incomplete.pid"
            pid_file.parent.mkdir(parents=True)
            pid_file.write_text("999999999\n")
            job = {"run_id": "test-id-s101", "status": "running", "pid": 999999999,
                   "pid_file": repo_relative(pid_file, root)}

            with patch("run_external_jobs.run_id", return_value="test-id-s101"):
                self.assertFalse(recover_job(job, config, root))
            self.assertEqual(job["status"], "failed")
            self.assertIsNone(job["exit_code"])
            self.assertIsNone(job["completion_marker"])
            self.assertFalse(pid_file.exists())


if __name__ == "__main__":
    unittest.main()
