#!/usr/bin/env python3
"""Two-GPU independent-process queue with logs, PIDs, resume, and status persistence."""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from action_jepa.experiment import load_experiment_config, run_id


def repo_relative(path: str | Path, root: Path = ROOT) -> str:
    """Return a normalized repository-relative path, rejecting paths outside the repository."""
    root = root.resolve()
    candidate = Path(path)
    absolute = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        return str(absolute.relative_to(root))
    except ValueError as error:
        raise ValueError(f"path is outside repository root {root}: {candidate}") from error


def repo_absolute(path: str | Path, root: Path = ROOT) -> Path:
    """Return an absolute path under the repository root."""
    return root.resolve() / repo_relative(path, root)


def write_manifest(path: Path, data: dict[str, Any], lock: threading.Lock | None = None) -> None:
    def write() -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)

    if lock is None:
        write()
    else:
        with lock:
            write()


def pid_is_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite(item) for item in value)
    return True


def _output_directory(config: Any, root: Path = ROOT) -> Path:
    output = Path(config.checkpointing.output_root) / config.experiment.name / run_id(config)
    return repo_absolute(output, root)


def recover_job(job: dict[str, Any], config: Any, root: Path = ROOT) -> bool:
    """Recover durable job state. Return true only for a valid completed run."""
    output = _output_directory(config, root)
    complete = output / "COMPLETED"
    summary_path = output / "run_summary.json"
    metrics_path = output / "metrics/train.jsonl"
    last = output / "checkpoints/last.pt"
    best = output / "checkpoints/best.pt"
    log = repo_absolute(job.get("log", f"logs/baselines/dev_trials/{job['run_id']}.log"), root)
    pid_file_value = job.get("pid_file")
    pid_file = repo_absolute(pid_file_value, root) if pid_file_value else None
    alive = pid_is_alive(job.get("pid"))

    job["output"] = repo_relative(output, root)
    if log.exists():
        job["log"] = repo_relative(log, root)
    if pid_file is not None:
        job["pid_file"] = repo_relative(pid_file, root)
        if pid_file.exists() and not alive:
            pid_file.unlink()

    summary: dict[str, Any] | None = None
    metrics_valid = False
    try:
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
        if metrics_path.exists():
            rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            metrics_valid = bool(rows) and all(_finite(row) for row in rows)
    except (OSError, ValueError, json.JSONDecodeError):
        summary = None
        metrics_valid = False

    valid = (complete.exists() and summary is not None and summary.get("status") == "complete"
             and _finite(summary) and not summary.get("nan_or_inf_detected", False) and metrics_valid
             and (last.exists() or not config.checkpointing.save_last)
             and (best.exists() or not config.checkpointing.save_best))
    if valid:
        job.update({
            "status": "completed", "exit_code": 0,
            "completion_marker": repo_relative(complete, root),
            "run_summary": repo_relative(summary_path, root),
            "metrics": repo_relative(metrics_path, root),
            "nan_or_inf_detected": False, "nan_or_inf_status": "not_detected",
            "completion_verified_utc": datetime.now(timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(complete.stat().st_mtime, timezone.utc).isoformat(),
        })
        if last.exists():
            job["last_checkpoint"] = repo_relative(last, root)
        if best.exists():
            job["best_checkpoint"] = repo_relative(best, root)
        return True

    job["completion_marker"] = None
    for key in ("run_summary", "metrics", "last_checkpoint", "best_checkpoint", "completion_verified_utc"):
        job.pop(key, None)
    if job.get("status") == "running" and not alive:
        job.update({"status": "failed", "exit_code": None,
                    "end_utc": datetime.now(timezone.utc).isoformat()})
    return False


def run_worker_threads(worker: Callable[[int], None], gpus: Iterable[int] = (0, 1)) -> None:
    errors: queue.Queue[tuple[int, BaseException, str]] = queue.Queue()

    def guarded(gpu: int) -> None:
        try:
            worker(gpu)
        except BaseException as error:
            errors.put((gpu, error, traceback.format_exc()))

    threads = [threading.Thread(target=guarded, args=(gpu,), daemon=False) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not errors.empty():
        gpu, error, trace = errors.get()
        raise RuntimeError(f"GPU worker {gpu} failed:\n{trace}") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    lock = threading.Lock()
    jobs: queue.Queue[dict[str, Any]] = queue.Queue()
    logroot = repo_absolute(Path("logs/baselines") / data["stage"])
    logroot.mkdir(parents=True, exist_ok=True)

    for job in data["jobs"]:
        config = load_experiment_config(repo_absolute(job["config"]))
        completed = recover_job(job, config)
        if not completed and not (job.get("status") == "running" and pid_is_alive(job.get("pid"))):
            jobs.put(job)
    write_manifest(args.manifest, data, lock)

    def save() -> None:
        write_manifest(args.manifest, data, lock)

    def worker(gpu: int) -> None:
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                return
            config_path = repo_absolute(job["config"])
            config = load_experiment_config(config_path)
            output = _output_directory(config)
            last = output / "checkpoints/last.pt"
            command = [sys.executable, str(ROOT / "scripts/train_experiment.py"), "--config", str(config_path)]
            if args.resume and last.exists():
                command += ["--resume", str(last)]
            job.update({"gpu": gpu, "command": command, "start_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "dry_run" if args.dry_run else "running"})
            if args.dry_run:
                save()
                jobs.task_done()
                continue

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log = logroot / f"{job['run_id']}.log"
            pid_file = logroot / f"{job['run_id']}.pid"
            with log.open("a") as handle:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                           stderr=subprocess.STDOUT, text=True)
                pid_file.write_text(str(process.pid) + "\n")
                job.update({"pid": process.pid, "pid_file": repo_relative(pid_file),
                            "log": repo_relative(log)})
                save()
                code = process.wait()
                if code == 0 and data["stage"] == "sanity" and last.exists():
                    resume_command = [sys.executable, str(ROOT / "scripts/train_experiment.py"),
                                      "--config", str(config_path), "--resume", str(last), "--overwrite"]
                    process = subprocess.Popen(resume_command, cwd=ROOT, env=env, stdout=handle,
                                               stderr=subprocess.STDOUT, text=True)
                    pid_file.write_text(str(process.pid) + "\n")
                    code = process.wait()
                    job["resume_verified"] = code == 0
            pid_file.unlink(missing_ok=True)
            job.update({"exit_code": code, "end_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "failed", "log": repo_relative(log)})
            valid = recover_job(job, config)
            if code != 0 or not valid:
                job.update({"status": "failed", "exit_code": code})
                if not (output / "run_summary.json").exists():
                    log_text = log.read_text(errors="replace") if log.exists() else ""
                    detected = bool(re.search(r"non[-_ ]finite|floatingpointerror|\bnan\b|\binf\b",
                                              log_text, re.IGNORECASE))
                    job["nan_or_inf_detected"] = detected if code == 0 or detected else None
                    job["nan_or_inf_status"] = ("detected" if detected else
                                                 ("not_detected" if code == 0 else "unknown"))
            save()
            jobs.task_done()

    run_worker_threads(worker)
    save()
    terminal = {"completed", "skipped_completed", "dry_run"}
    if any(job.get("status") not in terminal for job in data["jobs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
