#!/usr/bin/env python3
"""Two-GPU reduced evaluation, probe, failure-case, and MPC queue."""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.experiment import load_experiment_config, run_id
from run_external_jobs import repo_relative, run_worker_threads


EXPANDED = {"capacity_gru", "capacity_transformer", "research_transformer"}


def build_commands(job: dict[str, Any]) -> list[dict[str, Any]]:
    config_path = ROOT / job["config"]
    config = load_experiment_config(config_path)
    output = ROOT / config.checkpointing.output_root / config.experiment.name / run_id(config)
    checkpoint = output / "checkpoints/best.pt"
    evaluation = output / "evaluations"
    commands = [{"kind": "full_split_evaluation", "command": [sys.executable,
        str(ROOT / "scripts/evaluate_experiment.py"), "--config", str(config_path),
        "--checkpoint", str(checkpoint), "--output-dir", str(evaluation)],
        "marker": evaluation / "val_normal-summary.json"}]
    if job["name"] in EXPANDED:
        commands[0]["command"] += ["--failure-cases", "20"]
        probes = output / "probes/reduced"
        commands.append({"kind": "reduced_probes", "command": [sys.executable,
            str(ROOT / "scripts/run_reduced_probes.py"), "--config", str(config_path),
            "--checkpoint", str(checkpoint), "--output-dir", str(probes)],
            "marker": probes / "metrics.json"})
        planning = output / "planning"
        commands.append({"kind": "latent_mpc", "command": [sys.executable,
            str(ROOT / "scripts/run_mpc_evaluation.py"), "--config", str(config_path),
            "--checkpoint", str(checkpoint), "--coordinate-probe",
            str(probes / "coordinate-online_observed.pt"), "--output-dir", str(planning)],
            "marker": planning / "summary.json"})
    return commands


def write_planning_aggregate(manifest: dict[str, Any]) -> None:
    rows = []
    for job in manifest["jobs"]:
        if job["name"] not in EXPANDED: continue
        config = load_experiment_config(ROOT / job["config"])
        path = ROOT / config.checkpointing.output_root / config.experiment.name / run_id(config) / "planning/summary.json"
        if path.exists(): rows.append(json.loads(path.read_text()))
    if not rows: return
    episodes = sum(row["num_episodes"] for row in rows)
    result = {"schema_version": 1, "stage": "reduced_planning", "runs": len(rows),
        "episodes": episodes, "planning_success": sum(row["planning_success"] * row["num_episodes"] for row in rows) / episodes,
        "total_steps": sum(row["total_steps"] for row in rows),
        "total_collisions": sum(row["total_collisions"] for row in rows),
        "collision_rate": sum(row["total_collisions"] for row in rows) / max(1, sum(row["total_steps"] for row in rows)),
        "mean_goal_distance": sum(row["mean_goal_distance"] * row["num_episodes"] for row in rows) / episodes,
        "summaries": rows}
    path = ROOT / "reports/baseline_execution/reduced_planning_summary.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    expanded = [{"run_id": job["run_id"], "name": job["name"], "seed": job["seed"],
                 "commands": [{"kind": item["kind"], "command": item["command"],
                               "marker": repo_relative(item["marker"])} for item in build_commands(job)]}
                for job in manifest["jobs"]]
    if args.dry_run:
        print(json.dumps({"schema_version": 1, "stage": "reduced_evaluation_dry_run",
                          "jobs": expanded}, indent=2, sort_keys=True))
        return
    runnable = [job for job in manifest["jobs"] if job.get("status") in {"completed", "skipped_completed"}]
    work: queue.Queue[dict[str, Any]] = queue.Queue(); [work.put(job) for job in runnable]
    logroot = ROOT / "logs/baselines/reduced_evaluation"; logroot.mkdir(parents=True, exist_ok=True)

    def worker(gpu: int) -> None:
        while True:
            try: job = work.get_nowait()
            except queue.Empty: return
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log = logroot / f"{job['run_id']}.log"
            with log.open("a") as handle:
                for item in build_commands(job):
                    if args.resume and item["marker"].exists(): continue
                    command = item["command"]
                    checkpoint_index = command.index("--checkpoint") + 1
                    if not Path(command[checkpoint_index]).is_file():
                        raise FileNotFoundError(f"required checkpoint is absent: {command[checkpoint_index]}")
                    subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, text=True, check=True)
            work.task_done()
    run_worker_threads(worker)
    write_planning_aggregate(manifest)


if __name__ == "__main__":
    main()
