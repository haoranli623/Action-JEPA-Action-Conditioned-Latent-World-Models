#!/usr/bin/env python3
"""Two-GPU launcher for gated MPC v2 diagnostic and full stages."""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.planning import run_cpu_gates
from run_external_jobs import repo_relative, run_worker_threads

EXPANDED = {"capacity_gru", "capacity_transformer", "research_transformer"}
DIAGNOSTIC_MATRIX = {("capacity_gru", 101), ("capacity_transformer", 101),
                     ("research_transformer", 101)}
FULL_MATRIX = ({(name, seed) for name in ("capacity_gru", "capacity_transformer")
                for seed in (101, 202, 303)} | {("research_transformer", 101)})
CPU_GATE_PATH = ROOT / "reports/baseline_execution/mpc_v2_cpu_gates.json"
DIAGNOSTIC_GATE_PATH = ROOT / "reports/baseline_execution/mpc_v2_diagnostic_gate.json"
V2_1_DIAGNOSTIC_GATE_PATH = ROOT / "reports/baseline_execution/mpc_v2_1_diagnostic_gate.json"


def selected_jobs(manifest: dict[str, Any], stage: str) -> list[dict[str, Any]]:
    matrix = DIAGNOSTIC_MATRIX if stage == "diagnostic" else FULL_MATRIX
    jobs = [job for job in manifest["jobs"] if (job["name"], job["seed"]) in matrix]
    actual = {(job["name"], job["seed"]) for job in jobs}
    if actual != matrix or len(jobs) != len(matrix):
        raise ValueError(f"MPC v2 {stage} matrix mismatch: expected {sorted(matrix)}, got {sorted(actual)}")
    return jobs


def paths(job: dict[str, Any], stage: str) -> dict[str, Path]:
    output = ROOT / job["output"]
    planning = output / "planning_v2" / "diagnostic" if stage == "diagnostic" else output / "planning_v2"
    return {"config": ROOT / job["config"], "checkpoint": output / "checkpoints/best.pt",
        "collision_probe": output / "probes/reduced/collision-online_observed.pt",
        "calibration_dir": output / "probes/calibrated_v2",
        "coordinate_probe": output / "probes/calibrated_v2/coordinate-calibrated-v2.pt",
        "calibration_metrics": output / "probes/calibrated_v2/metrics.json",
        "planning_dir": planning, "planning_summary": planning / "summary.json"}


def calibration_command(job: dict[str, Any]) -> list[str]:
    item = paths(job, "full")
    return [sys.executable, str(ROOT / "scripts/calibrate_coordinate_probe.py"),
        "--config", str(item["config"]), "--checkpoint", str(item["checkpoint"]),
        "--output-dir", str(item["calibration_dir"])]


def planning_command(job: dict[str, Any], stage: str) -> list[str]:
    item = paths(job, stage)
    command = [sys.executable, str(ROOT / "scripts/run_mpc_v2_evaluation.py"),
        "--config", str(item["config"]), "--checkpoint", str(item["checkpoint"]),
        "--coordinate-probe", str(item["coordinate_probe"]),
        "--collision-probe", str(item["collision_probe"]),
        "--output-dir", str(item["planning_dir"]), "--population-size", "512",
        "--elite-fraction", "0.1", "--cem-iterations", "3", "--planning-horizon", "20",
        "--action-chunks", "5", "--collision-weight", "2.0"]
    command += ["--max-episodes", "8", "--max-steps", "64"] if stage == "diagnostic" else ["--max-episodes", "80"]
    return command


def validate_required_artifacts(jobs: list[dict[str, Any]]) -> None:
    for job in jobs:
        item = paths(job, "full")
        for label in ("checkpoint", "collision_probe"):
            if not item[label].is_file():
                readable = label.replace("_", " ")
                raise FileNotFoundError(f"required {readable} is absent for {job['run_id']}: {item[label]}")


def validate_calibration(job: dict[str, Any]) -> dict[str, Any]:
    item = paths(job, "full")
    if not item["coordinate_probe"].is_file():
        raise FileNotFoundError(f"required calibrated coordinate probe is absent for {job['run_id']}: {item['coordinate_probe']}")
    if not item["calibration_metrics"].is_file():
        raise FileNotFoundError(f"required coordinate calibration report is absent for {job['run_id']}: {item['calibration_metrics']}")
    report = json.loads(item["calibration_metrics"].read_text())
    if (report.get("schema_version") != 2 or report.get("train_split") != "train_in_distribution" or
            report.get("selection_split") != "val_normal" or report.get("ood_used") is not False or
            report.get("planning_split_used") is not False):
        raise ValueError(f"invalid or leaking coordinate calibration report: {item['calibration_metrics']}")
    if not math.isfinite(float(report.get("selection_metric", math.nan))):
        raise ValueError(f"coordinate calibration error is not finite: {item['calibration_metrics']}")
    if "error_distributions" not in report or "observed_h1" not in report["error_distributions"]:
        raise ValueError(f"coordinate calibration error distribution is absent: {item['calibration_metrics']}")
    return report


def run_phase(jobs: list[dict[str, Any]], stage: str, phase: str) -> None:
    work: queue.Queue[dict[str, Any]] = queue.Queue()
    for job in jobs:
        item = paths(job, stage)
        marker = item["calibration_metrics"] if phase == "calibration" else item["planning_summary"]
        companion = item["coordinate_probe"] if phase == "calibration" else None
        if marker.is_file() and (companion is None or companion.is_file()):
            continue
        if phase == "calibration" and (marker.exists() or item["coordinate_probe"].exists()):
            raise RuntimeError(f"partial calibration artifacts require inspection: {item['calibration_dir']}")
        if phase == "planning" and item["planning_dir"].exists():
            children = {child.name for child in item["planning_dir"].iterdir()}
            allowed = {"diagnostic"} if stage == "full" else set()
            unexpected = children - allowed
            if unexpected:
                raise RuntimeError(f"partial MPC v2 output requires inspection: {item['planning_dir']}; "
                                   f"unexpected entries: {sorted(unexpected)}")
        work.put(job)
    logroot = ROOT / "logs/baselines/mpc_v2" / stage
    logroot.mkdir(parents=True, exist_ok=True)

    def worker(gpu: int) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = calibration_command(job) if phase == "calibration" else planning_command(job, stage)
            log = logroot / f"{job['run_id']}-{phase}.log"
            with log.open("a") as handle:
                subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                               stderr=subprocess.STDOUT, text=True, check=True)
            work.task_done()
    run_worker_threads(worker)


def weighted_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    episodes = sum(row["num_episodes"] for row in rows)
    steps = sum(row["total_steps"] for row in rows)
    return {"runs": len(rows), "episodes": episodes,
        "planning_success": sum(row["planning_success"] * row["num_episodes"] for row in rows) / episodes,
        "collision_rate": sum(row["total_collisions"] for row in rows) / max(1, steps),
        "mean_goal_distance": sum(row["mean_goal_distance"] * row["num_episodes"] for row in rows) / episodes,
        "total_steps": steps, "total_collisions": sum(row["total_collisions"] for row in rows)}


def write_aggregate(jobs: list[dict[str, Any]], stage: str, cpu_gates: dict[str, Any],
                    calibrations: list[dict[str, Any]]) -> Path:
    v1_rows = []; v2_rows = []
    for job in jobs:
        output = ROOT / job["output"]
        v1 = output / "planning/summary.json"
        if v1.is_file(): v1_rows.append(json.loads(v1.read_text()))
        v2_rows.append(json.loads(paths(job, stage)["planning_summary"].read_text()))
    result = {"schema_version": 2, "stage": f"mpc_v2_{stage}",
        "matrix": [{"model_name": job["name"], "seed": job["seed"], "run_id": job["run_id"]} for job in jobs],
        "baselines": cpu_gates["tiny_baselines"], "learned_model_mpc_v1": weighted_summary(v1_rows),
        "learned_model_mpc_v2": weighted_summary(v2_rows), "v1_summaries": v1_rows,
        "v2_summaries": v2_rows, "coordinate_calibrations": calibrations,
        "comparison_note": "Tiny true-dynamics baselines are four fixed CPU fixtures; learned MPC rows use val_planning and are not directly pooled with fixtures."}
    output = (ROOT / "reports/baseline_execution/mpc_v2_diagnostic_summary.json" if stage == "diagnostic"
              else ROOT / "reports/baseline_execution/reduced_planning_v2_summary.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return output


def dry_run(jobs: list[dict[str, Any]], stage: str) -> None:
    expanded = []
    for index, job in enumerate(jobs):
        item = paths(job, stage)
        expanded.append({"model_name": job["name"], "seed": job["seed"], "run_id": job["run_id"],
            "assigned_worker": index % 2, "checkpoint": repo_relative(item["checkpoint"]),
            "collision_probe": repo_relative(item["collision_probe"]),
            "coordinate_probe": repo_relative(item["coordinate_probe"]),
            "planning_output": repo_relative(item["planning_dir"]),
            "calibration_command": calibration_command(job), "planning_command": planning_command(job, stage)})
    print(json.dumps({"schema_version": 2, "stage": f"mpc_v2_{stage}_dry_run",
        "gpu_workers": [0, 1], "maximum_children_per_gpu": 1, "jobs": expanded}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "reports/baseline_execution/reduced_core_manifest.json")
    parser.add_argument("--stage", choices=("diagnostic", "full"), default="diagnostic")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    jobs = selected_jobs(manifest, args.stage)
    if args.dry_run:
        dry_run(jobs, args.stage); return
    validate_required_artifacts(jobs)
    if args.stage == "full":
        if not V2_1_DIAGNOSTIC_GATE_PATH.is_file():
            raise FileNotFoundError(f"MPC v2.1 outcome gate is absent; full rerun remains locked: {V2_1_DIAGNOSTIC_GATE_PATH}")
        diagnostic_gate = json.loads(V2_1_DIAGNOSTIC_GATE_PATH.read_text())
        if diagnostic_gate.get("passed") is not True:
            raise RuntimeError(f"MPC v2.1 outcome gate did not pass; full rerun remains locked: {V2_1_DIAGNOSTIC_GATE_PATH}")
        raise RuntimeError("MPC v2.1 diagnostic passed, but the legacy v2 full launcher is disabled; "
                           "full v2.1 execution requires explicit user authorization")
    cpu_gates = run_cpu_gates()
    CPU_GATE_PATH.write_text(json.dumps(cpu_gates, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not cpu_gates["passed"]:
        raise RuntimeError(f"MPC v2 CPU gates failed: {CPU_GATE_PATH}")
    run_phase(jobs, args.stage, "calibration")
    calibrations = [validate_calibration(job) for job in jobs]
    run_phase(jobs, args.stage, "planning")
    aggregate = write_aggregate(jobs, args.stage, cpu_gates, calibrations)
    if args.stage == "diagnostic":
        gate = {"schema_version": 2, "stage": "mpc_v2_diagnostic_gate", "passed": True,
            "cpu_gates": repo_relative(CPU_GATE_PATH), "aggregate": repo_relative(aggregate),
            "calibration_reports": [repo_relative(paths(job, "full")["calibration_metrics"]) for job in jobs],
            "planning_summaries": [repo_relative(paths(job, args.stage)["planning_summary"]) for job in jobs],
            "artifact_preflight": {"passed": True, "checkpoints": len(jobs),
                                   "collision_probes": len(jobs), "calibrated_probes": len(jobs)}}
        DIAGNOSTIC_GATE_PATH.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    print(aggregate)


if __name__ == "__main__":
    main()
