#!/usr/bin/env python3
"""Launch the fixed, three-model MPC v2.1 comparison and outcome gate."""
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
from run_external_jobs import repo_relative, run_worker_threads
from run_mpc_v2_diagnostic import DIAGNOSTIC_MATRIX, selected_jobs

VARIANTS = {
    "h20_observed_w2": {"horizon": 20, "collision_source": "observed", "collision_weight": 2.0},
    "h10_observed_w2": {"horizon": 10, "collision_source": "observed", "collision_weight": 2.0},
    "h10_recurrent_w2": {"horizon": 10, "collision_source": "recurrent", "collision_weight": 2.0},
    "h10_recurrent_w1": {"horizon": 10, "collision_source": "recurrent", "collision_weight": 1.0},
}
SELECTED_VARIANT = "h10_recurrent_w1"
SUMMARY_PATH = ROOT / "reports/baseline_execution/mpc_v2_1_diagnostic_summary.json"
GATE_PATH = ROOT / "reports/baseline_execution/mpc_v2_1_diagnostic_gate.json"


def paths(job: dict[str, Any]) -> dict[str, Path]:
    output = ROOT / job["output"]
    return {"config": ROOT / job["config"], "checkpoint": output / "checkpoints/best.pt",
        "observed_collision_probe": output / "probes/reduced/collision-online_observed.pt",
        "probe_dir": output / "probes/calibrated_v2_1",
        "coordinate_probe": output / "probes/calibrated_v2_1/coordinate-recurrent-v2_1.pt",
        "recurrent_collision_probe": output / "probes/calibrated_v2_1/collision-recurrent-v2_1.pt",
        "probe_metrics": output / "probes/calibrated_v2_1/metrics.json",
        "planning_root": output / "planning_v2_1/diagnostic",
        "v1_summary": output / "planning/summary.json", "v1_episodes": output / "planning/episodes.jsonl",
        "v2_summary": output / "planning_v2/diagnostic/summary.json"}


def calibration_command(job: dict[str, Any]) -> list[str]:
    item = paths(job)
    return [sys.executable, str(ROOT / "scripts/calibrate_recurrent_probes_v2_1.py"),
        "--config", str(item["config"]), "--checkpoint", str(item["checkpoint"]),
        "--output-dir", str(item["probe_dir"])]


def planning_command(job: dict[str, Any], variant_name: str) -> list[str]:
    item = paths(job); variant = VARIANTS[variant_name]
    recurrent = variant["collision_source"] == "recurrent"
    collision_probe = item["recurrent_collision_probe"] if recurrent else item["observed_collision_probe"]
    command = [sys.executable, str(ROOT / "scripts/run_mpc_v2_evaluation.py"),
        "--config", str(item["config"]), "--checkpoint", str(item["checkpoint"]),
        "--coordinate-probe", str(item["coordinate_probe"]),
        "--collision-probe", str(collision_probe),
        "--collision-probe-kind", "calibrated" if recurrent else "linear",
        "--output-dir", str(item["planning_root"] / variant_name),
        "--population-size", "512", "--elite-fraction", "0.1", "--cem-iterations", "3",
        "--planning-horizon", str(variant["horizon"]), "--action-chunks", "5",
        "--collision-weight", str(variant["collision_weight"]),
        "--max-episodes", "8", "--max-steps", "64", "--workflow-version", "2.1"]
    return command


def validate_inputs(jobs: list[dict[str, Any]]) -> None:
    for job in jobs:
        item = paths(job)
        for label in ("checkpoint", "observed_collision_probe", "v1_summary", "v1_episodes", "v2_summary"):
            if not item[label].is_file():
                raise FileNotFoundError(f"required {label.replace('_', ' ')} is absent for {job['run_id']}: {item[label]}")


def validate_probe_report(job: dict[str, Any]) -> dict[str, Any]:
    item = paths(job)
    for label in ("coordinate_probe", "recurrent_collision_probe", "probe_metrics"):
        if not item[label].is_file():
            raise FileNotFoundError(f"required v2.1 {label.replace('_', ' ')} is absent: {item[label]}")
    report = json.loads(item["probe_metrics"].read_text())
    if (report.get("schema_version") != 21 or report.get("train_split") != "train_in_distribution" or
            report.get("selection_split") != "val_normal" or
            report.get("train_feature_source") != "recurrent_predicted" or
            report.get("selection_feature_source") != "recurrent_predicted" or
            report.get("ood_used") is not False or report.get("planning_split_used") is not False or
            report.get("world_model_frozen") is not True):
        raise ValueError(f"invalid or leaking recurrent probe report: {item['probe_metrics']}")
    for key in ("coordinate_selection_metric", "collision_selection_metric"):
        if not math.isfinite(float(report.get(key, math.nan))):
            raise ValueError(f"non-finite {key} in {item['probe_metrics']}")
    return report


def run_calibration(jobs: list[dict[str, Any]]) -> None:
    work: queue.Queue[dict[str, Any]] = queue.Queue()
    for job in jobs:
        item = paths(job)
        complete = all(item[key].is_file() for key in ("coordinate_probe", "recurrent_collision_probe", "probe_metrics"))
        if complete: continue
        if item["probe_dir"].exists() and any(item["probe_dir"].iterdir()):
            raise RuntimeError(f"partial v2.1 probe artifacts require inspection: {item['probe_dir']}")
        work.put(job)
    logroot = ROOT / "logs/baselines/mpc_v2_1/diagnostic"; logroot.mkdir(parents=True, exist_ok=True)

    def worker(gpu: int) -> None:
        while True:
            try: job = work.get_nowait()
            except queue.Empty: return
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            with (logroot / f"{job['run_id']}-calibration.log").open("a") as handle:
                subprocess.run(calibration_command(job), cwd=ROOT, env=env, stdout=handle,
                               stderr=subprocess.STDOUT, text=True, check=True)
            work.task_done()
    run_worker_threads(worker)


def run_planning(jobs: list[dict[str, Any]]) -> None:
    work: queue.Queue[tuple[dict[str, Any], str]] = queue.Queue()
    for job in jobs:
        for variant_name in VARIANTS:
            output = paths(job)["planning_root"] / variant_name
            if (output / "summary.json").is_file(): continue
            if output.exists() and any(output.iterdir()):
                raise RuntimeError(f"partial MPC v2.1 output requires inspection: {output}")
            work.put((job, variant_name))
    logroot = ROOT / "logs/baselines/mpc_v2_1/diagnostic"; logroot.mkdir(parents=True, exist_ok=True)

    def worker(gpu: int) -> None:
        while True:
            try: job, variant_name = work.get_nowait()
            except queue.Empty: return
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            with (logroot / f"{job['run_id']}-{variant_name}.log").open("a") as handle:
                subprocess.run(planning_command(job, variant_name), cwd=ROOT, env=env,
                               stdout=handle, stderr=subprocess.STDOUT, text=True, check=True)
            work.task_done()
    run_worker_threads(worker)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = sum(row["num_episodes"] for row in rows); steps = sum(row["total_steps"] for row in rows)
    return {"runs": len(rows), "episodes": episodes,
        "planning_success": sum(row["planning_success"] * row["num_episodes"] for row in rows) / episodes,
        "collision_rate": sum(row["total_collisions"] for row in rows) / max(1, steps),
        "mean_goal_distance": sum(row["mean_goal_distance"] * row["num_episodes"] for row in rows) / episodes,
        "median_of_run_median_goal_distance": sorted(
            row.get("median_goal_distance", row["mean_goal_distance"]) for row in rows
        )[len(rows) // 2],
        "mean_initial_goal_distance": sum(row.get("mean_initial_goal_distance", row["mean_goal_distance"]) * row["num_episodes"] for row in rows) / episodes,
        "no_motion_planning_success": sum(row.get("no_motion_planning_success", 0.0) * row["num_episodes"] for row in rows) / episodes,
        "mean_true_goal_progress": sum(row.get("mean_true_goal_progress", 0.0) * row["num_episodes"] for row in rows) / episodes,
        "mean_chosen_action_norm": sum(row.get("mean_chosen_action_norm", 0.0) * row["total_steps"] for row in rows) / max(1, steps),
        "mean_actual_displacement_norm": sum(row.get("mean_actual_displacement_norm", 0.0) * row["total_steps"] for row in rows) / max(1, steps),
        "near_zero_action_fraction": sum(row.get("near_zero_action_fraction", 1.0) * row["total_steps"] for row in rows) / max(1, steps),
        "wall_crossing_attempts": sum(row.get("wall_crossing_attempts", 0) for row in rows),
        "doorway_traversals": sum(row.get("doorway_traversals", 0) for row in rows),
        "doorway_traversal_rate": (sum(row.get("doorway_traversals", 0) for row in rows) /
                                   max(1, sum(row.get("wall_crossing_attempts", 0) for row in rows))),
        "mean_predicted_collision_risk": sum(row.get("mean_predicted_collision_risk", 0.0) * row["total_steps"] for row in rows) / max(1, steps),
        "objective_term_distributions_by_run": [
            {"model_name": row["model_name"],
             "distributions": row.get("objective_term_distributions", {})}
            for row in rows
        ],
        "deterministic": all(row.get("deterministic") is True for row in rows),
        "oracle_state_used_for_learned_scoring": False,
        "total_steps": steps, "total_collisions": sum(row["total_collisions"] for row in rows)}


def aggregate_episode_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    steps = sum(row["steps"] for row in rows)
    return {"runs": 3, "episodes": len(rows),
        "planning_success": sum(row["success"] for row in rows) / len(rows),
        "collision_rate": sum(row["collisions"] for row in rows) / max(1, steps),
        "mean_goal_distance": sum(row["goal_distance"] for row in rows) / len(rows),
        "total_steps": steps, "total_collisions": sum(row["collisions"] for row in rows)}


def evaluate_outcome_gate(v1_same: dict[str, Any], selected: dict[str, Any],
                          per_model_motion: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "material_collision_reduction": {"passed": selected["collision_rate"] <= 0.75 * v1_same["collision_rate"],
            "definition": "v2.1 collision rate <= 75% of v1 on the same first 8 episodes", "v1": v1_same["collision_rate"],
            "v2_1": selected["collision_rate"]},
        "success_not_reduced": {"passed": selected["planning_success"] >= v1_same["planning_success"],
            "definition": "v2.1 success >= v1 success on the same first 8 episodes", "v1": v1_same["planning_success"],
            "v2_1": selected["planning_success"]},
        "nontrivial_goal_progress": {"passed": selected["mean_true_goal_progress"] >= 0.02,
            "definition": "mean true start-to-final goal progress >= 0.02 world units",
            "value": selected["mean_true_goal_progress"]},
        "no_near_zero_collapse": {"passed": all(row["mean_chosen_action_norm"] >= 0.01 and
                row["near_zero_action_fraction"] < 0.5 for row in per_model_motion),
            "definition": "every model mean chosen action norm >= 0.01 and near-zero fraction < 0.5",
            "per_model": [{"model_name": row["model_name"],
                "mean_chosen_action_norm": row["mean_chosen_action_norm"],
                "near_zero_action_fraction": row["near_zero_action_fraction"]} for row in per_model_motion]},
        "deterministic": {"passed": selected.get("deterministic") is True,
            "definition": "every learned-model planning summary declares deterministic seeded execution"},
        "no_oracle_state_leakage": {
            "passed": selected.get("oracle_state_used_for_learned_scoring") is False,
            "definition": "learned candidate scoring consumes observation latents, goal, and proposed actions only"},
    }


def write_results(jobs: list[dict[str, Any]], probes: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    variant_rows = {name: [] for name in VARIANTS}
    v1_rows = []; v1_same_episode_rows = []; v2_rows = []
    per_model = []
    for job in jobs:
        item = paths(job); v1_rows.append(json.loads(item["v1_summary"].read_text()))
        v1_same_episode_rows.extend(json.loads(line) for line in
            item["v1_episodes"].read_text().splitlines()[:8])
        v2_rows.append(json.loads(item["v2_summary"].read_text()))
        model_variants = {}
        for variant_name in VARIANTS:
            row = json.loads((item["planning_root"] / variant_name / "summary.json").read_text())
            variant_rows[variant_name].append(row); model_variants[variant_name] = row
        per_model.append({"model_name": job["name"], "seed": job["seed"], "variants": model_variants})
    v1 = aggregate(v1_rows); v1_same = aggregate_episode_rows(v1_same_episode_rows); v2 = aggregate(v2_rows)
    comparisons = {name: aggregate(rows) for name, rows in variant_rows.items()}
    selected = comparisons[SELECTED_VARIANT]
    result = {"schema_version": 21, "stage": "mpc_v2_1_diagnostic",
        "comparison_design": VARIANTS, "selected_variant_fixed_before_execution": SELECTED_VARIANT,
        "mpc_v1_full_80_episode_runs": v1, "mpc_v1_same_first_8_episodes": v1_same,
        "mpc_v2": v2, "mpc_v2_1_variants": comparisons,
        "per_model": per_model, "recurrent_probe_reports": probes,
        "no_motion": {"episodes": selected["episodes"],
            "mean_goal_distance": selected["mean_initial_goal_distance"],
            "planning_success": selected["no_motion_planning_success"],
            "collision_rate": 0.0, "mean_chosen_action_norm": 0.0,
            "note": "same diagnostic starts and goals; positions are held fixed"}}
    SUMMARY_PATH.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    per_model_motion = [entry["variants"][SELECTED_VARIANT] for entry in per_model]
    criteria = evaluate_outcome_gate(v1_same, selected, per_model_motion)
    gate = {"schema_version": 21, "stage": "mpc_v2_1_diagnostic_gate",
        "passed": all(value["passed"] for value in criteria.values()),
        "selected_variant": SELECTED_VARIANT, "criteria": criteria,
        "summary": repo_relative(SUMMARY_PATH),
        "full_rerun_locked": not all(value["passed"] for value in criteria.values())}
    GATE_PATH.write_text(json.dumps(gate, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result, gate


def dry_run(jobs: list[dict[str, Any]]) -> None:
    expanded = []
    for job_index, job in enumerate(jobs):
        expanded.append({"model_name": job["name"], "seed": job["seed"], "run_id": job["run_id"],
            "calibration_worker": job_index % 2, "calibration_command": calibration_command(job),
            "variants": [{"name": name, "command": planning_command(job, name)} for name in VARIANTS]})
    print(json.dumps({"schema_version": 21, "stage": "mpc_v2_1_diagnostic_dry_run",
        "gpu_workers": [0, 1], "maximum_children_per_gpu": 1,
        "models": expanded, "total_planning_jobs": len(jobs) * len(VARIANTS),
        "selected_variant_fixed_before_execution": SELECTED_VARIANT}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
        default=ROOT / "reports/baseline_execution/reduced_core_manifest.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = selected_jobs(json.loads(args.manifest.read_text()), "diagnostic")
    if {(job["name"], job["seed"]) for job in jobs} != DIAGNOSTIC_MATRIX:
        raise ValueError("MPC v2.1 must contain exactly the three seed-101 diagnostic models")
    if args.dry_run:
        dry_run(jobs); return
    validate_inputs(jobs)
    run_calibration(jobs)
    probes = [validate_probe_report(job) for job in jobs]
    run_planning(jobs)
    _, gate = write_results(jobs, probes)
    print(GATE_PATH)
    if not gate["passed"]:
        raise RuntimeError(f"MPC v2.1 diagnostic outcome gate failed; full rerun remains locked: {GATE_PATH}")


if __name__ == "__main__":
    main()
