#!/usr/bin/env python3
"""Select development LRs from held-out ID validation and freeze core configs."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from action_jepa.experiment import load_experiment_config, run_id

REQUIRED_GROUPS = ("mlp", "gru", "transformer", "research_transformer")
EXPECTED_GRID = (1e-4, 3e-4, 1e-3)
CRITERION = "minimum dataset-mean total_loss on val_normal across validation rounds"
TIE_RELATIVE_TOLERANCE = 0.01
TIE_ABSOLUTE_TOLERANCE = 1e-8


def _run_root(config: Any) -> Path:
    return Path(config.checkpointing.output_root) / config.experiment.name / run_id(config)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def collect_candidates(manifest: dict[str, Any], root: Path = ROOT) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    candidates = {group: [] for group in REQUIRED_GROUPS}
    rejected: list[dict[str, Any]] = []
    for job in manifest.get("jobs", []):
        group = job.get("family")
        reason = None
        if group not in candidates:
            reason = "unexpected architecture group"
        elif job.get("status") not in {"completed", "skipped_completed"}:
            reason = f"job status is {job.get('status', 'missing')}"
        elif job.get("exit_code") != 0:
            reason = f"nonzero exit_code {job.get('exit_code')}"
        try:
            config = load_experiment_config(root / job["config"])
        except Exception as error:
            rejected.append({"run_id": job.get("run_id"), "group": group, "reason": f"invalid config: {error}"})
            continue
        output = _run_root(config)
        if reason is None and job.get("run_id") != run_id(config):
            reason = "manifest run_id does not match resolved config"
        if reason is None and config.runtime.seed != 101:
            reason = "not the development seed 101"
        if reason is None and config.validation.split != "val_normal":
            reason = f"selection split is {config.validation.split}, not val_normal"
        if reason is None and not (output / "COMPLETED").exists():
            reason = "missing COMPLETED marker"
        summary_path = output / "run_summary.json"
        metrics_path = output / "metrics/train.jsonl"
        summaries: list[dict[str, Any]] = []
        if reason is None and summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary.get("validation_split") != "val_normal" or not summary.get("selection_eligible"):
                reason = "run summary is not val_normal selection-eligible"
            elif summary.get("nan_or_inf_detected"):
                reason = "run summary reports NaN/Inf"
        if reason is None:
            if not metrics_path.exists():
                reason = "missing structured training metrics"
            else:
                rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
                summaries = [row for row in rows if row.get("split") == "validation"
                             and row.get("validation_split") == "val_normal"
                             and row.get("aggregation") == "dataset_mean" and _finite(row.get("total_loss"))]
                if not summaries:
                    reason = "missing finite dataset-mean val_normal metric"
        if reason is not None:
            rejected.append({"run_id": job.get("run_id"), "group": group, "reason": reason})
            continue
        best = min(summaries, key=lambda row: (float(row["total_loss"]), int(row.get("step", 0))))
        run_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        candidates[group].append({"learning_rate": config.optimizer.learning_rate,
            "validation_loss": float(best["total_loss"]), "metric_step": int(best.get("step", 0)),
            "run_id": job["run_id"], "status": job["status"], "exit_code": job.get("exit_code", 0),
            "validation_split": "val_normal", "checkpoint_path": run_summary.get("checkpoint_path"),
            "training_loss": run_summary.get("training_loss"), "latent_prediction_metrics": run_summary.get("latent_prediction_metrics"),
            "action_sensitivity": run_summary.get("action_sensitivity"),
            "throughput_samples_per_second": run_summary.get("throughput_samples_per_second"),
            "peak_gpu_memory_bytes": run_summary.get("peak_gpu_memory_bytes"), "nan_or_inf_detected": False})
    return candidates, rejected


def select_learning_rates(manifest: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    candidates, rejected = collect_candidates(manifest, root)
    selections: dict[str, Any] = {}; selected: dict[str, float] = {}; warnings: list[str] = []
    terminal={"completed","skipped_completed","failed"}
    jobs_accounted=len(manifest.get("jobs",[]))==12 and all(job.get("status") in terminal for job in manifest.get("jobs",[]))
    manifest_grids={group:[] for group in REQUIRED_GROUPS}
    for job in manifest.get("jobs",[]):
        if job.get("family") in manifest_grids:
            try:manifest_grids[job["family"]].append(load_experiment_config(root/job["config"]).optimizer.learning_rate)
            except Exception:pass
    grid_valid=all(sorted(values)==list(EXPECTED_GRID) for values in manifest_grids.values())
    if not jobs_accounted:warnings.append("development manifest does not account for exactly 12 terminal jobs; selection is incomplete")
    if not grid_valid:warnings.append("development manifest does not contain the declared three-LR grid for every group; selection is incomplete")
    for group in REQUIRED_GROUPS:
        ranked = sorted(candidates[group], key=lambda item: (item["validation_loss"], item["learning_rate"], item["run_id"]))
        if not ranked:
            warnings.append(f"{group}: no learning rate selected because all trials failed or were ineligible")
            continue
        winner = ranked[0]; runner_up = ranked[1] if len(ranked) > 1 else None
        grid = list(EXPECTED_GRID)
        group_warnings=[]
        if winner["learning_rate"] in {grid[0], grid[-1]}:
            message=f"{group}: selected LR {winner['learning_rate']:g} is at the {'lowest' if winner['learning_rate']==grid[0] else 'highest'} tested grid edge"
            group_warnings.append(message);warnings.append(message)
        effectively_tied=False
        if runner_up is not None:
            difference=runner_up["validation_loss"]-winner["validation_loss"]
            threshold=max(TIE_ABSOLUTE_TOLERANCE,TIE_RELATIVE_TOLERANCE*max(abs(winner["validation_loss"]),TIE_ABSOLUTE_TOLERANCE))
            effectively_tied=difference <= threshold
            if effectively_tied:
                message=f"{group}: winner and runner-up are effectively tied (delta={difference:.6g}, threshold={threshold:.6g})"
                group_warnings.append(message);warnings.append(message)
        selected[group]=winner["learning_rate"]
        selections[group]={"winner":winner,"runner_up":runner_up,"effectively_tied":effectively_tied,
                           "tested_grid":grid,"warnings":group_warnings}
    complete=set(selected)==set(REQUIRED_GROUPS) and jobs_accounted and grid_valid
    return {"schema_version":2,"stage":"dev_trials","selection_complete":complete,"criterion":CRITERION,
        "deterministic_tie_break":"lower validation loss, then lower learning rate, then lexical run_id",
        "effective_tie_rule":{"relative_tolerance":TIE_RELATIVE_TOLERANCE,"absolute_tolerance":TIE_ABSOLUTE_TOLERANCE},
        "selection_split":"val_normal","ood_metrics_used":False,"jobs_accounted":jobs_accounted,"grid_valid":grid_valid,"required_groups":list(REQUIRED_GROUPS),
        "selected":selected,"selections":selections,"candidates":candidates,"rejected_jobs":rejected,"warnings":warnings}


def write_summary(result: dict[str, Any], path: Path, manifest: dict[str, Any]) -> None:
    lines=["# Development learning-rate trial summary","",f"Status: **{'complete' if result['selection_complete'] else 'incomplete'}**","",
           f"Criterion: {result['criterion']}.","","Only `val_normal` is eligible; no OOD metric is used for selection.","",
           f"Manifest jobs: {len(manifest.get('jobs',[]))}; rejected/ineligible: {len(result['rejected_jobs'])}.","","| Group | Selected LR | Winning loss | Runner-up LR | Runner-up loss |","|---|---:|---:|---:|---:|"]
    for group in REQUIRED_GROUPS:
        value=result["selections"].get(group)
        if value is None:lines.append(f"| {group} | not selected | - | - | - |")
        else:
            winner=value["winner"];runner=value["runner_up"] or {}
            lines.append(f"| {group} | {winner['learning_rate']:.6g} | {winner['validation_loss']:.8g} | {runner.get('learning_rate','-')} | {runner.get('validation_loss','-')} |")
    lines += ["","## Warnings",""] + ([f"- {item}" for item in result["warnings"]] or ["- None."])
    lines += ["","Failed or ineligible jobs are excluded. A group with no eligible successful trial receives no selection and prevents core-config freezing.",""]
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text("\n".join(lines))


def freeze_core_configs(output: Path, result: dict[str, Any]) -> list[str]:
    command=[sys.executable,str(ROOT/"scripts/prepare_baseline_execution.py"),"--stage","core","--selected-learning-rates",str(output)]
    subprocess.run(command,cwd=ROOT,check=True)
    manifest=json.loads((ROOT/"reports/baseline_execution/core_manifest.json").read_text())
    return [job["config"] for job in manifest["jobs"]]


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--summary",type=Path,default=ROOT/"reports/baseline_execution/dev_trial_summary.md");args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text());result=select_learning_rates(manifest)
    write_summary(result,args.summary,manifest)
    if not result["selection_complete"]:raise SystemExit("development selection incomplete; core configs were not frozen")
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    result["frozen_core_configs"]=freeze_core_configs(args.output,result)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()
