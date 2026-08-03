"""Strict result aggregation without zero filling."""

from __future__ import annotations
import csv, json, statistics
from pathlib import Path
from typing import Any
from .schema import validate_result


def aggregate_results(paths: list[str | Path]) -> dict[str, Any]:
    rows = []
    for path in paths:
        value = json.loads(Path(path).read_text()); validate_result(value); value["source"] = str(path); rows.append(value)
    groups: dict[tuple, list[dict]] = {}
    failed, missing = [], []
    for row in rows:
        if row["status"] == "failed": failed.append(row["run_id"])
        if row["status"] == "unavailable": missing.append((row["run_id"], row["split"], row["horizon"]))
        groups.setdefault((row["model_name"], row["split"], row["horizon"]), []).append(row)
    summaries = []
    for key, items in sorted(groups.items()):
        metrics = [item["rollout"].get("latent_mse") for item in items if item["rollout"].get("latent_mse") is not None]
        summaries.append({"model_name": key[0], "split": key[1], "horizon": key[2], "runs": len(items),
                          "latent_mse_mean": statistics.mean(metrics) if metrics else None,
                          "latent_mse_std": statistics.stdev(metrics) if len(metrics) > 1 else None,
                          "sources": [item["source"] for item in items]})
    return {"schema_version": 1, "summaries": summaries, "failed_runs": sorted(set(failed)), "missing": missing}


def write_aggregation(summary: dict, csv_path: str | Path, markdown_path: str | Path) -> None:
    fields = ("model_name", "split", "horizon", "runs", "latent_mse_mean", "latent_mse_std")
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in summary["summaries"]: writer.writerow({key: row[key] for key in fields})
    lines = ["# Experiment results", "", "Correctness artifacts; not research claims.", "",
             "| Model | Split | Horizon | Runs | Latent MSE mean | std |", "|---|---|---:|---:|---:|---:|"]
    for row in summary["summaries"]:
        lines.append(f"| {row['model_name']} | {row['split']} | {row['horizon']} | {row['runs']} | {row['latent_mse_mean']} | {row['latent_mse_std']} |")
    if summary["missing"]: lines += ["", f"Missing/unavailable entries: {len(summary['missing'])}."]
    Path(markdown_path).write_text("\n".join(lines) + "\n")
