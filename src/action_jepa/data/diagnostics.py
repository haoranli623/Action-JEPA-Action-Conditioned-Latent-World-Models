"""Deterministic dataset and window-composition diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import SequenceWindowDataset, WindowConfig
from .trajectories import ShardedTrajectoryDataset


def _distribution(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {key: 0.0 for key in ("min", "mean", "std", "p50", "p95", "max")}
    return {
        "min": float(values.min()), "mean": float(values.mean()), "std": float(values.std()),
        "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def summarize_dataset(dataset: ShardedTrajectoryDataset, windows: list[WindowConfig] | None = None) -> dict[str, Any]:
    actions, executed, lengths, layouts = [], [], [], []
    collisions = crossings = transitions = 0
    for record in dataset:
        magnitude = np.linalg.norm(record.commanded_actions, axis=-1)
        executed_magnitude = np.linalg.norm(record.executed_displacements, axis=-1)
        actions.append(magnitude); executed.append(executed_magnitude)
        lengths.append(len(record.commanded_actions)); layouts.append(record.layout)
        collisions += int(record.collision_flags.sum()); transitions += len(record.collision_flags)
        axis = 0 if int(round(float(record.layout[0]))) == 0 else 1
        rooms = record.states[:, axis] >= record.layout[1]
        crossings += int(np.count_nonzero(rooms[1:] != rooms[:-1]))
    layout_array = np.asarray(layouts)
    summary: dict[str, Any] = {
        "split": dataset.split, "num_trajectories": len(dataset), "num_transitions": transitions,
        "collision_rate": collisions / transitions if transitions else 0.0,
        "room_transition_rate": crossings / transitions if transitions else 0.0,
        "doorway_crossing_rate": crossings / transitions if transitions else 0.0,
        "action_magnitude": _distribution(np.concatenate(actions) if actions else np.array([])),
        "executed_displacement_magnitude": _distribution(np.concatenate(executed) if executed else np.array([])),
        "episode_length": _distribution(np.asarray(lengths)),
        "layout": {
            "wall_position": _distribution(layout_array[:, 1] if len(layout_array) else np.array([])),
            "doorway_center": _distribution(layout_array[:, 3] if len(layout_array) else np.array([])),
            "doorway_width": _distribution(layout_array[:, 4] if len(layout_array) else np.array([])),
        },
        "manifest_ranges": dataset.manifest["config"]["ranges"],
        "windows": [], "padded_sample_percentage": 0.0,
    }
    for config in windows or []:
        window_dataset = SequenceWindowDataset(dataset, config)
        flags = [window_dataset.window_flags(index) for index in range(len(window_dataset))]
        horizons = [window_dataset._horizon(index) for index in range(len(window_dataset))]
        padded = sum(config.maximum_horizon - horizon for horizon in horizons)
        potential = 0
        minimum_horizon = min(config.allowed_horizons) if config.horizon_mode == "random" else config.prediction_horizon
        for record in dataset:
            needed = config.context_length + minimum_horizon - 1
            potential += max(0, (len(record.commanded_actions) - needed) // config.stride + 1)
        summary["windows"].append({
            "context_length": config.context_length, "maximum_horizon": config.maximum_horizon,
            "stride": config.stride, "num_valid_windows": len(window_dataset),
            "discarded_trajectory_percentage": 100.0 * window_dataset.discarded_trajectories / max(1, len(dataset)),
            "discarded_window_percentage": 100.0 * (potential - len(window_dataset)) / max(1, potential),
            "padded_target_percentage": 100.0 * padded / max(1, len(window_dataset) * config.maximum_horizon),
            "collision_window_rate": sum(flag[0] for flag in flags) / max(1, len(flags)),
            "doorway_crossing_window_rate": sum(flag[1] for flag in flags) / max(1, len(flags)),
        })
    return summary


def write_summary(summary: dict[str, Any], json_path: str | Path, markdown_path: str | Path) -> None:
    Path(json_path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"# Dataset summary: {summary['split']}", "", f"- Trajectories: {summary['num_trajectories']}",
             f"- Transitions: {summary['num_transitions']}", f"- Collision rate: {summary['collision_rate']:.6f}",
             f"- Doorway/room-transition rate: {summary['doorway_crossing_rate']:.6f}", "", "## Windows", ""]
    if summary["windows"]:
        lines += ["| Context | Horizon | Stride | Valid windows | Discarded trajectories |", "|---:|---:|---:|---:|---:|"]
        for item in summary["windows"]:
            lines.append(f"| {item['context_length']} | {item['maximum_horizon']} | {item['stride']} | {item['num_valid_windows']} | {item['discarded_trajectory_percentage']:.2f}% |")
    else:
        lines.append("No window configurations requested.")
    Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
