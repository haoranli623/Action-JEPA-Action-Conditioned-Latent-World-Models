#!/usr/bin/env python3
"""Standardized full-split, multi-horizon recurrent evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.data import LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset, WindowConfig, make_dataloader
from action_jepa.evaluation import ResultRow, evaluate_full_split
from action_jepa.experiment import experiment_id, load_experiment_config, run_id
from action_jepa.training import EMASchedule, load_checkpoint
from train_experiment import build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-cases", type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"required checkpoint is absent: {args.checkpoint}")
    config = load_experiment_config(args.config)
    device = torch.device(config.runtime.device)
    model = build(config).to(device)
    state, _ = load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    parameter_counts = {"trainable": sum(value.numel() for value in model.trainable_parameters()),
                        "total_including_target": sum(value.numel() for value in model.parameters())}
    for split in config.evaluation.splits:
        trajectories = ShardedTrajectoryDataset(config.data.dataset_root, split, validation_mode="metadata")
        episode_length = int(trajectories.manifest["splits"][split]["episode_length"])
        maximum = min(config.data.prediction_horizon, episode_length - config.data.context_length + 1)
        window = WindowConfig(config.data.context_length, maximum, stride=config.data.stride,
                              seed=config.runtime.seed)
        dataset = SequenceWindowDataset(trajectories, window)
        loader = make_dataloader(dataset, LoaderConfig(config.data.batch_size, 0, config.runtime.seed,
            False, False, False, False, "uniform_windows"))
        progress_path = args.output_dir / "progress" / f"{split}.jsonl"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text("")

        def progress(row: dict) -> None:
            with progress_path.open("a") as handle:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

        summary = evaluate_full_split(model, loader, tuple(config.evaluation.horizons), device,
            config.runtime.seed, True, progress, args.failure_cases)
        summary.update({"experiment_id": experiment_id(config), "run_id": run_id(config),
            "model_name": config.model.name, "seed": config.runtime.seed, "split": split,
            "checkpoint_step": state.step, "checkpoint": str(args.checkpoint),
            "parameter_count": parameter_counts, "num_windows": len(dataset),
            "episode_boundaries_crossed": False})
        (args.output_dir / f"{split}-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
        for horizon in config.evaluation.horizons:
            metrics = summary["horizons"][str(horizon)]
            available = metrics["status"] == "available"
            row = ResultRow(experiment_id(config), run_id(config), config.model.name,
                config.runtime.seed, split, state.step, horizon,
                status="available" if available else "unavailable",
                loss=({"prediction_loss": metrics["prediction_loss"],
                       "effective_valid_targets": metrics["effective_valid_targets"]} if available else {}),
                rollout=({key: value for key, value in metrics.items()
                          if key not in {"status", "prediction_loss"}} if available else {}),
                action_sensitivity=summary["action_sensitivity"] or {},
                efficiency={**summary["efficiency"], **parameter_counts,
                            "num_batches": summary["num_batches"]},
                provenance={"checkpoint": str(args.checkpoint), "aggregation": "dataset_mean",
                            "progress_log": str(progress_path)})
            (args.output_dir / f"{split}-h{horizon}.json").write_text(
                json.dumps(row.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
