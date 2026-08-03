#!/usr/bin/env python3
"""Calibrate a versioned coordinate probe using only frozen ID latent features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.data import LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset, WindowConfig, make_dataloader
from action_jepa.experiment import load_experiment_config, run_id, sha256_file
from action_jepa.probes import (FeatureBatch, FeatureSource, coordinate_error_distribution,
    extract_window_features, fit_calibrated_coordinate_probe, save_calibrated_coordinate_probe)
from action_jepa.training import EMASchedule, load_checkpoint
from train_experiment import build


def collect_features(model, config, split: str, source: FeatureSource, horizon: int,
                     checkpoint: Path, *, max_samples: int, num_workers: int) -> FeatureBatch:
    trajectories = ShardedTrajectoryDataset(config.data.dataset_root, split, validation_mode="metadata")
    dataset = SequenceWindowDataset(trajectories, WindowConfig(config.data.context_length, horizon,
        stride=config.data.stride, seed=config.runtime.seed))
    loader = make_dataloader(dataset, LoaderConfig(config.data.batch_size, num_workers,
        config.runtime.seed, False, False, False, False, "uniform_windows"))
    chunks = []
    collected = 0
    device = next(model.parameters()).device
    for batch in loader:
        moved = {key: value.to(device) for key, value in batch.items()}
        item = extract_window_features(model, moved, source, (horizon,), checkpoint=str(checkpoint),
            split=split, model_name=config.model.name, seed=config.runtime.seed)[horizon]
        if item is not None:
            remaining = max_samples - collected
            item.features = item.features[:remaining]
            item.coordinates = item.coordinates[:remaining]
            item.collisions = item.collisions[:remaining]
            chunks.append(item); collected += len(item.features)
        if collected >= max_samples:
            break
    if not chunks:
        raise ValueError(f"no {source.value} features available for {split} h{horizon}")
    first = chunks[0]
    metadata = first.metadata.__class__(**{**first.metadata.to_dict(), "sample_count": collected})
    return FeatureBatch(torch.cat([item.features for item in chunks]),
        torch.cat([item.coordinates for item in chunks]), torch.cat([item.collisions for item in chunks]), metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=100_000)
    parser.add_argument("--validation-samples", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dims", default="0,64,128")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"required checkpoint is absent: {args.checkpoint}")
    if args.train_samples <= 0 or args.validation_samples <= 0:
        raise ValueError("probe sample limits must be positive")
    probe_path = args.output_dir / "coordinate-calibrated-v2.pt"
    metrics_path = args.output_dir / "metrics.json"
    if (probe_path.exists() or metrics_path.exists()) and not args.overwrite:
        raise FileExistsError(f"calibrated v2 artifacts already exist: {args.output_dir}")
    config = load_experiment_config(args.config)
    device = torch.device(args.device or config.runtime.device)
    model = build(config).to(device)
    load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.eval(); args.output_dir.mkdir(parents=True, exist_ok=True)
    train = collect_features(model, config, "train_in_distribution", FeatureSource.ONLINE_OBSERVED, 1,
        args.checkpoint, max_samples=args.train_samples, num_workers=args.num_workers)
    validation_batches: dict[str, FeatureBatch] = {}
    validation_batches["observed_h1"] = collect_features(model, config, "val_normal",
        FeatureSource.ONLINE_OBSERVED, 1, args.checkpoint,
        max_samples=args.validation_samples, num_workers=args.num_workers)
    for horizon in (1, 5, 10, 20):
        validation_batches[f"recurrent_h{horizon}"] = collect_features(model, config, "val_normal",
            FeatureSource.RECURRENT_PREDICTED, horizon, args.checkpoint,
            max_samples=args.validation_samples, num_workers=args.num_workers)
    validation_sets = {name: (item.features, item.coordinates)
                       for name, item in validation_batches.items()}
    hidden_dims = tuple(int(value) for value in args.hidden_dims.split(",") if value.strip())
    fit = fit_calibrated_coordinate_probe(train.features, train.coordinates, validation_sets,
        hidden_dims=hidden_dims, epochs=args.epochs, learning_rate=args.learning_rate,
        batch_size=args.probe_batch_size, seed=config.runtime.seed)
    metadata = {"run_id": run_id(config), "checkpoint": str(args.checkpoint),
        "checkpoint_checksum": sha256_file(args.checkpoint), "train_split": "train_in_distribution",
        "selection_split": "val_normal", "train_feature_source": "online_observed",
        "selection_feature_sources": ["online_observed", "recurrent_predicted"],
        "ood_used": False, "planning_split_used": False}
    save_calibrated_coordinate_probe(probe_path, fit, metadata)
    distributions = {name: coordinate_error_distribution(fit.model, item.features, item.coordinates)
                     for name, item in validation_batches.items()}
    environment = ShardedTrajectoryDataset(config.data.dataset_root, "val_normal",
        validation_mode="metadata").manifest["config"]
    success_radius = 0.08
    doorway = environment["ranges"]["train"]["doorway_width"]
    observed = distributions["observed_h1"]
    warnings = []
    if observed["mean"] >= success_radius:
        warnings.append("observed mean coordinate error is at least the 0.08 success radius")
    if observed["mean"] >= doorway["low"]:
        warnings.append("observed mean coordinate error is at least the minimum train-ID doorway width")
    results = {"schema_version": 2, "protocol": "coordinate_calibration_v2",
        **metadata, "probe": str(probe_path), "selection_metric": fit.selection_metric,
        "selection_definition": "mean val_normal Euclidean error across observed h1 and recurrent h1/h5/h10/h20",
        "candidate_hidden_dims": list(hidden_dims), "selected_hidden_dim": fit.model.hidden_dim,
        "candidates": fit.candidates, "error_distributions": distributions,
        "reference_scales": {"success_radius": success_radius, "train_doorway_width": doorway},
        "warnings": warnings, "train_samples": len(train.features),
        "validation_samples": {name: len(item.features) for name, item in validation_batches.items()}}
    metrics_path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(metrics_path)


if __name__ == "__main__":
    main()
