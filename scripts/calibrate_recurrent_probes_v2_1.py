#!/usr/bin/env python3
"""Fit versioned coordinate and collision heads on frozen recurrent latents."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.data import ShardedTrajectoryDataset
from action_jepa.experiment import load_experiment_config, run_id, sha256_file
from action_jepa.probes import (FeatureSource, collision_risk_metrics,
    coordinate_error_distribution, fit_calibrated_collision_probe,
    fit_calibrated_coordinate_probe, save_calibrated_collision_probe,
    save_calibrated_coordinate_probe)
from action_jepa.training import EMASchedule, load_checkpoint
from calibrate_coordinate_probe import collect_features
from train_experiment import build

HORIZONS = (1, 5, 10, 20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-samples-per-horizon", type=int, default=25_000)
    parser.add_argument("--validation-samples-per-horizon", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--coordinate-hidden-dims", default="0,64,128")
    parser.add_argument("--collision-hidden-dims", default="0,64")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"required checkpoint is absent: {args.checkpoint}")
    coordinate_path = args.output_dir / "coordinate-recurrent-v2_1.pt"
    collision_path = args.output_dir / "collision-recurrent-v2_1.pt"
    metrics_path = args.output_dir / "metrics.json"
    if any(path.exists() for path in (coordinate_path, collision_path, metrics_path)):
        raise FileExistsError(f"recurrent v2.1 probe artifacts already exist: {args.output_dir}")
    config = load_experiment_config(args.config)
    device = torch.device(args.device or config.runtime.device)
    model = build(config).to(device)
    load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.eval(); args.output_dir.mkdir(parents=True, exist_ok=True)
    train_batches = {horizon: collect_features(model, config, "train_in_distribution",
        FeatureSource.RECURRENT_PREDICTED, horizon, args.checkpoint,
        max_samples=args.train_samples_per_horizon, num_workers=args.num_workers)
        for horizon in HORIZONS}
    validation_batches = {horizon: collect_features(model, config, "val_normal",
        FeatureSource.RECURRENT_PREDICTED, horizon, args.checkpoint,
        max_samples=args.validation_samples_per_horizon, num_workers=args.num_workers)
        for horizon in HORIZONS}
    train_features = torch.cat([train_batches[h].features for h in HORIZONS])
    train_coordinates = torch.cat([train_batches[h].coordinates for h in HORIZONS])
    train_collisions = torch.cat([train_batches[h].collisions for h in HORIZONS])
    coordinate_validation = {f"recurrent_h{h}":
        (validation_batches[h].features, validation_batches[h].coordinates) for h in HORIZONS}
    collision_validation = {f"recurrent_h{h}":
        (validation_batches[h].features, validation_batches[h].collisions) for h in HORIZONS}
    coordinate_fit = fit_calibrated_coordinate_probe(train_features, train_coordinates,
        coordinate_validation,
        hidden_dims=tuple(int(value) for value in args.coordinate_hidden_dims.split(",") if value.strip()),
        epochs=args.epochs, learning_rate=args.learning_rate,
        batch_size=args.probe_batch_size, seed=config.runtime.seed)
    collision_fit = fit_calibrated_collision_probe(train_features, train_collisions,
        collision_validation,
        hidden_dims=tuple(int(value) for value in args.collision_hidden_dims.split(",") if value.strip()),
        epochs=args.epochs, learning_rate=args.learning_rate,
        batch_size=args.probe_batch_size, seed=config.runtime.seed)
    metadata = {"run_id": run_id(config), "checkpoint": str(args.checkpoint),
        "checkpoint_checksum": sha256_file(args.checkpoint), "train_split": "train_in_distribution",
        "selection_split": "val_normal", "train_feature_source": "recurrent_predicted",
        "selection_feature_source": "recurrent_predicted", "horizons": list(HORIZONS),
        "ood_used": False, "planning_split_used": False, "world_model_frozen": True}
    save_calibrated_coordinate_probe(coordinate_path, coordinate_fit, metadata)
    save_calibrated_collision_probe(collision_path, collision_fit, metadata)
    coordinate_errors = {name: coordinate_error_distribution(coordinate_fit.model, features, targets)
        for name, (features, targets) in coordinate_validation.items()}
    collision_metrics = {name: collision_risk_metrics(collision_fit.model, features, labels)
        for name, (features, labels) in collision_validation.items()}
    manifest = ShardedTrajectoryDataset(config.data.dataset_root, "val_normal",
        validation_mode="metadata").manifest["config"]
    doorway = manifest["ranges"]["train"]["doorway_width"]
    warnings = []
    for horizon in HORIZONS:
        error = coordinate_errors[f"recurrent_h{horizon}"]["mean"]
        if error >= 0.08:
            warnings.append(f"recurrent h{horizon} mean coordinate error is at least the success radius")
        if error >= doorway["low"]:
            warnings.append(f"recurrent h{horizon} mean coordinate error is at least the minimum doorway width")
    results = {"schema_version": 21, "protocol": "recurrent_probe_calibration_v2_1",
        **metadata, "coordinate_probe": str(coordinate_path), "collision_probe": str(collision_path),
        "coordinate_selection_metric": coordinate_fit.selection_metric,
        "collision_selection_metric": collision_fit.selection_metric,
        "coordinate_selection_definition": "mean val_normal recurrent Euclidean error across h1/h5/h10/h20",
        "collision_selection_definition": "mean val_normal recurrent unweighted BCE across h1/h5/h10/h20",
        "coordinate_selected_hidden_dim": coordinate_fit.model.hidden_dim,
        "collision_selected_hidden_dim": collision_fit.model.hidden_dim,
        "coordinate_candidates": coordinate_fit.candidates,
        "collision_candidates": collision_fit.candidates,
        "coordinate_error_distributions": coordinate_errors,
        "collision_metrics": collision_metrics,
        "reference_scales": {"success_radius": 0.08, "train_doorway_width": doorway},
        "warnings": warnings,
        "train_samples": {f"h{h}": len(train_batches[h].features) for h in HORIZONS},
        "validation_samples": {f"h{h}": len(validation_batches[h].features) for h in HORIZONS}}
    metrics_path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(metrics_path)


if __name__ == "__main__":
    main()
