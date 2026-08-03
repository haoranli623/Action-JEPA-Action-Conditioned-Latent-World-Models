#!/usr/bin/env python3
"""Narrow reduced-workflow probes: observed ceiling and recurrent predictions."""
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
from action_jepa.probes import (FeatureBatch, FeatureSource, collision_metrics, coordinate_metrics,
    extract_window_features, fit_collision_probe, fit_coordinate_probe)
from action_jepa.training import EMASchedule, load_checkpoint
from train_experiment import build


def collect(model, config, split: str, source: FeatureSource, horizon: int, checkpoint: Path):
    trajectories = ShardedTrajectoryDataset(config.data.dataset_root, split, validation_mode="metadata")
    if trajectories.manifest["splits"][split]["episode_length"] < config.data.context_length + horizon - 1:
        return None
    dataset = SequenceWindowDataset(trajectories, WindowConfig(config.data.context_length, horizon,
        stride=config.data.stride, seed=config.runtime.seed))
    loader = make_dataloader(dataset, LoaderConfig(config.data.batch_size, 0, config.runtime.seed,
        False, False, False, False, "uniform_windows"))
    chunks = []
    for batch in loader:
        device = next(model.parameters()).device
        moved = {key: value.to(device) for key, value in batch.items()}
        item = extract_window_features(model, moved, source, (horizon,), checkpoint=str(checkpoint),
            split=split, model_name=config.model.name, seed=config.runtime.seed)[horizon]
        if item is not None: chunks.append(item)
    if not chunks: return None
    first = chunks[0]
    metadata = first.metadata.__class__(**{**first.metadata.to_dict(),
        "sample_count": sum(len(item.features) for item in chunks)})
    return FeatureBatch(torch.cat([item.features for item in chunks]),
        torch.cat([item.coordinates for item in chunks]), torch.cat([item.collisions for item in chunks]), metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"required checkpoint is absent: {args.checkpoint}")
    config = load_experiment_config(args.config)
    model = build(config).to(config.runtime.device)
    load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.eval(); args.output_dir.mkdir(parents=True, exist_ok=True)
    train = collect(model, config, "train_in_distribution", FeatureSource.ONLINE_OBSERVED, 1, args.checkpoint)
    if train is None: raise ValueError("online-observed training features are unavailable")
    coordinate = fit_coordinate_probe(train.features, train.coordinates, epochs=config.probes.epochs,
        learning_rate=config.probes.learning_rate, seed=config.runtime.seed)
    collision = fit_collision_probe(train.features, train.collisions, epochs=config.probes.epochs,
        learning_rate=config.probes.learning_rate, seed=config.runtime.seed)
    coordinate_path = args.output_dir / "coordinate-online_observed.pt"
    collision_path = args.output_dir / "collision-online_observed.pt"
    torch.save(coordinate.model.state_dict(), coordinate_path); torch.save(collision.model.state_dict(), collision_path)
    results = {"schema_version": 1, "protocol": "reduced_observed_to_recurrent",
        "run_id": run_id(config), "checkpoint": str(args.checkpoint),
        "checkpoint_checksum": sha256_file(args.checkpoint),
        "probe_train_source": "online_observed", "teacher_forced_used": False,
        "target_observed_grid_used": False, "coordinate_probe": str(coordinate_path),
        "collision_probe": str(collision_path), "rows": []}
    for horizon in config.evaluation.horizons:
        for split in config.evaluation.splits:
            for source in (FeatureSource.ONLINE_OBSERVED, FeatureSource.RECURRENT_PREDICTED):
                value = collect(model, config, split, source, horizon, args.checkpoint)
                row = {"split": split, "horizon": horizon, "feature_source": source.value,
                       "status": "available" if value else "unavailable"}
                if value:
                    row.update({"effective_sample_count": len(value.features),
                        "coordinate": coordinate_metrics(coordinate.model, value.features, value.coordinates),
                        "collision": collision_metrics(collision.model, value.features, value.collisions),
                        "feature_metadata": value.metadata.to_dict()})
                results["rows"].append(row)
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()
