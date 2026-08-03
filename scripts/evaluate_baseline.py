#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from action_jepa.data import LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset, WindowConfig, make_dataloader
from action_jepa.evaluation import evaluate_rollout
from action_jepa.training import EMASchedule, load_checkpoint
from train_baseline import build_model


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False); raw = payload["resolved_config"]
    model = build_model(raw); load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    data = raw["data"]; root = args.dataset_root or Path(data["dataset_root"])
    window = WindowConfig(**{**data["window"], "allowed_horizons": tuple(data["window"].get("allowed_horizons", [1]))})
    dataset = SequenceWindowDataset(ShardedTrajectoryDataset(root, data["split"]), window)
    loader = make_dataloader(dataset, LoaderConfig(**{**data["loader"], "shuffle": False, "drop_last": False}))
    result = evaluate_rollout(model, next(iter(loader)))
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output: args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__": main()
