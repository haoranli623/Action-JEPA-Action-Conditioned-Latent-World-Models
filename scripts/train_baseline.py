#!/usr/bin/env python3
"""Run a small configured MLP/GRU JEPA baseline."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset, WindowConfig, make_dataloader
from action_jepa.models import GRUDynamics, JEPA, MLPDynamics, SmallConvEncoder, parameter_count
from action_jepa.training import EMASchedule, JSONLLogger, LossConfig, Trainer, load_checkpoint, save_checkpoint


def build_model(raw: dict) -> JEPA:
    encoder = raw["model"]["encoder"]
    dynamics = raw["model"]["dynamics"]
    visual = SmallConvEncoder(input_channels=encoder["input_channels"], latent_dim=encoder["latent_dim"],
                              base_channels=encoder["base_channels"], normalization=encoder["normalization"],
                              seed=raw["seed"])
    if dynamics["type"] == "gru":
        predictor = GRUDynamics(encoder["latent_dim"], raw["model"]["action_dim"], dynamics["hidden_dim"],
                                dynamics["action_embedding_dim"], raw["seed"] + 1)
    elif dynamics["type"] in ("mlp_action_conditioned", "mlp_action_agnostic"):
        predictor = MLPDynamics(encoder["latent_dim"], raw["model"]["action_dim"], dynamics["hidden_dim"],
                                dynamics["type"] == "mlp_action_conditioned", dynamics["action_embedding_dim"], raw["seed"] + 1)
    else:
        raise ValueError(f"unknown dynamics type: {dynamics['type']}")
    return JEPA(visual, predictor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    raw = load_json_config(args.config)
    seed = int(raw["seed"]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dataset_root = args.dataset_root or Path(raw["data"]["dataset_root"])
    output = args.output_dir or Path(raw["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.json").write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    window = WindowConfig(**{**raw["data"]["window"], "allowed_horizons": tuple(raw["data"]["window"].get("allowed_horizons", [1]))})
    loader_raw = raw["data"]["loader"]
    trajectories = ShardedTrajectoryDataset(dataset_root, raw["data"]["split"])
    dataset = SequenceWindowDataset(trajectories, window)
    loader = make_dataloader(dataset, LoaderConfig(**loader_raw))
    model = build_model(raw)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=raw["optimizer"]["learning_rate"],
                                  weight_decay=raw["optimizer"]["weight_decay"])
    scheduler_raw = raw.get("scheduler", {"type": "none"})
    if scheduler_raw["type"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(scheduler_raw.get("total_steps", raw["max_steps"])))
    elif scheduler_raw["type"] == "none":
        scheduler = None
    else:
        raise ValueError(f"unknown scheduler type: {scheduler_raw['type']}")
    schedule_raw = raw["ema"]
    ema = EMASchedule(schedule_raw["base_momentum"], schedule_raw["final_momentum"], schedule_raw["total_steps"])
    loss = LossConfig(**raw["loss"])
    trainer = Trainer(model, optimizer, ema, loss, scheduler=scheduler,
                      gradient_clip=raw["gradient_clip"], device=raw["device"])
    if args.resume:
        trainer.state, _ = load_checkpoint(args.resume, model, optimizer, scheduler, ema)
    logger = JSONLLogger(output / "metrics.jsonl")
    iterator = iter(loader)
    for _ in range(raw["max_steps"]):
        try:
            batch = next(iterator)
        except StopIteration:
            trainer.state.epoch += 1; iterator = iter(loader); batch = next(iterator)
        logger.log(trainer.step(batch, raw["rollout_mode"]))
    validation_loader = make_dataloader(dataset, LoaderConfig(**{**loader_raw, "shuffle": False, "drop_last": False}))
    previous_best = trainer.state.best_validation_loss
    for validation_batch in validation_loader:
        logger.log(trainer.validate_batch(validation_batch, raw["rollout_mode"]))
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True,
                                    capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    save_checkpoint(output / "last.pt", model, optimizer, scheduler, ema, trainer.state, raw, git_commit,
                    raw["data"].get("normalization_path"), "metrics.jsonl")
    if trainer.state.best_validation_loss < previous_best:
        save_checkpoint(output / "best.pt", model, optimizer, scheduler, ema, trainer.state, raw, git_commit,
                        raw["data"].get("normalization_path"), "metrics.jsonl")
    print(json.dumps({"checkpoint": str(output / "last.pt"), "steps": trainer.state.step,
                      "online_parameters": parameter_count(model.online_encoder),
                      "dynamics_parameters": parameter_count(model.dynamics)}, sort_keys=True))


if __name__ == "__main__":
    main()
