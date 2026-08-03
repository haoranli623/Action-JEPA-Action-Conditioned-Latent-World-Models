#!/usr/bin/env python3
"""Closed-loop latent random-shooting MPC on val_planning."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from action_jepa.data import ShardedTrajectoryDataset
from action_jepa.envs import EnvironmentConfig, Layout, TwoRoomEnv
from action_jepa.experiment import load_experiment_config, run_id
from action_jepa.planning import latent_random_shooting
from action_jepa.training import EMASchedule, load_checkpoint
from train_experiment import build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--coordinate-probe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=256)
    parser.add_argument("--planning-horizon", type=int, default=20)
    parser.add_argument("--max-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--success-distance", type=float, default=0.08)
    args = parser.parse_args()
    for label, path in (("checkpoint", args.checkpoint), ("coordinate probe", args.coordinate_probe)):
        if not path.is_file(): raise FileNotFoundError(f"required {label} is absent: {path}")
    config = load_experiment_config(args.config)
    model = build(config).to(config.runtime.device)
    load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.eval()
    coordinate_probe = torch.nn.Linear(config.model.latent_dim, 2).to(config.runtime.device)
    coordinate_probe.load_state_dict(torch.load(args.coordinate_probe, map_location=config.runtime.device,
                                                  weights_only=True))
    coordinate_probe.eval()
    trajectories = ShardedTrajectoryDataset(config.data.dataset_root, "val_planning")
    env_raw = dict(trajectories.manifest["config"]["environment"])
    env_raw["resolution"] = tuple(env_raw["resolution"]); env_raw["world_bounds"] = tuple(env_raw["world_bounds"])
    environment_config = EnvironmentConfig(**env_raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output_dir / "episodes.jsonl"; episodes_path.write_text("")
    rows = []; started = time.perf_counter()
    for episode_index in range(min(args.max_episodes, len(trajectories))):
        record = trajectories[episode_index]
        if not np.isfinite(record.goal).all(): raise ValueError(f"planning episode {episode_index} has no finite goal")
        layout = Layout("vertical" if int(round(float(record.layout[0]))) == 0 else "horizontal",
                        *(float(value) for value in record.layout[1:]))
        env = TwoRoomEnv(environment_config, layout)
        context_length = config.data.context_length
        env.reset(seed=int(record.episode_seed), position=record.states[context_length - 1])
        observations = [value.copy() for value in record.observations[:context_length]]
        collisions = 0; planning_seconds = 0.0; steps = 0
        for step in range(args.max_steps):
            distance = float(np.linalg.norm(env.get_state().position - record.goal))
            if distance <= args.success_distance: break
            context = torch.from_numpy(np.stack(observations[-context_length:])).float()
            plan_started = time.perf_counter()
            plan = latent_random_shooting(model, context, torch.from_numpy(record.goal).float(), coordinate_probe,
                candidate_count=args.candidate_count, horizon=args.planning_horizon,
                max_action_magnitude=environment_config.max_action_magnitude,
                seed=config.runtime.seed + episode_index * 100_003 + step)
            planning_seconds += time.perf_counter() - plan_started
            result = env.step(plan.action.numpy()); observations.append(result.observation)
            collisions += int(result.collision); steps += 1
        final_distance = float(np.linalg.norm(env.get_state().position - record.goal))
        row = {"episode_index": episode_index, "episode_seed": int(record.episode_seed),
            "success": final_distance <= args.success_distance, "steps": steps, "collisions": collisions,
            "collision_rate": collisions / max(steps, 1), "goal_distance": final_distance,
            "planning_seconds": planning_seconds, "candidate_count": args.candidate_count,
            "planning_horizon": args.planning_horizon}
        if not all(math.isfinite(value) for value in (row["collision_rate"], final_distance, planning_seconds)):
            raise FloatingPointError("non-finite planning metric")
        rows.append(row)
        with episodes_path.open("a") as handle: handle.write(json.dumps(row, sort_keys=True) + "\n")
    if not rows: raise ValueError("no planning episodes evaluated")
    summary = {"schema_version": 1, "run_id": run_id(config), "model_name": config.model.name,
        "seed": config.runtime.seed, "split": "val_planning", "deterministic": True,
        "num_episodes": len(rows), "planning_success": sum(row["success"] for row in rows) / len(rows),
        "total_steps": sum(row["steps"] for row in rows),
        "total_collisions": sum(row["collisions"] for row in rows),
        "collision_rate": sum(row["collisions"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "mean_goal_distance": sum(row["goal_distance"] for row in rows) / len(rows),
        "mean_planning_seconds_per_episode": sum(row["planning_seconds"] for row in rows) / len(rows),
        "wall_clock_seconds": time.perf_counter() - started, "checkpoint": str(args.checkpoint),
        "coordinate_probe": str(args.coordinate_probe), "episodes": str(episodes_path)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
