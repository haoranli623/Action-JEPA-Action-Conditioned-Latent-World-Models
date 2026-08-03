#!/usr/bin/env python3
"""True-dynamics CEM upper bound on the fixed MPC v2.1 episodes."""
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
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.data import ShardedTrajectoryDataset
from action_jepa.envs import CollisionType, EnvironmentConfig, Layout, TwoRoomEnv
from action_jepa.planning import CEMConfig, MPCObjectiveWeights, cem_optimize_actions


def environment(dataset: ShardedTrajectoryDataset, layout_values: np.ndarray) -> TwoRoomEnv:
    raw = dict(dataset.manifest["config"]["environment"])
    raw["resolution"] = tuple(raw["resolution"])
    raw["world_bounds"] = tuple(raw["world_bounds"])
    config = EnvironmentConfig(**raw)
    layout = Layout("vertical" if int(round(float(layout_values[0]))) == 0 else "horizontal",
                    *(float(value) for value in layout_values[1:]))
    return TwoRoomEnv(config, layout)


def simulate(env: TwoRoomEnv, start: np.ndarray, actions: torch.Tensor,
             goal: np.ndarray, weights: MPCObjectiveWeights) -> torch.Tensor:
    """Exact environment collision semantics without rendering observations."""
    costs = []
    diagonal = math.hypot(env.config.world_bounds[1] - env.config.world_bounds[0],
                          env.config.world_bounds[3] - env.config.world_bounds[2])
    maximum = env.config.max_action_magnitude
    for sequence in actions.detach().cpu().numpy():
        position = start.astype(np.float64).copy()
        initial_distance = float(np.linalg.norm(position - goal))
        distances = []
        collisions = 0
        clipped = []
        for action in sequence:
            action = action.astype(np.float64)
            norm = float(np.linalg.norm(action))
            if norm > maximum:
                action *= maximum / norm
            contact, kind = env._first_contact(position, action)
            if kind != CollisionType.NONE:
                travel = max(0.0, contact - env.config.contact_epsilon / max(norm, 1.0))
                collisions += 1
            else:
                travel = 1.0
            position = position + travel * action
            clipped.append(action)
            distances.append(float(np.linalg.norm(position - goal)))
        clipped_array = np.asarray(clipped)
        magnitude = float(np.linalg.norm(clipped_array, axis=-1).mean() / maximum)
        smoothness = (float(np.linalg.norm(np.diff(clipped_array, axis=0), axis=-1).mean() /
                            (2 * maximum)) if len(clipped_array) > 1 else 0.0)
        cost = (weights.final_goal * distances[-1] / diagonal +
                weights.progress * np.mean(np.asarray(distances) - initial_distance) / diagonal +
                weights.collision * collisions / len(sequence) +
                weights.action_magnitude * magnitude +
                weights.action_smoothness * smoothness)
        costs.append(cost)
    return torch.tensor(costs, dtype=torch.float32, device=actions.device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path,
                        default=ROOT / "data/research/baseline_research_v1")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/baseline_execution/"
                                     "mpc_true_dynamics_cem_v2_1.json")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--population-size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--action-chunks", type=int, default=5)
    args = parser.parse_args()
    dataset = ShardedTrajectoryDataset(args.dataset_root, "val_planning",
                                        validation_mode="metadata")
    config = CEMConfig(args.population_size, 0.1, args.iterations,
                       args.horizon, args.action_chunks)
    weights = MPCObjectiveWeights()
    rows = []
    started = time.perf_counter()
    for episode_index in range(args.episodes):
        record = dataset[episode_index]
        env = environment(dataset, record.layout)
        env.reset(seed=int(record.episode_seed), position=record.states[3])
        initial = env.get_state().position
        initial_distance = float(np.linalg.norm(initial - record.goal))
        warm_start = None
        collisions = 0
        action_norms = []
        episode_started = time.perf_counter()
        for step in range(args.max_steps):
            state = env.get_state().position
            if float(np.linalg.norm(state - record.goal)) <= 0.08:
                break
            result = cem_optimize_actions(
                lambda actions: simulate(env, state, actions, record.goal, weights),
                config, max_action_magnitude=env.config.max_action_magnitude,
                seed=101 + episode_index * 100_003 + step,
                initial_action_sequence=warm_start
            )
            warm_start = torch.cat((result.action_sequence[1:],
                                    result.action_sequence[-1:]), dim=0)
            action = result.action_sequence[0].numpy()
            action_norms.append(float(np.linalg.norm(action)))
            transition = env.step(action)
            collisions += int(transition.collision)
        final_distance = float(np.linalg.norm(env.get_state().position - record.goal))
        rows.append({
            "episode_index": episode_index,
            "success": final_distance <= 0.08,
            "steps": len(action_norms),
            "collisions": collisions,
            "final_goal_distance": final_distance,
            "initial_goal_distance": initial_distance,
            "true_goal_progress": initial_distance - final_distance,
            "mean_action_norm": float(np.mean(action_norms)) if action_norms else 0.0,
            "near_zero_action_fraction": (float(np.mean(np.asarray(action_norms) < 0.01))
                                          if action_norms else 0.0),
            "wall_clock_seconds": time.perf_counter() - episode_started,
        })
    steps = sum(row["steps"] for row in rows)
    result = {
        "schema_version": 21,
        "stage": "true_dynamics_cem_upper_bound_v2_1",
        "fixed_episode_indices": list(range(args.episodes)),
        "uses_true_dynamics": True,
        "uses_true_coordinates": True,
        "uses_true_collision_cost": True,
        "cem": config.__dict__,
        "objective_weights": weights.__dict__,
        "planning_success": sum(row["success"] for row in rows) / len(rows),
        "collision_rate": sum(row["collisions"] for row in rows) / max(1, steps),
        "mean_final_goal_distance": float(np.mean([row["final_goal_distance"] for row in rows])),
        "median_final_goal_distance": float(np.median([row["final_goal_distance"] for row in rows])),
        "mean_true_goal_progress": float(np.mean([row["true_goal_progress"] for row in rows])),
        "mean_action_norm": float(np.mean([row["mean_action_norm"] for row in rows])),
        "near_zero_action_fraction": (sum(row["near_zero_action_fraction"] * row["steps"]
                                          for row in rows) / max(1, steps)),
        "total_steps": steps,
        "total_collisions": sum(row["collisions"] for row in rows),
        "wall_clock_seconds": time.perf_counter() - started,
        "episodes": rows,
    }
    if args.output.exists():
        raise FileExistsError(f"true-dynamics artifact already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
