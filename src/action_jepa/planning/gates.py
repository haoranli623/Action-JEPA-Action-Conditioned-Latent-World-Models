"""CPU-safe MPC v2 correctness gates and tiny true-dynamics baselines."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import nn

from action_jepa.envs import EnvironmentConfig, Layout, TwoRoomEnv
from .mpc import CEMConfig, MPCObjectiveWeights, cem_optimize_actions, score_predicted_trajectory


class _CoordinateHead(nn.Module):
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return latent[..., :2]


class _CollisionHead(nn.Module):
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return latent[..., 2:3]


def synthetic_collision_ranking_gate() -> dict:
    """A shorter wall-crossing prediction must lose once collision risk is active."""
    latents = torch.tensor([
        [[0.50, 0.00, 6.0], [0.95, 0.00, 6.0]],
        [[0.35, 0.30, -6.0], [0.82, 0.08, -6.0]],
    ])
    actions = torch.zeros(2, 2, 2)
    initial = torch.tensor([[0.0, 0.0, -6.0], [0.0, 0.0, -6.0]])
    goal = torch.tensor([1.0, 0.0])
    no_collision = score_predicted_trajectory(latents, actions, goal, _CoordinateHead(),
        _CollisionHead(), initial, max_action_magnitude=0.08,
        weights=MPCObjectiveWeights(collision=1e-12, progress=0, action_magnitude=0,
                                    action_smoothness=0))
    collision_aware = score_predicted_trajectory(latents, actions, goal, _CoordinateHead(),
        _CollisionHead(), initial, max_action_magnitude=0.08,
        weights=MPCObjectiveWeights(collision=2.0, progress=0, action_magnitude=0,
                                    action_smoothness=0))
    without_best = int(no_collision["total"].argmin())
    with_best = int(collision_aware["total"].argmin())
    passed = without_best == 0 and with_best == 1
    return {"passed": passed, "without_collision_best": without_best,
            "with_collision_best": with_best,
            "without_collision_costs": no_collision["total"].tolist(),
            "with_collision_costs": collision_aware["total"].tolist(),
            "interpretation": "candidate 0 crosses a wall; candidate 1 represents a doorway route"}


def cem_determinism_and_bounds_gate() -> dict:
    config = CEMConfig(population_size=64, elite_fraction=0.125, iterations=3,
                       horizon=12, action_chunks=3)
    target = torch.tensor([0.05, -0.02]).reshape(1, 1, 2)

    def score(actions: torch.Tensor) -> torch.Tensor:
        return (actions - target).square().mean(dim=(1, 2))

    first = cem_optimize_actions(score, config, max_action_magnitude=0.08, seed=17)
    second = cem_optimize_actions(score, config, max_action_magnitude=0.08, seed=17)
    deterministic = torch.equal(first.action_sequence, second.action_sequence)
    maximum = float(first.action_sequence.norm(dim=-1).max())
    return {"passed": deterministic and maximum <= 0.080001,
            "deterministic": deterministic, "maximum_action_norm": maximum,
            "action_limit": 0.08}


def _environment(layout: Layout) -> TwoRoomEnv:
    return TwoRoomEnv(EnvironmentConfig(resolution=(32, 32), wall_orientation=layout.orientation,
        max_action_magnitude=0.08, episode_length=64), layout)


def _rollout_cost(layout: Layout, start: np.ndarray, goal: np.ndarray,
                  sequences: torch.Tensor) -> torch.Tensor:
    costs = []
    for sequence in sequences.cpu().numpy():
        env = _environment(layout); env.reset(position=start)
        initial_distance = float(np.linalg.norm(start - goal)); distances = []; collisions = 0
        for action in sequence:
            result = env.step(action); collisions += int(result.collision)
            distances.append(float(np.linalg.norm(result.state.position - goal)))
        final = distances[-1] / math.sqrt(2.0)
        progress = float(np.mean(np.asarray(distances) - initial_distance)) / math.sqrt(2.0)
        costs.append(final + 0.25 * progress + 2.0 * collisions / len(sequence))
    return torch.tensor(costs, dtype=torch.float32)


def _run_controller(layout: Layout, start: np.ndarray, goal: np.ndarray,
                    controller: Callable[[TwoRoomEnv, int], np.ndarray], max_steps: int = 48) -> dict:
    env = _environment(layout); env.reset(position=start)
    collisions = 0; steps = 0
    for step in range(max_steps):
        if float(np.linalg.norm(env.get_state().position - goal)) <= 0.08:
            break
        result = env.step(controller(env, step)); collisions += int(result.collision); steps += 1
    distance = float(np.linalg.norm(env.get_state().position - goal))
    return {"success": distance <= 0.08, "collisions": collisions, "steps": steps,
            "goal_distance": distance}


def tiny_true_dynamics_baselines() -> dict:
    """Four deterministic two-room fixtures; no learned model or dataset is loaded."""
    fixtures = [
        (Layout("vertical", 0.50, 0.025, 0.50, 0.22), (0.18, 0.22), (0.82, 0.78)),
        (Layout("vertical", 0.46, 0.025, 0.42, 0.20), (0.18, 0.72), (0.82, 0.20)),
        (Layout("horizontal", 0.52, 0.025, 0.58, 0.24), (0.20, 0.18), (0.80, 0.82)),
        (Layout("horizontal", 0.48, 0.025, 0.38, 0.18), (0.78, 0.20), (0.20, 0.80)),
    ]
    rows = {name: [] for name in ("random_actions", "true_state_direct_goal",
                                   "collision_aware_doorway_heuristic", "true_dynamics_cem")}
    for fixture_index, (layout, start_value, goal_value) in enumerate(fixtures):
        start = np.asarray(start_value, dtype=np.float32); goal = np.asarray(goal_value, dtype=np.float32)
        rng = np.random.default_rng(1_000 + fixture_index)

        def random_controller(env: TwoRoomEnv, step: int) -> np.ndarray:
            del env, step
            angle = rng.uniform(0, 2 * np.pi); radius = 0.08 * np.sqrt(rng.uniform())
            return np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32) * radius

        def direct_controller(env: TwoRoomEnv, step: int) -> np.ndarray:
            del step
            delta = goal - env.get_state().position
            return delta * min(1.0, 0.08 / max(float(np.linalg.norm(delta)), 1e-12))

        waypoint_state = {"crossed": False}
        def heuristic_controller(env: TwoRoomEnv, step: int) -> np.ndarray:
            del step
            position = env.get_state().position
            axis = 0 if layout.orientation == "vertical" else 1
            cross = 1 - axis
            side = -1.0 if position[axis] < layout.wall_position else 1.0
            goal_side = -1.0 if goal[axis] < layout.wall_position else 1.0
            if side == goal_side:
                target = goal
            else:
                target = position.copy(); target[cross] = layout.doorway_center
                if abs(position[cross] - layout.doorway_center) <= 0.025:
                    target[axis] = layout.wall_position + goal_side * 0.08
            delta = target - position
            return delta * min(1.0, 0.08 / max(float(np.linalg.norm(delta)), 1e-12))

        warm_start: torch.Tensor | None = None
        cem_config = CEMConfig(population_size=96, elite_fraction=0.125, iterations=3,
                               horizon=16, action_chunks=4)
        def cem_controller(env: TwoRoomEnv, step: int) -> np.ndarray:
            nonlocal warm_start
            position = env.get_state().position
            result = cem_optimize_actions(lambda actions: _rollout_cost(layout, position, goal, actions),
                cem_config, max_action_magnitude=0.08, seed=20_000 + fixture_index * 1_000 + step,
                initial_action_sequence=warm_start)
            warm_start = torch.cat((result.action_sequence[1:], result.action_sequence[-1:]), dim=0)
            return result.action_sequence[0].numpy()

        rows["random_actions"].append(_run_controller(layout, start, goal, random_controller))
        rows["true_state_direct_goal"].append(_run_controller(layout, start, goal, direct_controller))
        rows["collision_aware_doorway_heuristic"].append(_run_controller(layout, start, goal, heuristic_controller))
        rows["true_dynamics_cem"].append(_run_controller(layout, start, goal, cem_controller))
    summaries = {}
    for name, values in rows.items():
        total_steps = sum(row["steps"] for row in values)
        summaries[name] = {"episodes": len(values),
            "success": sum(row["success"] for row in values) / len(values),
            "collision_rate": sum(row["collisions"] for row in values) / max(1, total_steps),
            "mean_goal_distance": sum(row["goal_distance"] for row in values) / len(values),
            "mean_steps": total_steps / len(values)}
    random = summaries["random_actions"]; cem = summaries["true_dynamics_cem"]
    improvement = random["mean_goal_distance"] - cem["mean_goal_distance"]
    passed = (cem["success"] > random["success"] and improvement >= 0.10 and
              cem["collision_rate"] <= random["collision_rate"] + 0.05)
    return {"passed": passed, "substantial_improvement_definition":
            "higher success, at least 0.10 lower mean goal distance, and collision rate no more than 0.05 worse",
            "mean_goal_distance_improvement": improvement, "fixtures": len(fixtures),
            "baselines": summaries}


def run_cpu_gates() -> dict:
    collision = synthetic_collision_ranking_gate()
    cem = cem_determinism_and_bounds_gate()
    dynamics = tiny_true_dynamics_baselines()
    gates = {"collision_changes_ranking": collision,
             "wall_crossing_loses_to_doorway": {**collision},
             "cem_deterministic_and_bounded": cem,
             "true_dynamics_cem_beats_random": dynamics}
    return {"passed": all(item["passed"] for item in gates.values()), "gates": gates,
            "tiny_baselines": dynamics["baselines"]}
