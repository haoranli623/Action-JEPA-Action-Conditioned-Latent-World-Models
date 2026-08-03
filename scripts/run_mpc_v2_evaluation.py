#!/usr/bin/env python3
"""Closed-loop collision-aware latent CEM on val_planning (version 2)."""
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
from action_jepa.planning import CEMConfig, MPCObjectiveWeights, latent_cem_mpc
from action_jepa.probes import load_calibrated_collision_probe, load_calibrated_coordinate_probe
from action_jepa.training import EMASchedule, load_checkpoint
from train_experiment import build


def distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {"count": len(values), "mean": float(array.mean()),
            "p50": float(np.quantile(array, 0.50)),
            "p90": float(np.quantile(array, 0.90)),
            "minimum": float(array.min()), "maximum": float(array.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--coordinate-probe", type=Path, required=True)
    parser.add_argument("--collision-probe", type=Path, required=True)
    parser.add_argument("--collision-probe-kind", choices=("linear", "calibrated"), default="linear")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--population-size", type=int, default=512)
    parser.add_argument("--elite-fraction", type=float, default=0.1)
    parser.add_argument("--cem-iterations", type=int, default=3)
    parser.add_argument("--planning-horizon", type=int, default=20)
    parser.add_argument("--action-chunks", type=int, default=5)
    parser.add_argument("--initial-std-fraction", type=float, default=0.75)
    parser.add_argument("--minimum-std-fraction", type=float, default=0.05)
    parser.add_argument("--final-goal-weight", type=float, default=1.0)
    parser.add_argument("--progress-weight", type=float, default=0.25)
    parser.add_argument("--collision-weight", type=float, default=2.0)
    parser.add_argument("--action-magnitude-weight", type=float, default=0.01)
    parser.add_argument("--action-smoothness-weight", type=float, default=0.05)
    parser.add_argument("--max-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--success-distance", type=float, default=0.08)
    parser.add_argument("--near-zero-action-threshold", type=float, default=0.01)
    parser.add_argument("--workflow-version", default="2")
    args = parser.parse_args()
    for label, path in (("checkpoint", args.checkpoint),
                        ("calibrated coordinate probe", args.coordinate_probe),
                        ("collision probe", args.collision_probe)):
        if not path.is_file():
            raise FileNotFoundError(f"required {label} is absent: {path}")
    summary_path = args.output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"MPC v2 result already exists and will not be overwritten: {summary_path}")
    config = load_experiment_config(args.config)
    device = torch.device(config.runtime.device)
    model = build(config).to(device)
    load_checkpoint(args.checkpoint, model, ema_schedule=EMASchedule(), restore_rng=False)
    model.eval()
    coordinate_probe = load_calibrated_coordinate_probe(args.coordinate_probe, map_location=device).to(device)
    if coordinate_probe.latent_dim != config.model.latent_dim:
        raise ValueError("calibrated coordinate probe latent dimension does not match model")
    if args.collision_probe_kind == "calibrated":
        collision_probe = load_calibrated_collision_probe(args.collision_probe, map_location=device).to(device)
        if collision_probe.latent_dim != config.model.latent_dim:
            raise ValueError("calibrated collision probe latent dimension does not match model")
    else:
        collision_probe = torch.nn.Linear(config.model.latent_dim, 1).to(device)
        collision_probe.load_state_dict(torch.load(args.collision_probe, map_location=device, weights_only=True))
    collision_probe.eval()
    trajectories = ShardedTrajectoryDataset(config.data.dataset_root, "val_planning")
    env_raw = dict(trajectories.manifest["config"]["environment"])
    env_raw["resolution"] = tuple(env_raw["resolution"]); env_raw["world_bounds"] = tuple(env_raw["world_bounds"])
    environment_config = EnvironmentConfig(**env_raw)
    xmin, xmax, ymin, ymax = environment_config.world_bounds
    world_diagonal = math.hypot(xmax - xmin, ymax - ymin)
    cem = CEMConfig(args.population_size, args.elite_fraction, args.cem_iterations,
        args.planning_horizon, args.action_chunks, (0.0, 0.0), args.initial_std_fraction,
        args.minimum_std_fraction)
    objective = MPCObjectiveWeights(args.final_goal_weight, args.progress_weight,
        args.collision_weight, args.action_magnitude_weight, args.action_smoothness_weight)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output_dir / "episodes.jsonl"
    steps_path = args.output_dir / "steps.jsonl"
    progress_path = args.output_dir / "progress.json"
    if episodes_path.exists() or steps_path.exists() or progress_path.exists():
        raise FileExistsError(f"incomplete MPC v2 output exists and requires manual inspection: {args.output_dir}")
    episodes_path.write_text(""); steps_path.write_text("")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []; all_selected_terms: list[dict[str, float]] = []
    started = time.perf_counter(); total_candidate_evaluations = 0
    for episode_index in range(min(args.max_episodes, len(trajectories))):
        record = trajectories[episode_index]
        if not np.isfinite(record.goal).all():
            raise ValueError(f"planning episode {episode_index} has no finite goal")
        layout = Layout("vertical" if int(round(float(record.layout[0]))) == 0 else "horizontal",
                        *(float(value) for value in record.layout[1:]))
        env = TwoRoomEnv(environment_config, layout)
        context_length = config.data.context_length
        env.reset(seed=int(record.episode_seed), position=record.states[context_length - 1])
        initial_position = env.get_state().position.copy()
        initial_distance = float(np.linalg.norm(initial_position - record.goal))
        observations = [value.copy() for value in record.observations[:context_length]]
        collisions = 0; planning_seconds = 0.0; steps = 0; warm_start = None
        wall_crossing_attempts = 0; doorway_traversals = 0
        selected_terms: list[dict[str, float]] = []; maximum_action_norm = 0.0
        chosen_action_norms = []; actual_displacement_norms = []; true_progress_values = []
        predicted_progress_values = []; near_zero_actions = 0
        for step in range(args.max_steps):
            distance = float(np.linalg.norm(env.get_state().position - record.goal))
            if distance <= args.success_distance:
                break
            context = torch.from_numpy(np.stack(observations[-context_length:])).float()
            plan_started = time.perf_counter()
            plan = latent_cem_mpc(model, context, torch.from_numpy(record.goal).float(),
                coordinate_probe, collision_probe, cem=cem, objective=objective,
                max_action_magnitude=environment_config.max_action_magnitude,
                world_diagonal=world_diagonal,
                seed=config.runtime.seed + episode_index * 100_003 + step,
                initial_action_sequence=warm_start)
            planning_seconds += time.perf_counter() - plan_started
            warm_start = torch.cat((plan.action_sequence[1:], plan.action_sequence[-1:]), dim=0)
            maximum_action_norm = max(maximum_action_norm, float(plan.action_sequence.norm(dim=-1).max()))
            selected_terms.append(plan.objective_terms)
            all_selected_terms.append(plan.objective_terms)
            total_candidate_evaluations += args.population_size * args.cem_iterations
            position_before = env.get_state().position.copy()
            room_before = env.room_index(position_before)
            distance_before = float(np.linalg.norm(position_before - record.goal))
            chosen_action_norm = float(plan.action.norm())
            result = env.step(plan.action.numpy()); observations.append(result.observation)
            room_after = env.room_index(result.state.position)
            distance_after = float(np.linalg.norm(result.state.position - record.goal))
            actual_displacement_norm = float(np.linalg.norm(result.executed_displacement))
            true_progress = distance_before - distance_after
            predicted_progress = plan.objective_terms["predicted_distance_progress"]
            chosen_action_norms.append(chosen_action_norm)
            actual_displacement_norms.append(actual_displacement_norm)
            true_progress_values.append(true_progress); predicted_progress_values.append(predicted_progress)
            near_zero_actions += int(chosen_action_norm < args.near_zero_action_threshold)
            contributions = {"final_goal": objective.final_goal * plan.objective_terms["final_goal"],
                "progress": objective.progress * plan.objective_terms["progress"],
                "collision": objective.collision * plan.objective_terms["collision"],
                "action_magnitude": objective.action_magnitude * plan.objective_terms["action_magnitude"],
                "action_smoothness": objective.action_smoothness * plan.objective_terms["action_smoothness"]}
            wall_axis = 0 if layout.orientation == "vertical" else 1
            intended_after = position_before + plan.action.numpy()
            wall_crossing_attempt = bool(
                (position_before[wall_axis] - layout.wall_position) *
                (intended_after[wall_axis] - layout.wall_position) <= 0
                and abs(float(plan.action[wall_axis])) > 1e-8
            )
            doorway_traversal = room_before != room_after
            wall_crossing_attempts += int(wall_crossing_attempt)
            doorway_traversals += int(doorway_traversal)
            step_row = {"episode_index": episode_index, "step": step,
                "position_before": position_before.tolist(), "position_after": result.state.position.tolist(),
                "true_distance_before": distance_before, "true_distance_after": distance_after,
                "true_distance_progress": true_progress,
                "predicted_initial_distance": plan.objective_terms["predicted_initial_distance"],
                "predicted_final_distance": plan.objective_terms["predicted_final_distance"],
                "predicted_distance_progress": predicted_progress,
                "objective_terms": plan.objective_terms, "weighted_objective_contributions": contributions,
                "chosen_action": plan.action.tolist(), "chosen_action_norm": chosen_action_norm,
                "actual_displacement": result.executed_displacement.tolist(),
                "actual_displacement_norm": actual_displacement_norm,
                "predicted_collision_risk": plan.objective_terms["collision"],
                "true_collision": bool(result.collision),
                "wall_crossing_attempt": wall_crossing_attempt,
                "doorway_traversal": doorway_traversal,
                "cem_iteration_diagnostics": list(plan.search_diagnostics)}
            with steps_path.open("a") as handle:
                handle.write(json.dumps(step_row, sort_keys=True, allow_nan=False) + "\n")
            collisions += int(result.collision); steps += 1
        final_distance = float(np.linalg.norm(env.get_state().position - record.goal))
        mean_terms = {key: sum(item[key] for item in selected_terms) / max(1, len(selected_terms))
                      for key in (selected_terms[0] if selected_terms else {})}
        row = {"episode_index": episode_index, "episode_seed": int(record.episode_seed),
            "success": final_distance <= args.success_distance, "steps": steps, "collisions": collisions,
            "collision_rate": collisions / max(steps, 1), "goal_distance": final_distance,
            "planning_seconds": planning_seconds, "maximum_action_norm": maximum_action_norm,
            "initial_position": initial_position.tolist(), "final_position": env.get_state().position.tolist(),
            "goal": record.goal.tolist(), "initial_goal_distance": initial_distance,
            "true_goal_progress": initial_distance - final_distance,
            "no_motion_goal_distance": initial_distance,
            "mean_chosen_action_norm": sum(chosen_action_norms) / max(1, len(chosen_action_norms)),
            "mean_actual_displacement_norm": sum(actual_displacement_norms) / max(1, len(actual_displacement_norms)),
            "near_zero_action_fraction": near_zero_actions / max(1, len(chosen_action_norms)),
            "wall_crossing_attempts": wall_crossing_attempts,
            "doorway_traversals": doorway_traversals,
            "doorway_traversal_rate": doorway_traversals / max(1, wall_crossing_attempts),
            "mean_true_distance_progress_per_step": sum(true_progress_values) / max(1, len(true_progress_values)),
            "mean_predicted_distance_progress": sum(predicted_progress_values) / max(1, len(predicted_progress_values)),
            "mean_selected_objective_terms": mean_terms}
        if not all(math.isfinite(value) for value in (row["collision_rate"], final_distance,
                                                       planning_seconds, maximum_action_norm)):
            raise FloatingPointError("non-finite MPC v2 metric")
        if maximum_action_norm > environment_config.max_action_magnitude + 1e-6:
            raise RuntimeError("MPC v2 generated an action outside the environment range")
        rows.append(row)
        with episodes_path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        progress_path.write_text(json.dumps({"schema_version": 2, "status": "running",
            "completed_episodes": len(rows), "requested_episodes": args.max_episodes,
            "last_episode": row}, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not rows:
        raise ValueError("no planning episodes evaluated")
    elapsed = time.perf_counter() - started
    summary = {"schema_version": 21 if args.workflow_version == "2.1" else 2,
        "stage": "planning_v2_1" if args.workflow_version == "2.1" else "planning_v2",
        "run_id": run_id(config),
        "model_name": config.model.name, "seed": config.runtime.seed, "split": "val_planning",
        "deterministic": True, "num_episodes": len(rows),
        "planning_success": sum(row["success"] for row in rows) / len(rows),
        "total_steps": sum(row["steps"] for row in rows),
        "total_collisions": sum(row["collisions"] for row in rows),
        "collision_rate": sum(row["collisions"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "mean_goal_distance": sum(row["goal_distance"] for row in rows) / len(rows),
        "median_goal_distance": float(np.median([row["goal_distance"] for row in rows])),
        "mean_initial_goal_distance": sum(row["initial_goal_distance"] for row in rows) / len(rows),
        "no_motion_planning_success": sum(row["initial_goal_distance"] <= args.success_distance for row in rows) / len(rows),
        "mean_true_goal_progress": sum(row["true_goal_progress"] for row in rows) / len(rows),
        "no_motion_mean_goal_distance": sum(row["no_motion_goal_distance"] for row in rows) / len(rows),
        "mean_chosen_action_norm": sum(row["mean_chosen_action_norm"] * row["steps"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "mean_actual_displacement_norm": sum(row["mean_actual_displacement_norm"] * row["steps"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "near_zero_action_fraction": sum(row["near_zero_action_fraction"] * row["steps"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "wall_crossing_attempts": sum(row["wall_crossing_attempts"] for row in rows),
        "doorway_traversals": sum(row["doorway_traversals"] for row in rows),
        "doorway_traversal_rate": (sum(row["doorway_traversals"] for row in rows) /
                                   max(1, sum(row["wall_crossing_attempts"] for row in rows))),
        "mean_predicted_collision_risk": sum(row["mean_selected_objective_terms"].get("collision", 0.0) * row["steps"] for row in rows) / max(1, sum(row["steps"] for row in rows)),
        "mean_planning_seconds_per_episode": sum(row["planning_seconds"] for row in rows) / len(rows),
        "candidate_evaluations_per_second": total_candidate_evaluations / max(elapsed, 1e-12),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "wall_clock_seconds": elapsed, "checkpoint": str(args.checkpoint),
        "coordinate_probe": str(args.coordinate_probe), "collision_probe": str(args.collision_probe),
        "collision_probe_kind": args.collision_probe_kind,
        "episodes": str(episodes_path), "steps_log": str(steps_path),
        "near_zero_action_threshold": args.near_zero_action_threshold,
        "objective_term_distributions": {
            key: distribution([value[key] for value in all_selected_terms])
            for key in all_selected_terms[0]
        } if all_selected_terms else {},
        "cem": cem.__dict__, "objective_weights": objective.__dict__,
        "objective_normalization": {"goal_and_progress": f"world_diagonal={world_diagonal}",
            "collision": "mean sigmoid probability across horizon",
            "action_magnitude": f"mean norm / {environment_config.max_action_magnitude}",
            "action_smoothness": f"mean adjacent delta norm / {2 * environment_config.max_action_magnitude}"}}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    progress_path.write_text(json.dumps({"schema_version": 2, "status": "completed",
        "completed_episodes": len(rows), "summary": str(summary_path)}, indent=2, sort_keys=True) + "\n")
    print(summary_path)


if __name__ == "__main__":
    main()
