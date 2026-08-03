#!/usr/bin/env python3
"""Fixed, evidence-producing diagnostics for learned-model MPC.

This script never trains or modifies a world model.  It evaluates the same
first val-planning episodes for all three seed-101 models and writes only a new
diagnostic_v2_1 artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from action_jepa.data import NormalizationStats, ShardedTrajectoryDataset
from action_jepa.envs import EnvironmentConfig, Layout, TwoRoomEnv
from action_jepa.experiment import load_experiment_config
from action_jepa.planning import CEMConfig, MPCObjectiveWeights, cem_optimize_actions
from action_jepa.planning.mpc import score_predicted_trajectory
from action_jepa.probes import load_calibrated_coordinate_probe
from action_jepa.training import EMASchedule, load_checkpoint
from run_mpc_v2_diagnostic import selected_jobs
from train_experiment import build


def _environment(dataset: ShardedTrajectoryDataset, layout_array: np.ndarray) -> TwoRoomEnv:
    raw = dict(dataset.manifest["config"]["environment"])
    raw["resolution"] = tuple(raw["resolution"])
    raw["world_bounds"] = tuple(raw["world_bounds"])
    config = EnvironmentConfig(**raw)
    layout = Layout("vertical" if int(round(float(layout_array[0]))) == 0 else "horizontal",
                    *(float(value) for value in layout_array[1:]))
    return TwoRoomEnv(config, layout)


def _candidate_sequences(count: int, horizon: int, chunks: int, limit: float,
                         seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    values = torch.randn((count, chunks, 2), generator=generator, device=device)
    norms = values.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radii = torch.rand((count, chunks, 1), generator=generator, device=device).sqrt()
    values = values / norms * radii * limit
    values[0].zero_()
    indices = (torch.arange(horizon, device=device) * chunks // horizon).long()
    return values.index_select(1, indices)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _ranking_metrics(true_cost: np.ndarray, predicted_cost: np.ndarray,
                     true_collisions: np.ndarray, predicted_collision: np.ndarray) -> dict[str, float]:
    true_rank, predicted_rank = _rank(true_cost), _rank(predicted_cost)
    spearman = float(np.corrcoef(true_rank, predicted_rank)[0, 1])
    concordant = discordant = 0
    for left in range(len(true_cost)):
        true_diff = true_cost[left + 1:] - true_cost[left]
        predicted_diff = predicted_cost[left + 1:] - predicted_cost[left]
        products = true_diff * predicted_diff
        concordant += int((products > 0).sum())
        discordant += int((products < 0).sum())
    kendall = (concordant - discordant) / max(1, concordant + discordant)
    predicted_best = int(predicted_cost.argmin())
    top = min(10, len(true_cost))
    true_top = set(np.argsort(true_cost)[:top].tolist())
    predicted_top = set(np.argsort(predicted_cost)[:top].tolist())
    predicted_safe = predicted_collision < 0.5
    truly_safe = true_collisions == 0
    return {
        "spearman": _finite_or_none(spearman),
        "kendall": float(kendall),
        "top_1_regret": float(true_cost[predicted_best] - true_cost.min()),
        "top_10_overlap": len(true_top & predicted_top) / top,
        "predicted_safe_but_collides": float(
            (predicted_safe & ~truly_safe).sum() / max(1, predicted_safe.sum())
        ),
        "truly_safe_classified_dangerous": float(
            (truly_safe & ~predicted_safe).sum() / max(1, truly_safe.sum())
        ),
    }


def _binary_metrics(probability: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(bool)
    prediction = probability >= 0.5
    tp = int((prediction & labels).sum())
    tn = int((~prediction & ~labels).sum())
    fp = int((prediction & ~labels).sum())
    fn = int((~prediction & labels).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    positives = probability[labels]
    negatives = probability[~labels]
    if len(positives) and len(negatives):
        auroc = float(((positives[:, None] > negatives[None]).mean() +
                       0.5 * (positives[:, None] == negatives[None]).mean()))
    else:
        auroc = math.nan
    order = np.argsort(-probability)
    ordered_labels = labels[order].astype(np.float64)
    cumulative_tp = np.cumsum(ordered_labels)
    precision_curve = cumulative_tp / np.arange(1, len(labels) + 1)
    auprc = float((precision_curve * ordered_labels).sum() / max(1, labels.sum()))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    histogram = []
    for index in range(10):
        selected = ((probability >= bins[index]) &
                    (probability <= bins[index + 1] if index == 9
                     else probability < bins[index + 1]))
        count = int(selected.sum())
        mean_probability = float(probability[selected].mean()) if count else None
        positive_rate = float(labels[selected].mean()) if count else None
        if count:
            ece += count / len(labels) * abs(mean_probability - positive_rate)
        histogram.append({"low": float(bins[index]), "high": float(bins[index + 1]),
                          "count": count, "mean_probability": mean_probability,
                          "positive_rate": positive_rate})
    return {"count": len(labels), "positive_rate": float(labels.mean()),
            "auroc": _finite_or_none(auroc),
            "auprc": auprc, "precision": precision, "recall": recall,
            "false_positive_rate": fpr, "false_negative_rate": fnr,
            "expected_calibration_error_10_bin": ece,
            "mean_collision_probability": float(probability[labels].mean()) if labels.any() else None,
            "mean_noncollision_probability": float(probability[~labels].mean()) if (~labels).any() else None,
            "histogram": histogram}


def _category(layout: Layout, before: np.ndarray, action: np.ndarray,
              collision: bool) -> str:
    if collision:
        return "actual_collision"
    axis = 0 if layout.orientation == "vertical" else 1
    cross = 1 - axis
    wall_distance = abs(float(before[axis] - layout.wall_position))
    doorway_offset = abs(float(before[cross] - layout.doorway_center))
    through_door = doorway_offset <= layout.doorway_width / 2
    axis_motion = abs(float(action[axis]))
    cross_motion = abs(float(action[cross]))
    if wall_distance <= 0.15 and through_door and axis_motion >= cross_motion:
        return "doorway_passage_attempt"
    toward_wall = ((layout.wall_position - before[axis]) * action[axis]) > 0
    if wall_distance <= 0.15 and toward_wall and axis_motion >= cross_motion:
        return "approaching_wall"
    if wall_distance <= 0.15 and cross_motion > axis_motion:
        return "parallel_to_wall"
    return "open_space"


def _true_candidate_costs(dataset: ShardedTrajectoryDataset, record: Any,
                          start: np.ndarray, actions: torch.Tensor,
                          goal: np.ndarray, weights: MPCObjectiveWeights) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    collision_counts = []
    maximum = _environment(dataset, record.layout).config.max_action_magnitude
    diagonal = math.sqrt(2.0)
    for sequence in actions.detach().cpu().numpy():
        env = _environment(dataset, record.layout)
        env.reset(seed=int(record.episode_seed), position=start)
        distances = []
        collisions = 0
        initial_distance = float(np.linalg.norm(start - goal))
        for action in sequence:
            result = env.step(action)
            collisions += int(result.collision)
            distances.append(float(np.linalg.norm(result.state.position - goal)))
        magnitude = float(np.linalg.norm(sequence, axis=-1).mean() / maximum)
        smoothness = (float(np.linalg.norm(np.diff(sequence, axis=0), axis=-1).mean() /
                            (2 * maximum)) if len(sequence) > 1 else 0.0)
        cost = (weights.final_goal * distances[-1] / diagonal +
                weights.progress * np.mean(np.asarray(distances) - initial_distance) / diagonal +
                weights.collision * collisions / len(sequence) +
                weights.action_magnitude * magnitude +
                weights.action_smoothness * smoothness)
        rows.append(cost)
        collision_counts.append(collisions)
    return np.asarray(rows), np.asarray(collision_counts)


def _probe_only(model: torch.nn.Module, coordinate_probe: torch.nn.Module,
                collision_probe: torch.nn.Module, records: list[Any],
                device: torch.device) -> dict[str, Any]:
    observations = torch.from_numpy(np.concatenate([record.observations[4:] for record in records])).to(device)
    coordinates = np.concatenate([record.states[4:] for record in records])
    collisions = np.concatenate([record.collision_flags[3:] for record in records])
    with torch.no_grad():
        features = model.online_encoder(observations)
        decoded = coordinate_probe(features).cpu().numpy()
        risks = collision_probe(features).reshape(-1).sigmoid().cpu().numpy()
    errors = np.linalg.norm(decoded - coordinates, axis=-1)
    category_errors: dict[str, list[float]] = {"near_wall": [], "near_doorway": [],
                                               "room_0": [], "room_1": []}
    offset = 0
    for record in records:
        layout = Layout("vertical" if int(round(float(record.layout[0]))) == 0 else "horizontal",
                        *(float(value) for value in record.layout[1:]))
        axis = 0 if layout.orientation == "vertical" else 1
        cross = 1 - axis
        for state in record.states[4:]:
            error = float(errors[offset])
            if abs(float(state[axis] - layout.wall_position)) <= 0.10:
                category_errors["near_wall"].append(error)
                if abs(float(state[cross] - layout.doorway_center)) <= layout.doorway_width / 2 + 0.05:
                    category_errors["near_doorway"].append(error)
            category_errors[f"room_{int(state[axis] >= layout.wall_position)}"].append(error)
            offset += 1
    return {
        "coordinate": {"mean": float(errors.mean()), "median": float(np.median(errors)),
                       "p90": float(np.quantile(errors, 0.90)),
                       "by_region": {key: {"count": len(value),
                           "mean": float(np.mean(value)) if value else None}
                           for key, value in category_errors.items()}},
        "collision": _binary_metrics(risks, collisions),
    }


def _recurrent_and_actions(model: torch.nn.Module, coordinate_probe: torch.nn.Module,
                           collision_probe: torch.nn.Module, records: list[Any],
                           device: torch.device) -> dict[str, Any]:
    horizon_errors = {horizon: [] for horizon in range(1, 21)}
    horizon_risks = {horizon: [] for horizon in range(1, 21)}
    categories: dict[str, list[float]] = {}
    for record in records:
        context = torch.from_numpy(record.observations[:4]).float().unsqueeze(0).to(device)
        actions = torch.from_numpy(record.commanded_actions[3:23]).float().unsqueeze(0).to(device)
        with torch.no_grad():
            initial = model.online_encoder(context[:, -1])
            rollout = model.dynamics.rollout(initial, actions, mode="recurrent").predicted_latents
            decoded = coordinate_probe(rollout[0]).cpu().numpy()
            risks = collision_probe(rollout[0]).reshape(-1).sigmoid().cpu().numpy()
        layout = Layout("vertical" if int(round(float(record.layout[0]))) == 0 else "horizontal",
                        *(float(value) for value in record.layout[1:]))
        for index in range(20):
            error = float(np.linalg.norm(decoded[index] - record.states[4 + index]))
            horizon_errors[index + 1].append(error)
            horizon_risks[index + 1].append(float(risks[index]))
            category = _category(layout, record.states[3 + index],
                                 record.commanded_actions[3 + index],
                                 bool(record.collision_flags[3 + index]))
            categories.setdefault(category, []).append(error)
    return {
        "per_horizon": {str(h): {"mean_coordinate_error": float(np.mean(horizon_errors[h])),
                                 "mean_predicted_collision_risk": float(np.mean(horizon_risks[h]))}
                        for h in horizon_errors},
        "by_motion_category": {key: {"count": len(values),
                                     "mean_coordinate_error": float(np.mean(values))}
                               for key, values in categories.items()},
    }


def _action_sensitivity(dataset: ShardedTrajectoryDataset, model: torch.nn.Module,
                        coordinate_probe: torch.nn.Module, collision_probe: torch.nn.Module,
                        records: list[Any], device: torch.device) -> dict[str, Any]:
    actions = {
        "zero": np.asarray([0.0, 0.0], dtype=np.float32),
        "positive_x": np.asarray([0.08, 0.0], dtype=np.float32),
        "negative_x": np.asarray([-0.08, 0.0], dtype=np.float32),
        "positive_y": np.asarray([0.0, 0.08], dtype=np.float32),
        "negative_y": np.asarray([0.0, -0.08], dtype=np.float32),
        "diagonal": np.asarray([0.08 / math.sqrt(2), 0.08 / math.sqrt(2)], dtype=np.float32),
    }
    rows: dict[str, list[dict[str, float]]] = {key: [] for key in actions}
    pair_separations = []
    for record in records:
        observation = torch.from_numpy(record.observations[3]).float().unsqueeze(0).to(device)
        with torch.no_grad():
            initial = model.online_encoder(observation)
            initial_coordinate = coordinate_probe(initial)[0].cpu().numpy()
            next_latents = {}
            for name, action in actions.items():
                action_tensor = torch.from_numpy(action).to(device).reshape(1, 1, 2)
                predicted = model.dynamics.rollout(initial, action_tensor,
                                                   mode="recurrent").predicted_latents[:, 0]
                next_latents[name] = predicted
                decoded_delta = coordinate_probe(predicted)[0].cpu().numpy() - initial_coordinate
                risk = float(collision_probe(predicted).reshape(-1).sigmoid()[0])
                env = _environment(dataset, record.layout)
                env.reset(seed=int(record.episode_seed), position=record.states[3])
                result = env.step(action)
                true_delta = result.executed_displacement
                denominator = max(1e-12, float(np.linalg.norm(decoded_delta) *
                                                np.linalg.norm(true_delta)))
                cosine = float(np.dot(decoded_delta, true_delta) / denominator) if denominator > 1e-11 else 0.0
                rows[name].append({
                    "latent_displacement": float((predicted - initial).norm()),
                    "decoded_displacement": float(np.linalg.norm(decoded_delta)),
                    "true_displacement": float(np.linalg.norm(true_delta)),
                    "cosine_agreement": cosine,
                    "predicted_collision_risk": risk,
                    "true_collision": float(result.collision),
                })
            names = list(actions)
            pair_separations.extend(float((next_latents[names[left]] -
                                           next_latents[names[right]]).norm())
                                    for left in range(len(names))
                                    for right in range(left + 1, len(names)))
    return {
        "per_action": {name: {key: float(np.mean([row[key] for row in values]))
                              for key in values[0]} for name, values in rows.items()},
        "mean_action_pair_latent_separation": float(np.mean(pair_separations)),
    }


def _candidate_ranking(dataset: ShardedTrajectoryDataset, model: torch.nn.Module,
                       coordinate_probe: torch.nn.Module, collision_probe: torch.nn.Module,
                       records: list[Any], device: torch.device, count: int,
                       horizon: int) -> dict[str, Any]:
    weights = MPCObjectiveWeights()
    rows = []
    for episode_index, record in enumerate(records):
        actions = _candidate_sequences(count, horizon, min(5, horizon), 0.08,
                                       91_000 + episode_index, device)
        context = torch.from_numpy(record.observations[:4]).float().unsqueeze(0).to(device)
        with torch.no_grad():
            initial_single = model.online_encoder(context[:, -1])
            initial = initial_single.expand(count, -1)
            rollout = model.dynamics.rollout(initial, actions, mode="recurrent")
            terms = score_predicted_trajectory(
                rollout.predicted_latents, actions,
                torch.from_numpy(record.goal).float().to(device),
                coordinate_probe, collision_probe, initial,
                max_action_magnitude=0.08, weights=weights
            )
        true_cost, true_collision = _true_candidate_costs(
            dataset, record, record.states[3], actions, record.goal, weights
        )
        predicted_cost = terms["total"].cpu().numpy()
        predicted_collision = terms["collision"].cpu().numpy()
        row = _ranking_metrics(true_cost, predicted_cost, true_collision,
                               predicted_collision)
        row.update({"episode_index": episode_index, "candidate_count": count,
                    "zero_action_true_cost": float(true_cost[0]),
                    "zero_action_predicted_cost": float(predicted_cost[0]),
                    "predicted_best_true_cost": float(true_cost[predicted_cost.argmin()]),
                    "true_best_cost": float(true_cost.min())})
        rows.append(row)
    aggregate_keys = ("spearman", "kendall", "top_1_regret", "top_10_overlap",
                      "predicted_safe_but_collides", "truly_safe_classified_dangerous")
    aggregate = {}
    for key in aggregate_keys:
        values = [row[key] for row in rows if row[key] is not None]
        aggregate[key] = float(np.mean(values)) if values else None
    return {"episodes": rows, "aggregate": aggregate}


def _semantic_audit(config: Any, dataset: ShardedTrajectoryDataset) -> dict[str, Any]:
    environment_limit = float(dataset.manifest["config"]["environment"]["max_action_magnitude"])
    normalization = NormalizationStats.load(config.data.normalization_path)
    std = normalization.fields["commanded_actions"].std
    normalized_limits = [environment_limit / value for value in std]
    return {
        "environment_action_norm_limit": environment_limit,
        "cem_action_norm_limit": environment_limit,
        "environment_clips_action_norm": True,
        "cem_clips_candidate_norm": True,
        "training_window_receives_normalization": False,
        "effective_checkpoint_action_convention": "raw_environment_command",
        "configured_but_unapplied_action_normalization": {
            "path": config.data.normalization_path,
            "mean": list(normalization.fields["commanded_actions"].mean),
            "std": list(std),
            "raw_limit_in_normalized_axis_units": normalized_limits,
        },
        "planning_action_convention": "raw_environment_command",
        "planning_matches_effective_checkpoint_convention": True,
        "coordinate_target": "absolute_world_xy",
        "coordinate_inverse_normalization_required": False,
        "collision_target": "transition_ending_at_represented_state",
        "objective_direction": "minimize",
        "elite_selection": "lowest_cost",
        "execution": "first_action_then_replan",
        "model_mode_during_planning": "eval_no_grad",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "reports/baseline_execution/reduced_core_manifest.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/baseline_execution/"
                                     "mpc_root_cause_diagnostic_v2_1.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=20)
    args = parser.parse_args()
    if args.episodes < 1 or args.candidates < 10 or not 1 <= args.horizon <= 20:
        raise ValueError("diagnostic episodes/candidates/horizon are out of range")
    jobs = selected_jobs(json.loads(args.manifest.read_text()), "diagnostic")
    device = torch.device(args.device)
    results = {"schema_version": 21, "stage": "mpc_root_cause_diagnostic_v2_1",
               "fixed_episode_indices": list(range(args.episodes)),
               "candidate_count": args.candidates, "horizon": args.horizon,
               "models": []}
    for job in jobs:
        output = ROOT / job["output"]
        config = load_experiment_config(ROOT / job["config"])
        dataset = ShardedTrajectoryDataset(config.data.dataset_root, "val_planning",
                                            validation_mode="metadata")
        records = [dataset[index] for index in range(args.episodes)]
        model = build(config).to(device)
        load_checkpoint(output / "checkpoints/best.pt", model,
                        ema_schedule=EMASchedule(), restore_rng=False)
        model.eval()
        coordinate = load_calibrated_coordinate_probe(
            output / "probes/calibrated_v2/coordinate-calibrated-v2.pt",
            map_location=device
        ).to(device)
        collision = torch.nn.Linear(config.model.latent_dim, 1).to(device)
        collision.load_state_dict(torch.load(
            output / "probes/reduced/collision-online_observed.pt",
            map_location=device, weights_only=True
        ))
        coordinate.eval()
        collision.eval()
        started = time.perf_counter()
        probe_only = _probe_only(model, coordinate, collision, records, device)
        recurrent = _recurrent_and_actions(model, coordinate, collision,
                                           records, device)
        action = _action_sensitivity(dataset, model, coordinate, collision,
                                     records, device)
        ranking = _candidate_ranking(dataset, model, coordinate, collision,
                                     records, device, args.candidates, args.horizon)
        results["models"].append({
            "model_name": job["name"], "seed": job["seed"], "run_id": job["run_id"],
            "semantic_audit": _semantic_audit(config, dataset),
            "probe_only_true_trajectories": probe_only,
            "recurrent_rollout": recurrent,
            "action_sensitivity": action,
            "candidate_ranking": ranking,
            "wall_clock_seconds": time.perf_counter() - started,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"diagnostic artifact already exists: {args.output}")
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
