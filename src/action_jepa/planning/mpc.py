"""Deterministic latent MPC.

``latent_random_shooting`` is the preserved v1 implementation. MPC v2 uses
bounded, temporally chunked cross-entropy search and a whole-trajectory cost.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from action_jepa.models import JEPA


@dataclass(frozen=True)
class MPCResult:
    action: torch.Tensor
    action_sequence: torch.Tensor
    predicted_goal_distance: float
    candidate_count: int
    horizon: int


@dataclass(frozen=True)
class MPCObjectiveWeights:
    """Nonnegative weights for normalized terms that are all minimized."""

    final_goal: float = 1.0
    progress: float = 0.25
    collision: float = 2.0
    action_magnitude: float = 0.01
    action_smoothness: float = 0.05

    def __post_init__(self) -> None:
        values = tuple(self.__dict__.values())
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("MPC objective weights must be finite and nonnegative")
        if self.final_goal <= 0 or self.collision <= 0:
            raise ValueError("MPC v2 requires positive final-goal and collision weights")


@dataclass(frozen=True)
class CEMConfig:
    population_size: int = 512
    elite_fraction: float = 0.1
    iterations: int = 3
    horizon: int = 20
    action_chunks: int = 5
    initial_mean: tuple[float, float] = (0.0, 0.0)
    initial_std_fraction: float = 0.75
    minimum_std_fraction: float = 0.05

    def __post_init__(self) -> None:
        if self.population_size < 2 or self.iterations < 1 or self.horizon < 1:
            raise ValueError("CEM population, iterations, and horizon must be positive")
        if not 0 < self.elite_fraction <= 1:
            raise ValueError("CEM elite fraction must be in (0, 1]")
        if not 1 <= self.action_chunks <= self.horizon:
            raise ValueError("CEM action chunks must lie in [1, horizon]")
        if len(self.initial_mean) != 2 or not all(math.isfinite(value) for value in self.initial_mean):
            raise ValueError("CEM initial mean must be a finite 2D action")
        if self.initial_std_fraction <= 0 or self.minimum_std_fraction <= 0:
            raise ValueError("CEM standard deviations must be positive")


@dataclass(frozen=True)
class CEMResult:
    action_sequence: torch.Tensor
    cost: float
    iteration_best_costs: tuple[float, ...]
    iteration_diagnostics: tuple[dict[str, float], ...] = ()


@dataclass(frozen=True)
class MPCV2Result:
    action: torch.Tensor
    action_sequence: torch.Tensor
    total_cost: float
    objective_terms: dict[str, float]
    candidate_count: int
    horizon: int
    iterations: int
    search_diagnostics: tuple[dict[str, float], ...] = ()


@torch.no_grad()
def latent_random_shooting(model: JEPA, context_observations: torch.Tensor, goal: torch.Tensor,
                           coordinate_probe: torch.nn.Module, *, candidate_count: int = 256,
                           horizon: int = 20, max_action_magnitude: float = 0.12,
                           seed: int = 0) -> MPCResult:
    if candidate_count <= 0 or horizon <= 0 or max_action_magnitude <= 0:
        raise ValueError("candidate count, horizon, and action magnitude must be positive")
    if context_observations.ndim == 4:
        context_observations = context_observations.unsqueeze(0)
    if context_observations.shape[0] != 1 or goal.numel() != 2:
        raise ValueError("MPC expects one context trajectory and one 2D goal")
    device = next(model.parameters()).device
    context = context_observations.to(device)
    goal = goal.reshape(1, 2).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    actions = torch.rand((candidate_count, horizon, 2), generator=generator, device=device) * 2 - 1
    norms = actions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radii = torch.rand((candidate_count, horizon, 1), generator=generator, device=device).sqrt()
    actions = actions / norms.clamp_min(1.0) * radii * max_action_magnitude
    initial = model.online_encoder(context[:, -1]).expand(candidate_count, -1)
    rollout = model.dynamics.rollout(initial, actions, mode="recurrent")
    predicted_positions = coordinate_probe(rollout.predicted_latents[:, -1])
    distances = (predicted_positions - goal).norm(dim=-1)
    best = int(distances.argmin())
    sequence = actions[best].detach().cpu()
    return MPCResult(sequence[0], sequence, float(distances[best]), candidate_count, horizon)


def _bounded_actions(actions: torch.Tensor, maximum: float) -> torch.Tensor:
    norms = actions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return actions * (maximum / norms).clamp_max(1.0)


def _expand_chunks(chunks: torch.Tensor, horizon: int) -> torch.Tensor:
    indices = (torch.arange(horizon, device=chunks.device) * chunks.shape[1] // horizon).long()
    return chunks.index_select(1, indices)


def score_predicted_trajectory(
    predicted_latents: torch.Tensor,
    actions: torch.Tensor,
    goal: torch.Tensor,
    coordinate_probe: torch.nn.Module,
    collision_probe: torch.nn.Module,
    initial_latent: torch.Tensor,
    *,
    max_action_magnitude: float,
    world_diagonal: float = math.sqrt(2.0),
    weights: MPCObjectiveWeights = MPCObjectiveWeights(),
) -> dict[str, torch.Tensor]:
    """Return normalized per-candidate costs for every MPC v2 term.

    Goal distances are divided by the world diagonal. Progress is mean change
    from initial goal distance, so progress toward the goal is negative.
    Collision cost is mean sigmoid probability. Magnitude is divided by the
    action limit; smoothness is divided by twice that limit.
    """
    if collision_probe is None:
        raise ValueError("MPC v2 requires a collision probe")
    if predicted_latents.ndim != 3 or actions.shape[:2] != predicted_latents.shape[:2]:
        raise ValueError("predicted latents/actions must be aligned [B,H,*]")
    if max_action_magnitude <= 0 or world_diagonal <= 0:
        raise ValueError("action magnitude and world diagonal must be positive")
    batch, horizon = actions.shape[:2]
    goal = goal.reshape(1, 1, 2).to(predicted_latents)
    positions = coordinate_probe(predicted_latents.reshape(batch * horizon, -1)).reshape(batch, horizon, 2)
    initial = coordinate_probe(initial_latent).reshape(batch, 1, 2)
    distances = (positions - goal).norm(dim=-1)
    initial_distance = (initial - goal).norm(dim=-1)
    collision_logits = collision_probe(predicted_latents.reshape(batch * horizon, -1)).reshape(batch, horizon, -1)
    if collision_logits.shape[-1] != 1:
        raise ValueError("collision probe must emit one logit per latent")
    collision_probability = collision_logits[..., 0].sigmoid()
    final_goal = distances[:, -1] / world_diagonal
    progress = ((distances - initial_distance) / world_diagonal).mean(dim=1)
    collision = collision_probability.mean(dim=1)
    action_magnitude = actions.norm(dim=-1).mean(dim=1) / max_action_magnitude
    if horizon > 1:
        action_smoothness = actions.diff(dim=1).norm(dim=-1).mean(dim=1) / (2 * max_action_magnitude)
    else:
        action_smoothness = torch.zeros_like(final_goal)
    total = (weights.final_goal * final_goal + weights.progress * progress +
             weights.collision * collision + weights.action_magnitude * action_magnitude +
             weights.action_smoothness * action_smoothness)
    return {"total": total, "final_goal": final_goal, "progress": progress,
            "collision": collision, "action_magnitude": action_magnitude,
            "action_smoothness": action_smoothness,
            "predicted_initial_distance": initial_distance[:, 0],
            "predicted_final_distance": distances[:, -1],
            "predicted_distance_progress": initial_distance[:, 0] - distances[:, -1]}


@torch.no_grad()
def cem_optimize_actions(
    score: Callable[[torch.Tensor], torch.Tensor],
    config: CEMConfig,
    *,
    max_action_magnitude: float,
    device: torch.device | str = "cpu",
    seed: int = 0,
    initial_action_sequence: torch.Tensor | None = None,
) -> CEMResult:
    """Minimize ``score`` using deterministic bounded, chunked CEM."""
    if max_action_magnitude <= 0:
        raise ValueError("maximum action magnitude must be positive")
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    if initial_action_sequence is None:
        mean = torch.tensor(config.initial_mean, dtype=torch.float32, device=device).repeat(config.action_chunks, 1)
    else:
        initial = initial_action_sequence.to(device=device, dtype=torch.float32)
        if initial.shape != (config.horizon, 2):
            raise ValueError("initial action sequence must have shape [horizon, 2]")
        indices = (torch.arange(config.horizon, device=device) * config.action_chunks // config.horizon).long()
        mean = torch.stack([initial[indices == i].mean(0) for i in range(config.action_chunks)])
    mean = _bounded_actions(mean, max_action_magnitude)
    std = torch.full_like(mean, config.initial_std_fraction * max_action_magnitude)
    minimum_std = config.minimum_std_fraction * max_action_magnitude
    elite_count = max(1, math.ceil(config.population_size * config.elite_fraction))
    best_sequence: torch.Tensor | None = None
    best_cost = float("inf")
    history: list[float] = []
    diagnostics: list[dict[str, float]] = []
    for _ in range(config.iterations):
        noise = torch.randn((config.population_size, config.action_chunks, 2),
                            generator=generator, device=device)
        samples = _bounded_actions(mean.unsqueeze(0) + std.unsqueeze(0) * noise, max_action_magnitude)
        samples[0] = mean
        sequences = _expand_chunks(samples, config.horizon)
        costs = score(sequences)
        if costs.shape != (config.population_size,) or not bool(torch.isfinite(costs).all()):
            raise FloatingPointError("CEM score must return one finite cost per candidate")
        order = costs.argsort()
        iteration_best = float(costs[order[0]])
        history.append(iteration_best)
        if iteration_best < best_cost:
            best_cost = iteration_best
            best_sequence = sequences[order[0]].detach().clone()
        elites = samples[order[:elite_count]]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0, unbiased=False).clamp_min(minimum_std)
        diagnostics.append({
            "best_cost": iteration_best,
            "mean_action_norm": float(mean.norm(dim=-1).mean()),
            "mean_std": float(std.mean()),
            "minimum_std": float(std.min()),
            "maximum_std": float(std.max()),
            "elite_action_diversity": float(
                elites.reshape(elite_count, -1).std(dim=0, unbiased=False).mean()
            ),
        })
    assert best_sequence is not None
    if float(best_sequence.norm(dim=-1).max()) > max_action_magnitude + 1e-6:
        raise RuntimeError("CEM produced an out-of-range action")
    return CEMResult(best_sequence, best_cost, tuple(history), tuple(diagnostics))


@torch.no_grad()
def latent_cem_mpc(
    model: JEPA,
    context_observations: torch.Tensor,
    goal: torch.Tensor,
    coordinate_probe: torch.nn.Module,
    collision_probe: torch.nn.Module,
    *,
    cem: CEMConfig = CEMConfig(),
    objective: MPCObjectiveWeights = MPCObjectiveWeights(),
    max_action_magnitude: float = 0.12,
    world_diagonal: float = math.sqrt(2.0),
    seed: int = 0,
    initial_action_sequence: torch.Tensor | None = None,
) -> MPCV2Result:
    """Plan with learned recurrent dynamics and collision-aware CEM."""
    if collision_probe is None:
        raise ValueError("MPC v2 requires a collision probe")
    if context_observations.ndim == 4:
        context_observations = context_observations.unsqueeze(0)
    if context_observations.shape[0] != 1 or goal.numel() != 2:
        raise ValueError("MPC expects one context trajectory and one 2D goal")
    device = next(model.parameters()).device
    context = context_observations.to(device)
    goal_device = goal.reshape(2).to(device)
    initial_single = model.online_encoder(context[:, -1])

    def score(actions: torch.Tensor) -> torch.Tensor:
        initial = initial_single.expand(actions.shape[0], -1)
        rollout = model.dynamics.rollout(initial, actions, mode="recurrent")
        return score_predicted_trajectory(rollout.predicted_latents, actions, goal_device,
            coordinate_probe, collision_probe, initial, max_action_magnitude=max_action_magnitude,
            world_diagonal=world_diagonal, weights=objective)["total"]

    result = cem_optimize_actions(score, cem, max_action_magnitude=max_action_magnitude,
        device=device, seed=seed, initial_action_sequence=initial_action_sequence)
    sequence = result.action_sequence.unsqueeze(0)
    rollout = model.dynamics.rollout(initial_single, sequence, mode="recurrent")
    terms = score_predicted_trajectory(rollout.predicted_latents, sequence, goal_device,
        coordinate_probe, collision_probe, initial_single, max_action_magnitude=max_action_magnitude,
        world_diagonal=world_diagonal, weights=objective)
    scalar_terms = {key: float(value[0]) for key, value in terms.items()}
    cpu_sequence = result.action_sequence.detach().cpu()
    return MPCV2Result(cpu_sequence[0], cpu_sequence, scalar_terms["total"], scalar_terms,
                       cem.population_size, cem.horizon, cem.iterations,
                       result.iteration_diagnostics)
