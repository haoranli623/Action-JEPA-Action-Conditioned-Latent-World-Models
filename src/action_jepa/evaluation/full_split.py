"""Full-split recurrent evaluation with weighted, incremental aggregation."""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F

from action_jepa.evaluation.action_sensitivity import action_sensitivity
from action_jepa.models import JEPA


@dataclass
class WeightedMetricAccumulator:
    weighted_sums: dict[str, float] = field(default_factory=dict)
    weights: dict[str, int] = field(default_factory=dict)

    def update(self, metrics: dict[str, float], weight: int) -> None:
        if weight < 0:
            raise ValueError("metric weight must be nonnegative")
        if weight == 0:
            return
        for key, value in metrics.items():
            if not math.isfinite(float(value)):
                raise FloatingPointError(f"non-finite evaluation metric {key}={value}")
            self.weighted_sums[key] = self.weighted_sums.get(key, 0.0) + float(value) * weight
            self.weights[key] = self.weights.get(key, 0) + weight

    def mean(self) -> dict[str, float]:
        return {key: self.weighted_sums[key] / self.weights[key] for key in sorted(self.weighted_sums)}


def _horizon_metrics(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                     horizon: int) -> tuple[dict[str, float], int]:
    index = horizon - 1
    if index >= predicted.shape[1]:
        return {}, 0
    active = mask[:, index].bool()
    weight = int(active.sum())
    if weight == 0:
        return {}, 0
    left, right = predicted[active, index], target[active, index]
    prefix_mask = mask[active, :horizon].to(left.dtype)
    drift = (predicted[active, :horizon] - target[active, :horizon]).norm(dim=-1) * prefix_mask
    mse = float((left - right).square().mean())
    return {"prediction_loss": mse, "latent_mse": mse,
            "normalized_latent_mse": float((F.normalize(left, dim=-1) - F.normalize(right, dim=-1)).square().mean()),
            "cosine_similarity": float(F.cosine_similarity(left, right, dim=-1).mean()),
            "cumulative_drift": float(drift.sum(dim=-1).mean())}, weight


@torch.no_grad()
def evaluate_full_split(model: JEPA, batches: Iterable[dict[str, torch.Tensor]],
                        horizons: tuple[int, ...], device: str | torch.device,
                        seed: int = 0, include_action_sensitivity: bool = True,
                        progress: Callable[[dict[str, Any]], None] | None = None,
                        failure_case_count: int = 0) -> dict[str, Any]:
    """Evaluate every batch exactly once and aggregate by effective target count."""
    model.eval()
    target_device = torch.device(device)
    per_horizon = {horizon: WeightedMetricAccumulator() for horizon in horizons}
    sensitivity = WeightedMetricAccumulator()
    failures: list[tuple[float, int, dict[str, Any]]] = []
    num_batches = total_samples = total_targets = serial = 0
    elapsed = 0.0
    for batch_index, batch in enumerate(batches):
        moved = {key: value.to(target_device) for key, value in batch.items()}
        started = time.perf_counter()
        output = model(moved["context_observations"], moved["target_observations"],
                       moved["prediction_actions"], moved["target_valid_mask"], "recurrent")
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        elapsed += time.perf_counter() - started
        num_batches += 1
        batch_size = int(moved["context_observations"].shape[0])
        total_samples += batch_size
        batch_targets = int(output.valid_mask.sum())
        total_targets += batch_targets
        batch_counts: dict[str, int] = {}
        for horizon in horizons:
            metrics, weight = _horizon_metrics(output.predicted_latents, output.target_latents,
                                               output.valid_mask, horizon)
            per_horizon[horizon].update(metrics, weight)
            batch_counts[str(horizon)] = weight
        if include_action_sensitivity:
            values = action_sensitivity(model, moved["context_observations"], moved["target_observations"],
                                        moved["prediction_actions"], moved["target_valid_mask"], seed + batch_index)
            sensitivity.update(values, batch_targets)
        if failure_case_count > 0:
            horizon = max((value for value in horizons if value <= output.predicted_latents.shape[1]), default=None)
            if horizon is not None:
                index = horizon - 1
                losses = (output.predicted_latents[:, index] - output.target_latents[:, index]).square().mean(dim=-1)
                active = output.valid_mask[:, index].bool()
                for row in torch.nonzero(active, as_tuple=False).flatten().tolist():
                    value = float(losses[row]); serial += 1
                    item = {"batch_index": batch_index, "batch_row": row, "horizon": horizon, "latent_mse": value}
                    for key in ("episode_id", "start_index", "episode_seed"):
                        if key in batch: item[key] = int(batch[key][row])
                    candidate = (value, serial, item)
                    if len(failures) < failure_case_count: heapq.heappush(failures, candidate)
                    elif value > failures[0][0]: heapq.heapreplace(failures, candidate)
        if progress is not None:
            progress({"schema_version": 1, "batch_index": batch_index, "num_batches_processed": num_batches,
                      "batch_size": batch_size, "batch_effective_targets": batch_targets,
                      "effective_targets_by_horizon": batch_counts, "cumulative_samples": total_samples,
                      "cumulative_effective_targets": total_targets})
    if num_batches == 0:
        raise ValueError("full-split evaluation received no batches")
    horizon_rows = {}
    for horizon, accumulator in per_horizon.items():
        values = accumulator.mean()
        horizon_rows[str(horizon)] = ({"status": "available",
            "effective_valid_targets": accumulator.weights.get("latent_mse", 0), **values}
            if values else {"status": "unavailable", "effective_valid_targets": 0})
    return {"schema_version": 1, "aggregation": "dataset_mean", "num_batches": num_batches,
            "num_samples": total_samples, "effective_valid_targets": total_targets, "horizons": horizon_rows,
            "action_sensitivity": sensitivity.mean() if include_action_sensitivity else None,
            "efficiency": {"inference_seconds": elapsed,
                "throughput_samples_per_second": total_samples / max(elapsed, 1e-12),
                "peak_gpu_memory_bytes": (torch.cuda.max_memory_allocated(target_device)
                                          if target_device.type == "cuda" else 0)},
            "failure_cases": [item for _, _, item in sorted(failures, reverse=True)]}
