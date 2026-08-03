"""Latent rollout metrics for baseline models."""

from __future__ import annotations

import time
import torch

from action_jepa.losses import collapse_diagnostics, masked_prediction_loss
from action_jepa.models import JEPA


@torch.no_grad()
def evaluate_rollout(model: JEPA, batch: dict[str, torch.Tensor]) -> dict[str, object]:
    model.eval()
    context, targets = batch["context_observations"], batch["target_observations"]
    actions, mask = batch["prediction_actions"], batch["target_valid_mask"]
    started = time.perf_counter()
    recurrent = model(context, targets, actions, mask, "recurrent")
    latency = time.perf_counter() - started
    teacher = model(context, targets, actions, mask, "teacher_forced")
    recurrent_loss = masked_prediction_loss(recurrent.predicted_latents, recurrent.target_latents, mask)
    teacher_loss = masked_prediction_loss(teacher.predicted_latents, teacher.target_latents, mask)
    shuffled = model(context, targets, actions.flip(0), mask, "recurrent")
    shuffled_loss = masked_prediction_loss(shuffled.predicted_latents, shuffled.target_latents, mask)
    diagnostics = collapse_diagnostics(recurrent.predicted_latents, mask)
    return {"one_step_latent_mse": float(recurrent_loss.per_horizon[0]),
            "per_horizon_latent_mse": [float(value) for value in recurrent_loss.per_horizon],
            "recurrent_rollout_mse": float(recurrent_loss.loss),
            "teacher_forced_rollout_mse": float(teacher_loss.loss),
            "action_shuffling_degradation": float(shuffled_loss.loss - recurrent_loss.loss),
            "inference_latency_seconds": latency,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "collapse_diagnostics": {key: float(value) for key, value in diagnostics.items()}}
