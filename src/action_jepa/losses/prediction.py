"""Masked, horizon-aware latent prediction objectives."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class PredictionLossOutput:
    loss: torch.Tensor
    per_horizon: torch.Tensor
    valid_target_count: torch.Tensor
    predicted_norm: torch.Tensor
    target_norm: torch.Tensor


def masked_prediction_loss(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                           gamma: float = 1.0, kind: str = "mse") -> PredictionLossOutput:
    if predicted.shape != target.shape or mask.shape != predicted.shape[:2]:
        raise ValueError("prediction/target/mask shapes must be [B,H,D], [B,H,D], [B,H]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0,1]")
    target = target.detach()
    if kind == "mse":
        element = (predicted - target).square().mean(dim=-1)
    elif kind == "normalized_mse":
        element = (F.normalize(predicted, dim=-1) - F.normalize(target, dim=-1)).square().mean(dim=-1)
    elif kind == "cosine":
        element = 1.0 - F.cosine_similarity(predicted, target, dim=-1)
    else:
        raise ValueError(f"unknown prediction loss: {kind}")
    valid = mask.to(element.dtype)
    counts = valid.sum(dim=0)
    per_horizon = (element * valid).sum(dim=0) / counts.clamp_min(1.0)
    weights = gamma ** torch.arange(predicted.shape[1], device=predicted.device, dtype=predicted.dtype)
    active = counts > 0
    loss = (per_horizon * weights * active).sum() / (weights * active).sum().clamp_min(1.0)
    return PredictionLossOutput(loss, per_horizon, valid.sum(), predicted.norm(dim=-1).mean(), target.norm(dim=-1).mean())
