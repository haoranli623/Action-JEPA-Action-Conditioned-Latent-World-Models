"""Masked VICReg variance/covariance regularization."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class VICRegOutput:
    loss: torch.Tensor
    variance_loss: torch.Tensor
    covariance_loss: torch.Tensor
    minimum_std: torch.Tensor
    mean_std: torch.Tensor
    off_diagonal_covariance_norm: torch.Tensor
    effective_sample_count: torch.Tensor


def vicreg_regularization(representations: torch.Tensor, mask: torch.Tensor,
                          variance_weight: float = 1.0, covariance_weight: float = 1.0,
                          threshold: float = 1.0, epsilon: float = 1e-4) -> VICRegOutput:
    if mask.shape != representations.shape[:-1]:
        raise ValueError("mask must match representation batch/time dimensions")
    values = representations[mask.bool()]
    count = torch.tensor(values.shape[0], device=representations.device, dtype=representations.dtype)
    if values.shape[0] == 0:
        zero = representations.sum() * 0.0
        return VICRegOutput(zero, zero, zero, zero, zero, zero, count)
    variance = values.var(dim=0, unbiased=False)
    std = torch.sqrt(variance + epsilon)
    variance_loss = F.relu(threshold - std).mean()
    if values.shape[0] < 2:
        covariance_loss = values.sum() * 0.0
        off_norm = covariance_loss
    else:
        centered = values - values.mean(dim=0)
        covariance = centered.T @ centered / (values.shape[0] - 1)
        off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
        covariance_loss = off_diagonal.square().sum() / representations.shape[-1]
        off_norm = torch.linalg.vector_norm(off_diagonal)
    total = variance_weight * variance_loss + covariance_weight * covariance_loss
    return VICRegOutput(total, variance_loss, covariance_loss, std.min(), std.mean(), off_norm, count)
