"""Deterministic frozen-feature linear probes."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class ProbeFit:
    model: nn.Linear
    losses: list[float]


def fit_linear_probe(features: torch.Tensor, targets: torch.Tensor, output_dim: int,
                     epochs: int = 100, learning_rate: float = 1e-2, seed: int = 0,
                     positive_weight: float | None = None) -> ProbeFit:
    if features.ndim != 2 or targets.shape[0] != features.shape[0]:
        raise ValueError("probe features must be [N,D] with N aligned targets")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Linear(features.shape[1], output_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    detached = features.detach()
    for _ in range(epochs):
        prediction = model(detached)
        if output_dim == 1:
            weight = None if positive_weight is None else torch.tensor([positive_weight], dtype=prediction.dtype)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction[:, 0], targets.float(), pos_weight=weight)
        else:
            loss = nn.functional.mse_loss(prediction, targets)
        optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
    return ProbeFit(model, losses)
