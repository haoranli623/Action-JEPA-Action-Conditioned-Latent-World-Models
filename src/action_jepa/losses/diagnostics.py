"""Interpretable latent-collapse diagnostics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def collapse_diagnostics(representations: torch.Tensor, mask: torch.Tensor,
                         threshold: float = 1.0) -> dict[str, torch.Tensor]:
    values = representations[mask.bool()]
    zero = representations.sum() * 0.0
    if not len(values):
        return {key: zero for key in ("average_latent_variance", "fraction_below_threshold",
                                      "mean_pairwise_cosine", "effective_rank")}
    variances = values.var(dim=0, unbiased=False)
    if len(values) > 1:
        normalized = F.normalize(values, dim=-1)
        similarity = normalized @ normalized.T
        mean_cosine = (similarity.sum() - len(values)) / (len(values) * (len(values) - 1))
        singular = torch.linalg.svdvals(values - values.mean(dim=0))
        probabilities = singular.square() / singular.square().sum().clamp_min(1e-12)
        effective_rank = torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum())
    else:
        mean_cosine, effective_rank = zero, zero
    return {"average_latent_variance": variances.mean(),
            "fraction_below_threshold": (variances.sqrt() < threshold).float().mean(),
            "mean_pairwise_cosine": mean_cosine, "effective_rank": effective_rank}
