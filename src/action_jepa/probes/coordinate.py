"""Coordinate-probe metrics in world units."""

from __future__ import annotations
import torch
from .linear import ProbeFit, fit_linear_probe


def fit_coordinate_probe(features: torch.Tensor, coordinates: torch.Tensor, **kwargs) -> ProbeFit:
    return fit_linear_probe(features, coordinates.float(), 2, **kwargs)


@torch.no_grad()
def coordinate_metrics(model: torch.nn.Module, features: torch.Tensor,
                       coordinates: torch.Tensor) -> dict[str, float]:
    error = model(features) - coordinates
    mse = error.square().mean(dim=0)
    mean = float(mse.mean()); euclidean = float(error.norm(dim=-1).mean())
    return {"x_mse": float(mse[0]), "y_mse": float(mse[1]), "mean_coordinate_mse": mean,
            "euclidean_position_error": euclidean, "normalized_mean_mse": mean,
            "world_unit_mean_mse": mean, "world_unit_euclidean_error": euclidean}
