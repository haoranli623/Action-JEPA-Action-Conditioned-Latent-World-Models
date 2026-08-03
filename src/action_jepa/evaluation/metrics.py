from __future__ import annotations
import torch
import torch.nn.functional as F


def horizon_metrics(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                    horizons: tuple[int, ...]) -> dict[int, dict | None]:
    results: dict[int, dict | None] = {}
    for horizon in horizons:
        index = horizon - 1
        if index >= predicted.shape[1] or not bool(mask[:, index].any()):
            results[horizon] = None; continue
        active = mask[:, index].bool(); left, right = predicted[active, index], target[active, index]
        results[horizon] = {"latent_mse": float((left - right).square().mean()),
                            "normalized_latent_mse": float((F.normalize(left, dim=-1) - F.normalize(right, dim=-1)).square().mean()),
                            "cosine_similarity": float(F.cosine_similarity(left, right, dim=-1).mean()),
                            "cumulative_drift": float((predicted[active, :horizon] - target[active, :horizon]).norm(dim=-1).sum(dim=-1).mean())}
    return results
