"""Previous-transition collision probe and balanced metrics."""

from __future__ import annotations
import torch
from .linear import ProbeFit, fit_linear_probe


def fit_collision_probe(features: torch.Tensor, collided: torch.Tensor, **kwargs) -> ProbeFit:
    positives = float(collided.sum()); negatives = float(len(collided) - collided.sum())
    positive_weight = negatives / positives if positives > 0 else None
    return fit_linear_probe(features, collided.float(), 1, positive_weight=positive_weight, **kwargs)


@torch.no_grad()
def collision_metrics(model: torch.nn.Module, features: torch.Tensor, collided: torch.Tensor) -> dict:
    prediction = model(features)[:, 0] >= 0
    truth = collided.bool(); tp = int((prediction & truth).sum()); tn = int((~prediction & ~truth).sum())
    fp = int((prediction & ~truth).sum()); fn = int((~prediction & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / max(1, len(truth)), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "positive_rate": float(truth.float().mean()) if len(truth) else 0.0,
            "confusion_matrix": [[tn, fp], [fn, tp]]}
