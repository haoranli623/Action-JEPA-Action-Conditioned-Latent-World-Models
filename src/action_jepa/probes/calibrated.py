"""Versioned nonlinear coordinate calibration on frozen latent features."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn


class CalibratedCoordinateProbe(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, feature_mean: torch.Tensor,
                 feature_std: torch.Tensor):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("feature_mean", feature_mean.reshape(latent_dim).float())
        self.register_buffer("feature_std", feature_std.reshape(latent_dim).float().clamp_min(1e-6))
        self.network = (nn.Linear(latent_dim, 2) if hidden_dim == 0 else
                        nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 2)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network((features - self.feature_mean) / self.feature_std)


class CalibratedCollisionProbe(nn.Module):
    """Unweighted-BCE collision head whose sigmoid is a calibrated risk score."""

    def __init__(self, latent_dim: int, hidden_dim: int, feature_mean: torch.Tensor,
                 feature_std: torch.Tensor):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("feature_mean", feature_mean.reshape(latent_dim).float())
        self.register_buffer("feature_std", feature_std.reshape(latent_dim).float().clamp_min(1e-6))
        self.network = (nn.Linear(latent_dim, 1) if hidden_dim == 0 else
                        nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network((features - self.feature_mean) / self.feature_std)


@dataclass
class CalibratedProbeFit:
    model: CalibratedCoordinateProbe
    selection_metric: float
    candidates: list[dict]


@dataclass
class CalibratedCollisionFit:
    model: CalibratedCollisionProbe
    selection_metric: float
    candidates: list[dict]


@torch.no_grad()
def coordinate_error_distribution(model: nn.Module, features: torch.Tensor,
                                  coordinates: torch.Tensor) -> dict[str, float]:
    errors = (model(features) - coordinates).norm(dim=-1)
    if not len(errors):
        raise ValueError("coordinate metrics require at least one sample")
    return {"count": int(len(errors)), "mean": float(errors.mean()),
            "rmse": float(errors.square().mean().sqrt()), "p50": float(errors.quantile(0.50)),
            "p90": float(errors.quantile(0.90)), "p95": float(errors.quantile(0.95)),
            "maximum": float(errors.max())}


@torch.no_grad()
def collision_risk_metrics(model: nn.Module, features: torch.Tensor,
                           labels: torch.Tensor) -> dict[str, float | list[list[int]]]:
    labels = labels.float()
    logits = model(features).reshape(-1)
    probability = logits.sigmoid()
    prediction = probability >= 0.5
    truth = labels.bool()
    tp = int((prediction & truth).sum()); tn = int((~prediction & ~truth).sum())
    fp = int((prediction & ~truth).sum()); fn = int((~prediction & truth).sum())
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return {"count": int(len(labels)),
        "binary_cross_entropy": float(nn.functional.binary_cross_entropy_with_logits(logits, labels)),
        "brier_score": float((probability - labels).square().mean()),
        "mean_predicted_risk": float(probability.mean()), "positive_rate": float(labels.mean()),
        "accuracy": (tp + tn) / max(1, len(labels)), "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "confusion_matrix": [[tn, fp], [fn, tp]]}


def fit_calibrated_coordinate_probe(
    train_features: torch.Tensor,
    train_coordinates: torch.Tensor,
    validation_sets: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    hidden_dims: tuple[int, ...] = (0, 64, 128),
    epochs: int = 100,
    learning_rate: float = 1e-3,
    batch_size: int = 1024,
    seed: int = 0,
) -> CalibratedProbeFit:
    """Fit on train-ID and select mean position error on val-normal sets."""
    if train_features.ndim != 2 or train_coordinates.shape != (len(train_features), 2):
        raise ValueError("calibration training tensors must be [N,D] and [N,2]")
    if not validation_sets or not hidden_dims or epochs < 1 or batch_size < 1:
        raise ValueError("calibration requires validation sets, candidates, epochs, and batch size")
    if any(dim < 0 for dim in hidden_dims):
        raise ValueError("hidden dimensions must be nonnegative")
    mean = train_features.mean(dim=0)
    std = train_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    candidates: list[dict] = []
    best_metric = math.inf
    best_model: CalibratedCoordinateProbe | None = None
    for candidate_index, hidden_dim in enumerate(hidden_dims):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + candidate_index)
            model = CalibratedCoordinateProbe(train_features.shape[1], hidden_dim, mean, std)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        generator = torch.Generator().manual_seed(seed + 10_000 + candidate_index)
        best_candidate_metric = math.inf
        best_state = None
        best_epoch = 0
        for epoch in range(epochs):
            order = torch.randperm(len(train_features), generator=generator)
            model.train()
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                loss = nn.functional.mse_loss(model(train_features[indices]), train_coordinates[indices])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            model.eval()
            with torch.no_grad():
                metric = sum(float((model(features) - targets).norm(dim=-1).mean())
                             for features, targets in validation_sets.values()) / len(validation_sets)
            if metric < best_candidate_metric:
                best_candidate_metric = metric
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch + 1
        assert best_state is not None
        model.load_state_dict(best_state); model.eval()
        row = {"hidden_dim": hidden_dim, "best_epoch": best_epoch,
               "selection_mean_euclidean_error": best_candidate_metric,
               "validation": {name: coordinate_error_distribution(model, features, targets)
                              for name, (features, targets) in validation_sets.items()}}
        candidates.append(row)
        if best_candidate_metric < best_metric:
            best_metric = best_candidate_metric
            best_model = model
    assert best_model is not None
    return CalibratedProbeFit(best_model, best_metric, candidates)


def fit_calibrated_collision_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    validation_sets: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    hidden_dims: tuple[int, ...] = (0, 64),
    epochs: int = 100,
    learning_rate: float = 1e-3,
    batch_size: int = 1024,
    seed: int = 0,
) -> CalibratedCollisionFit:
    """Fit recurrent collision risk with unweighted BCE and val-normal selection."""
    if train_features.ndim != 2 or train_labels.shape != (len(train_features),):
        raise ValueError("collision calibration tensors must be [N,D] and [N]")
    if not validation_sets or not hidden_dims or epochs < 1 or batch_size < 1:
        raise ValueError("collision calibration requires validation sets, candidates, epochs, and batch size")
    mean = train_features.mean(dim=0)
    std = train_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    candidates: list[dict] = []
    best_metric = math.inf
    best_model: CalibratedCollisionProbe | None = None
    for candidate_index, hidden_dim in enumerate(hidden_dims):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + candidate_index)
            model = CalibratedCollisionProbe(train_features.shape[1], hidden_dim, mean, std)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        generator = torch.Generator().manual_seed(seed + 20_000 + candidate_index)
        best_candidate_metric = math.inf
        best_state = None
        best_epoch = 0
        for epoch in range(epochs):
            order = torch.randperm(len(train_features), generator=generator)
            model.train()
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                logits = model(train_features[indices]).reshape(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, train_labels[indices].float())
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            model.eval()
            with torch.no_grad():
                metric = sum(float(nn.functional.binary_cross_entropy_with_logits(
                    model(features).reshape(-1), labels.float()))
                    for features, labels in validation_sets.values()) / len(validation_sets)
            if metric < best_candidate_metric:
                best_candidate_metric = metric
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch + 1
        assert best_state is not None
        model.load_state_dict(best_state); model.eval()
        row = {"hidden_dim": hidden_dim, "best_epoch": best_epoch,
               "selection_mean_binary_cross_entropy": best_candidate_metric,
               "validation": {name: collision_risk_metrics(model, features, labels)
                              for name, (features, labels) in validation_sets.items()}}
        candidates.append(row)
        if best_candidate_metric < best_metric:
            best_metric = best_candidate_metric
            best_model = model
    assert best_model is not None
    return CalibratedCollisionFit(best_model, best_metric, candidates)


def save_calibrated_coordinate_probe(path: Path, fit: CalibratedProbeFit, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema_version": 2, "kind": "calibrated_coordinate_mlp",
                "latent_dim": fit.model.latent_dim, "hidden_dim": fit.model.hidden_dim,
                "state_dict": fit.model.state_dict(), "selection_metric": fit.selection_metric,
                "metadata": metadata}, path)


def load_calibrated_coordinate_probe(path: Path, *, map_location: str | torch.device = "cpu") -> CalibratedCoordinateProbe:
    if not path.is_file():
        raise FileNotFoundError(f"required calibrated coordinate probe is absent: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema_version") != 2 or payload.get("kind") != "calibrated_coordinate_mlp":
        raise ValueError(f"unsupported calibrated coordinate probe artifact: {path}")
    state = payload["state_dict"]
    model = CalibratedCoordinateProbe(int(payload["latent_dim"]), int(payload["hidden_dim"]),
        state["feature_mean"], state["feature_std"])
    model.load_state_dict(state); model.eval()
    return model


def save_calibrated_collision_probe(path: Path, fit: CalibratedCollisionFit, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema_version": 21, "kind": "calibrated_collision_mlp",
                "latent_dim": fit.model.latent_dim, "hidden_dim": fit.model.hidden_dim,
                "state_dict": fit.model.state_dict(), "selection_metric": fit.selection_metric,
                "metadata": metadata}, path)


def load_calibrated_collision_probe(path: Path, *, map_location: str | torch.device = "cpu") -> CalibratedCollisionProbe:
    if not path.is_file():
        raise FileNotFoundError(f"required calibrated recurrent collision probe is absent: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema_version") != 21 or payload.get("kind") != "calibrated_collision_mlp":
        raise ValueError(f"unsupported calibrated collision probe artifact: {path}")
    state = payload["state_dict"]
    model = CalibratedCollisionProbe(int(payload["latent_dim"]), int(payload["hidden_dim"]),
        state["feature_mean"], state["feature_std"])
    model.load_state_dict(state); model.eval()
    return model
