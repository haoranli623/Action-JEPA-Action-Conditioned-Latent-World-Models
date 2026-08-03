"""Typed, provenance-carrying latent feature extraction."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from enum import Enum
import torch
from action_jepa.models import JEPA


class FeatureSource(str, Enum):
    ONLINE_OBSERVED = "online_observed"
    TARGET_OBSERVED = "target_observed"
    RECURRENT_PREDICTED = "recurrent_predicted"
    TEACHER_FORCED_PREDICTED = "teacher_forced_predicted"


@dataclass(frozen=True)
class FeatureMetadata:
    feature_source: str
    checkpoint: str
    split: str
    horizon: int
    rollout_mode: str
    model_name: str
    seed: int
    latent_dimension: int
    sample_count: int
    target_observations_used: bool
    inference_valid: bool

    def to_dict(self) -> dict: return asdict(self)


@dataclass
class FeatureBatch:
    features: torch.Tensor
    coordinates: torch.Tensor
    collisions: torch.Tensor
    metadata: FeatureMetadata


@torch.no_grad()
def extract_window_features(model: JEPA, batch: dict[str, torch.Tensor], source: FeatureSource,
                            horizons: tuple[int, ...], *, checkpoint: str, split: str,
                            model_name: str, seed: int) -> dict[int, FeatureBatch | None]:
    """Extract aligned features. Executed displacement is intentionally not an argument."""
    required = {"context_observations", "target_observations", "prediction_actions",
                "target_states", "target_valid_mask", "collisions"}
    missing = required - batch.keys()
    if missing: raise ValueError(f"feature batch missing fields: {sorted(missing)}")
    model.eval(); targets = batch["target_observations"]
    if source == FeatureSource.ONLINE_OBSERVED:
        all_features = model.online_encoder(targets); mode = "observed"
    elif source == FeatureSource.TARGET_OBSERVED:
        before = {key: value.clone() for key, value in model.target_encoder.state_dict().items()}
        all_features = model.encode_targets(targets); mode = "observed"
        if any(not torch.equal(before[key], value) for key, value in model.target_encoder.state_dict().items()):
            raise RuntimeError("target encoder mutated during extraction")
    else:
        mode = "recurrent" if source == FeatureSource.RECURRENT_PREDICTED else "teacher_forced"
        all_features = model(batch["context_observations"], targets, batch["prediction_actions"],
                             batch["target_valid_mask"], mode).predicted_latents
    endpoint = batch["context_observations"].shape[1] - 1
    results: dict[int, FeatureBatch | None] = {}
    for horizon in horizons:
        index = horizon - 1
        if index >= all_features.shape[1]: results[horizon] = None; continue
        valid = batch["target_valid_mask"][:, index].bool()
        if not bool(valid.any()): results[horizon] = None; continue
        features = all_features[valid, index].detach().cpu(); coordinates = batch["target_states"][valid, index].cpu()
        collisions = batch["collisions"][valid, endpoint + index].bool().cpu()
        metadata = FeatureMetadata(source.value, checkpoint, split, horizon, mode, model_name, seed,
            features.shape[-1], features.shape[0], source != FeatureSource.RECURRENT_PREDICTED,
            source != FeatureSource.TEACHER_FORCED_PREDICTED)
        results[horizon] = FeatureBatch(features, coordinates, collisions, metadata)
    return results
