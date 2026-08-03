from __future__ import annotations
from typing import Any
from .configuration import ExperimentConfig


def validate_dataset_compatibility(config: ExperimentConfig, manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"dataset schema mismatch: expected 1, got {manifest.get('schema_version')}")
    if config.data.split not in manifest.get("splits", {}):
        raise ValueError(f"evaluation/training split absent from manifest: {config.data.split}")
    environment = manifest["config"]["environment"]
    if int(environment.get("observation_channels", 2)) != config.encoder.input_channels:
        raise ValueError("observation channel mismatch")
    if tuple(environment["resolution"]) != config.encoder.image_resolution:
        raise ValueError("image resolution mismatch")
    if config.model.action_dim != 2:
        raise ValueError("dataset commanded-action dimension is 2")
    episode_length = int(manifest["splits"][config.data.split]["episode_length"])
    if config.data.context_length + config.data.prediction_horizon - 1 > episode_length:
        raise ValueError("configured context and horizon exceed episode length")


def validate_checkpoint_compatibility(config: ExperimentConfig, payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != 1:
        raise ValueError("checkpoint schema mismatch")
    saved = payload.get("resolved_config", {})
    saved_latent = saved.get("model", {}).get("encoder", {}).get("latent_dim", saved.get("model", {}).get("latent_dim"))
    if saved_latent is not None and int(saved_latent) != config.model.latent_dim:
        raise ValueError("checkpoint latent dimension mismatch")
