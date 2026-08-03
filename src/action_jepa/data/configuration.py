"""Parsing for data-window and loader JSON configurations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .dataset import LoaderConfig, WindowConfig


@dataclass(frozen=True)
class DataPipelineConfig:
    dataset_root: str
    split: str
    window: WindowConfig
    loader: LoaderConfig
    normalization_path: str | None = None


def pipeline_config_from_dict(raw: dict[str, Any]) -> DataPipelineConfig:
    window_raw = raw["window"].copy()
    window_raw["allowed_horizons"] = tuple(window_raw.get("allowed_horizons", (1,)))
    return DataPipelineConfig(
        dataset_root=str(raw["dataset_root"]), split=str(raw["split"]),
        window=WindowConfig(**window_raw), loader=LoaderConfig(**raw["loader"]),
        normalization_path=raw.get("normalization_path"),
    )
