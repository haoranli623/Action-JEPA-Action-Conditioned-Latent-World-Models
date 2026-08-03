"""Trajectory schemas, deterministic generation, and sharded loading."""

from .trajectories import (
    DatasetConfig, ShardedTrajectoryDataset, SplitRanges, TrajectoryRecord,
    dataset_config_from_dict, generate_dataset, generate_trajectory,
)
from .augmentations import GeometricTransform, choose_transform, transform_window
from .configuration import DataPipelineConfig, pipeline_config_from_dict
from .dataset import LoaderConfig, SequenceWindowDataset, WindowConfig, collate_windows, make_dataloader, make_sampler
from .diagnostics import summarize_dataset, write_summary
from .normalization import NormalizationStats, fit_normalization

__all__ = [
    "DatasetConfig", "ShardedTrajectoryDataset", "SplitRanges", "TrajectoryRecord",
    "dataset_config_from_dict", "generate_dataset", "generate_trajectory",
    "GeometricTransform", "choose_transform", "transform_window",
    "DataPipelineConfig", "pipeline_config_from_dict", "LoaderConfig",
    "SequenceWindowDataset", "WindowConfig", "collate_windows", "make_dataloader", "make_sampler",
    "summarize_dataset", "write_summary", "NormalizationStats", "fit_normalization",
]
