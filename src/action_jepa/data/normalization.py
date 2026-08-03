"""Explicit train-fitted normalization with JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .trajectories import ShardedTrajectoryDataset


@dataclass(frozen=True)
class FieldStats:
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class NormalizationStats:
    source_split: str
    fields: dict[str, FieldStats]
    observation_mode: str = "identity"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(raw["source_split"], {key: FieldStats(tuple(value["mean"]), tuple(value["std"])) for key, value in raw["fields"].items()}, raw["observation_mode"])

    def transform(self, field: str, value: np.ndarray) -> np.ndarray:
        if field == "observations":
            return value.astype(np.float32, copy=True)
        stats = self.fields[field]
        return ((value - np.asarray(stats.mean)) / np.asarray(stats.std)).astype(np.float32)

    def inverse(self, field: str, value: np.ndarray) -> np.ndarray:
        if field == "observations":
            return value.astype(np.float32, copy=True)
        stats = self.fields[field]
        return (value * np.asarray(stats.std) + np.asarray(stats.mean)).astype(np.float32)


def fit_normalization(dataset: ShardedTrajectoryDataset) -> NormalizationStats:
    if dataset.split != "train_in_distribution":
        raise ValueError("normalization statistics may only be fit on train_in_distribution")
    values: dict[str, list[np.ndarray]] = {key: [] for key in ("states", "commanded_actions", "executed_displacements", "goal")}
    for record in dataset:
        for key in values:
            array = record.goal[None] if key == "goal" else getattr(record, key)
            finite_rows = array[np.isfinite(array).all(axis=-1)]
            if len(finite_rows):
                values[key].append(finite_rows.astype(np.float64))
    fields: dict[str, FieldStats] = {}
    for key, chunks in values.items():
        if not chunks:
            fields[key] = FieldStats((0.0, 0.0), (1.0, 1.0))
            continue
        joined = np.concatenate(chunks)
        std = joined.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        fields[key] = FieldStats(tuple(joined.mean(axis=0).tolist()), tuple(std.tolist()))
    return NormalizationStats(dataset.split, fields)
