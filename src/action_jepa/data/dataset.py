"""PyTorch sequence-window dataset, collation, sampling, and DataLoader construction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from .augmentations import GeometricTransform, choose_transform, transform_window
from .normalization import NormalizationStats
from .trajectories import ShardedTrajectoryDataset, TrajectoryRecord

HorizonMode = Literal["fixed", "random"]
SamplingStrategy = Literal["uniform_windows", "uniform_trajectories", "collision_balanced", "doorway_balanced", "shard_local"]


@dataclass(frozen=True)
class WindowConfig:
    context_length: int
    prediction_horizon: int
    stride: int = 1
    minimum_episode_length: int = 1
    horizon_mode: HorizonMode = "fixed"
    allowed_horizons: tuple[int, ...] = (1,)
    random_start: bool = False
    seed: int = 0
    include_goals: bool = True
    include_collisions: bool = True
    include_layout: bool = True
    augmentation_probabilities: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if min(self.context_length, self.prediction_horizon, self.stride, self.minimum_episode_length) <= 0:
            raise ValueError("window lengths, horizon, and stride must be positive")
        if self.horizon_mode not in ("fixed", "random"):
            raise ValueError("horizon_mode must be fixed or random")
        if self.horizon_mode == "random" and (not self.allowed_horizons or min(self.allowed_horizons) <= 0):
            raise ValueError("random horizons must be positive and nonempty")

    @property
    def maximum_horizon(self) -> int:
        return max(self.allowed_horizons) if self.horizon_mode == "random" else self.prediction_horizon


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 0
    shuffle: bool = True
    drop_last: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False
    sampling_strategy: SamplingStrategy = "uniform_windows"

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers nonnegative")
        if self.sampling_strategy not in (
            "uniform_windows", "uniform_trajectories", "collision_balanced", "doorway_balanced", "shard_local"
        ):
            raise ValueError(f"unknown sampling strategy: {self.sampling_strategy}")


class SequenceWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Windows never span trajectories; random choices are pure functions of index/seed."""

    def __init__(
        self,
        trajectories: ShardedTrajectoryDataset,
        config: WindowConfig,
        normalization: NormalizationStats | None = None,
    ):
        self.trajectories = trajectories
        self.config = config
        self.normalization = normalization
        env = trajectories.manifest["config"]["environment"]
        self.world_bounds = tuple(float(value) for value in env.get("world_bounds", (0, 1, 0, 1)))
        self._index: list[tuple[int, int]] = []
        self.discarded_trajectories = 0
        needed_transitions = config.context_length + config.maximum_horizon - 1
        manifest_length = trajectories.manifest["splits"][trajectories.split].get("episode_length")
        for episode_id in range(len(trajectories)):
            transitions = (int(manifest_length) if manifest_length is not None
                           else trajectories[episode_id].commanded_actions.shape[0])
            if transitions < max(config.minimum_episode_length, needed_transitions):
                self.discarded_trajectories += 1
                continue
            starts = list(range(0, transitions - needed_transitions + 1, config.stride))
            if config.random_start:
                rng = np.random.default_rng(np.random.SeedSequence([config.seed, episode_id, 991]))
                self._index.append((episode_id, starts[int(rng.integers(len(starts)))]))
            else:
                self._index.extend((episode_id, start) for start in starts)

    def __len__(self) -> int:
        return len(self._index)

    def _horizon(self, index: int) -> int:
        if self.config.horizon_mode == "fixed":
            return self.config.prediction_horizon
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, index, 31337]))
        return int(rng.choice(self.config.allowed_horizons))

    def numpy_sample(self, index: int, *, augment: bool = True) -> dict[str, Any]:
        episode_id, start = self._index[index]
        record = self.trajectories[episode_id]
        horizon, context = self._horizon(index), self.config.context_length
        observation_count = context + horizon
        transition_count = observation_count - 1
        obs_slice = slice(start, start + observation_count)
        transition_slice = slice(start, start + transition_count)
        sample: dict[str, Any] = {
            "observations": record.observations[obs_slice].copy(),
            "states": record.states[obs_slice].copy(),
            "commanded_actions": record.commanded_actions[transition_slice].copy(),
            "executed_displacements": record.executed_displacements[transition_slice].copy(),
            "collisions": record.collision_flags[transition_slice].copy(),
            "collision_types": record.collision_types[transition_slice].copy(),
            "goal": record.goal.copy(), "layout_metadata": record.layout.copy(),
            "episode_id": episode_id, "episode_seed": record.episode_seed,
            "start_index": start, "prediction_horizon": horizon,
            "observation_valid_mask": np.ones(observation_count, dtype=np.bool_),
            "transition_valid_mask": np.ones(transition_count, dtype=np.bool_),
            "target_valid_mask": np.ones(horizon, dtype=np.bool_),
        }
        probabilities = self.config.augmentation_probabilities or {"identity": 1.0}
        transform = choose_transform(probabilities, self.config.seed, index) if augment else GeometricTransform.IDENTITY
        sample = transform_window(sample, transform, self.world_bounds)
        if self.normalization is not None:
            for field in ("observations", "states", "commanded_actions", "executed_displacements", "goal"):
                sample[field] = self.normalization.transform(field, sample[field])
        sample["actions"] = sample["commanded_actions"]
        sample["goals"] = sample["goal"]
        sample["valid_mask"] = sample["observation_valid_mask"]
        endpoint = context - 1
        sample["context_observations"] = sample["observations"][:context]
        sample["target_observations"] = sample["observations"][context:]
        sample["context_states"] = sample["states"][:context]
        sample["target_states"] = sample["states"][context:]
        sample["context_actions"] = sample["commanded_actions"][:endpoint]
        sample["prediction_actions"] = sample["commanded_actions"][endpoint:]
        self._validate_alignment(sample)
        return sample

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.numpy_sample(index)
        if not self.config.include_goals:
            sample.pop("goal", None); sample.pop("goals", None)
        if not self.config.include_collisions:
            sample.pop("collisions", None); sample.pop("collision_types", None)
        if not self.config.include_layout:
            sample.pop("layout_metadata", None)
        result: dict[str, torch.Tensor] = {}
        for key, value in sample.items():
            if isinstance(value, np.ndarray):
                result[key] = torch.from_numpy(np.ascontiguousarray(value))
            elif isinstance(value, (int, np.integer)):
                result[key] = torch.tensor(int(value), dtype=torch.long)
        return result

    @staticmethod
    def _validate_alignment(sample: dict[str, Any]) -> None:
        if not np.allclose(np.diff(sample["states"], axis=0), sample["executed_displacements"], atol=2e-6):
            raise ValueError("window state/displacement alignment failed")
        if len(sample["observations"]) != len(sample["commanded_actions"]) + 1:
            raise ValueError("window observation/action alignment failed")
        if len(sample["target_observations"]) != sample["prediction_horizon"]:
            raise ValueError("target horizon alignment failed")

    def window_flags(self, index: int) -> tuple[bool, bool]:
        sample = self.numpy_sample(index, augment=False)
        collision = bool(sample["collisions"].any())
        layout, states = sample["layout_metadata"], sample["states"]
        axis = 0 if int(round(float(layout[0]))) == 0 else 1
        rooms = states[:, axis] >= layout[1]
        crossing = bool(np.any(rooms[1:] != rooms[:-1]))
        return collision, crossing


def collate_windows(samples: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    maximum_horizon = max(int(sample["prediction_horizon"]) for sample in samples)
    context = samples[0]["context_observations"].shape[0]
    result: dict[str, list[torch.Tensor]] = {}
    observation_fields = {"observations": context + maximum_horizon, "states": context + maximum_horizon,
                          "observation_valid_mask": context + maximum_horizon}
    transition_fields = {"actions": context + maximum_horizon - 1,
                         "commanded_actions": context + maximum_horizon - 1,
                         "executed_displacements": context + maximum_horizon - 1,
                         "collisions": context + maximum_horizon - 1,
                         "collision_types": context + maximum_horizon - 1,
                         "transition_valid_mask": context + maximum_horizon - 1}
    target_fields = {"target_observations": maximum_horizon, "target_states": maximum_horizon,
                     "prediction_actions": maximum_horizon, "target_valid_mask": maximum_horizon}
    padding = {**observation_fields, "valid_mask": context + maximum_horizon, **transition_fields, **target_fields}
    for sample in samples:
        for key, value in sample.items():
            if key in padding:
                pad_shape = (padding[key] - value.shape[0],) + tuple(value.shape[1:])
                pad = torch.zeros(pad_shape, dtype=value.dtype)
                value = torch.cat([value, pad], dim=0)
            result.setdefault(key, []).append(value)
    return {key: torch.stack(values) for key, values in result.items()}


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_sampler(dataset: SequenceWindowDataset, strategy: SamplingStrategy, seed: int) -> Sampler[int] | None:
    if strategy not in ("uniform_windows", "uniform_trajectories", "collision_balanced", "doorway_balanced", "shard_local"):
        raise ValueError(f"unknown sampling strategy: {strategy}")
    if strategy == "uniform_windows":
        return None
    if not len(dataset):
        return None
    generator = torch.Generator().manual_seed(seed)
    if strategy == "shard_local":
        return ShardLocalSampler(dataset, seed)
    if strategy == "uniform_trajectories":
        # Each trajectory receives equal total probability, independent of its
        # number of valid windows. This is distinct from random_start, which
        # changes the dataset index itself to one window per trajectory.
        episode_counts: dict[int, int] = {}
        for episode_id, _ in dataset._index:
            episode_counts[episode_id] = episode_counts.get(episode_id, 0) + 1
        weights = [1.0 / episode_counts[episode_id] for episode_id, _ in dataset._index]
        return WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    flags = [dataset.window_flags(index) for index in range(len(dataset))]
    selected = [flag[0] if strategy == "collision_balanced" else flag[1] for flag in flags]
    positives = sum(selected)
    negatives = len(selected) - positives
    if positives == 0 or negatives == 0:
        return None
    weights = [0.5 / positives if value else 0.5 / negatives for value in selected]
    return WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)


class ShardLocalSampler(Sampler[int]):
    """Uniform-without-replacement windows grouped by shard for NPZ cache locality."""
    def __init__(self, dataset: SequenceWindowDataset, seed: int):
        self.dataset, self.seed, self.epoch = dataset, seed, 0
        boundaries = np.cumsum(dataset.trajectories._counts)
        self.groups: list[list[int]] = [[] for _ in boundaries]
        for window_index, (episode_id, _) in enumerate(dataset._index):
            shard_index = int(np.searchsorted(boundaries, episode_id, side="right"))
            self.groups[shard_index].append(window_index)

    def __len__(self) -> int: return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch); self.epoch += 1
        for group_index in torch.randperm(len(self.groups), generator=generator).tolist():
            group = self.groups[group_index]
            for offset in torch.randperm(len(group), generator=generator).tolist():
                yield group[offset]


def make_dataloader(dataset: SequenceWindowDataset, config: LoaderConfig) -> DataLoader[dict[str, torch.Tensor]]:
    sampler = make_sampler(dataset, config.sampling_strategy, config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=config.shuffle if sampler is None else False,
        sampler=sampler, num_workers=config.num_workers, collate_fn=collate_windows,
        drop_last=config.drop_last, pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers and config.num_workers > 0,
        worker_init_fn=_seed_worker, generator=generator,
    )
