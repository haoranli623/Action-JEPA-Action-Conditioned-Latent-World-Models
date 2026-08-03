"""Trajectory generation and deterministic compressed-NPZ shard storage."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import numpy as np
from numpy.typing import NDArray

from action_jepa.envs import (
    CollisionType,
    EnvironmentConfig,
    Layout,
    LayoutRanges,
    Range,
    TwoRoomEnv,
    sample_layout,
)

GENERATOR_VERSION = "1.0.0"
SPLITS = (
    "train_in_distribution",
    "val_normal",
    "val_wall_collision",
    "val_long_horizon",
    "val_unseen_wall_position",
    "val_unseen_door_position",
    "val_unseen_door_width",
    "val_planning",
)
PolicyName = Literal["random", "collision_seeking", "doorway_crossing", "goal_directed"]


@dataclass(frozen=True)
class SplitRanges:
    train: LayoutRanges
    unseen_wall_position: LayoutRanges
    unseen_door_position: LayoutRanges
    unseen_door_width: LayoutRanges

    def validate_disjoint(self) -> None:
        checks = (
            (self.train.wall_position, self.unseen_wall_position.wall_position, "wall position"),
            (self.train.doorway_center, self.unseen_door_position.doorway_center, "door position"),
            (self.train.doorway_width, self.unseen_door_width.doorway_width, "door width"),
        )
        for train_range, ood_range, label in checks:
            if train_range.overlaps(ood_range):
                raise ValueError(f"training and OOD {label} ranges must be disjoint")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    seed: int
    output_dir: str
    trajectories_per_split: int | dict[str, int]
    trajectories_per_shard: int
    standard_episode_length: int
    long_episode_length: int
    environment: EnvironmentConfig
    ranges: SplitRanges
    train_policy_weights: dict[str, float]
    splits: tuple[str, ...] = SPLITS

    def __post_init__(self) -> None:
        counts = ([self.trajectories_per_split] if isinstance(self.trajectories_per_split, int)
                  else list(self.trajectories_per_split.values()))
        if not counts or min(counts) <= 0 or self.trajectories_per_shard <= 0:
            raise ValueError("trajectory and shard sizes must be positive")
        if isinstance(self.trajectories_per_split, dict):
            missing = set(self.splits) - set(self.trajectories_per_split)
            unknown_counts = set(self.trajectories_per_split) - set(self.splits)
            if missing or unknown_counts:
                raise ValueError(f"per-split trajectory counts mismatch; missing={sorted(missing)}, unknown={sorted(unknown_counts)}")
        if self.standard_episode_length <= 0 or self.long_episode_length <= self.standard_episode_length:
            raise ValueError("long episode length must exceed the positive standard length")
        unknown = set(self.splits) - set(SPLITS)
        if unknown:
            raise ValueError(f"unknown splits: {sorted(unknown)}")
        invalid_policies = set(self.train_policy_weights) - {"random", "collision_seeking", "doorway_crossing"}
        if invalid_policies or not self.train_policy_weights or any(weight < 0 for weight in self.train_policy_weights.values()) or sum(self.train_policy_weights.values()) <= 0:
            raise ValueError(f"invalid train policy weights: {self.train_policy_weights}")
        self.ranges.validate_disjoint()


@dataclass(frozen=True)
class TrajectoryRecord:
    observations: NDArray[np.float32]
    states: NDArray[np.float32]
    commanded_actions: NDArray[np.float32]
    executed_displacements: NDArray[np.float32]
    collision_flags: NDArray[np.bool_]
    collision_types: NDArray[np.uint8]
    layout: NDArray[np.float32]
    goal: NDArray[np.float32]
    episode_seed: int
    environment_config_id: str

    def validate(self) -> None:
        transitions = self.commanded_actions.shape[0]
        expected = transitions + 1
        if self.observations.ndim != 4 or self.observations.shape[0] != expected or self.observations.shape[1] != 2:
            raise ValueError("observations must have shape [T+1, 2, H, W]")
        if self.states.shape != (expected, 2):
            raise ValueError("states must have shape [T+1, 2]")
        for name, value in (
            ("commanded_actions", self.commanded_actions),
            ("executed_displacements", self.executed_displacements),
        ):
            if value.shape != (transitions, 2):
                raise ValueError(f"{name} must have shape [T, 2]")
        if self.collision_flags.shape != (transitions,) or self.collision_types.shape != (transitions,):
            raise ValueError("collision arrays must have shape [T]")
        if self.layout.shape != (5,) or self.goal.shape != (2,):
            raise ValueError("layout and goal shapes are invalid")
        if not np.allclose(self.states[1:] - self.states[:-1], self.executed_displacements, atol=2e-6):
            raise ValueError("state transitions do not match executed displacements")
        if not np.array_equal(self.collision_flags, self.collision_types != int(CollisionType.NONE)):
            raise ValueError("collision flags and types disagree")


def dataset_config_from_dict(raw: dict[str, Any]) -> DatasetConfig:
    def make_range(value: list[float]) -> Range:
        if len(value) != 2:
            raise ValueError("range values must contain [low, high]")
        return Range(float(value[0]), float(value[1]))

    def make_layout_ranges(value: dict[str, Any]) -> LayoutRanges:
        return LayoutRanges(
            wall_position=make_range(value["wall_position"]),
            doorway_center=make_range(value["doorway_center"]),
            doorway_width=make_range(value["doorway_width"]),
        )

    env_raw = raw["environment"].copy()
    env_raw["resolution"] = tuple(env_raw.get("resolution", (64, 64)))
    env_raw["world_bounds"] = tuple(env_raw.get("world_bounds", (0.0, 1.0, 0.0, 1.0)))
    environment = EnvironmentConfig(**env_raw)
    ranges = raw["ranges"]
    return DatasetConfig(
        name=str(raw["name"]), seed=int(raw["seed"]), output_dir=str(raw["output_dir"]),
        trajectories_per_split=(int(raw["trajectories_per_split"])
            if isinstance(raw["trajectories_per_split"], int)
            else {str(key): int(value) for key, value in raw["trajectories_per_split"].items()}),
        trajectories_per_shard=int(raw["trajectories_per_shard"]),
        standard_episode_length=int(raw["standard_episode_length"]),
        long_episode_length=int(raw["long_episode_length"]), environment=environment,
        ranges=SplitRanges(
            train=make_layout_ranges(ranges["train"]),
            unseen_wall_position=make_layout_ranges(ranges["unseen_wall_position"]),
            unseen_door_position=make_layout_ranges(ranges["unseen_door_position"]),
            unseen_door_width=make_layout_ranges(ranges["unseen_door_width"]),
        ),
        train_policy_weights={str(key): float(value) for key, value in raw["train_policy_weights"].items()},
        splits=tuple(raw.get("splits", SPLITS)),
    )


def _split_ranges(config: DatasetConfig, split: str) -> LayoutRanges:
    if split == "val_unseen_wall_position":
        return config.ranges.unseen_wall_position
    if split == "val_unseen_door_position":
        return config.ranges.unseen_door_position
    if split == "val_unseen_door_width":
        return config.ranges.unseen_door_width
    return config.ranges.train


def _unit_toward(source: NDArray[np.float32], target: NDArray[np.float32], magnitude: float) -> NDArray[np.float32]:
    delta = target - source
    norm = float(np.linalg.norm(delta))
    return np.zeros(2, dtype=np.float32) if norm == 0 else (delta / norm * min(magnitude, norm)).astype(np.float32)


def random_policy(env: TwoRoomEnv, _: NDArray[np.float32] | None = None) -> NDArray[np.float32]:
    return env.sample_random_action()


def collision_seeking_policy(env: TwoRoomEnv, _: NDArray[np.float32] | None = None) -> NDArray[np.float32]:
    position = env.get_state().position
    xmin, xmax, ymin, ymax = env.config.world_bounds
    targets = [
        np.asarray([xmin, position[1]], np.float32), np.asarray([xmax, position[1]], np.float32),
        np.asarray([position[0], ymin], np.float32), np.asarray([position[0], ymax], np.float32),
    ]
    # Include a solid part of the separator, deliberately away from the doorway.
    cross = ymin + env.config.agent_radius if env.layout.orientation == "vertical" else xmin + env.config.agent_radius
    wall_target = (
        np.asarray([env.layout.wall_position, cross], np.float32)
        if env.layout.orientation == "vertical"
        else np.asarray([cross, env.layout.wall_position], np.float32)
    )
    targets.append(wall_target)
    target = min(targets, key=lambda p: float(np.linalg.norm(p - position)))
    return _unit_toward(position, target, env.config.max_action_magnitude)


def doorway_crossing_policy(env: TwoRoomEnv, _: NDArray[np.float32] | None = None) -> NDArray[np.float32]:
    position = env.get_state().position
    direction = 1.0 if env.room_index(position) == 0 else -1.0
    offset = 3.0 * env.config.agent_radius + env.layout.wall_thickness
    target = (
        np.asarray([env.layout.wall_position + direction * offset, env.layout.doorway_center], np.float32)
        if env.layout.orientation == "vertical"
        else np.asarray([env.layout.doorway_center, env.layout.wall_position + direction * offset], np.float32)
    )
    return _unit_toward(position, target, env.config.max_action_magnitude)


def goal_directed_policy(env: TwoRoomEnv, goal: NDArray[np.float32] | None = None) -> NDArray[np.float32]:
    if goal is None:
        raise ValueError("goal-directed policy requires a goal")
    position = env.get_state().position
    if env.room_index(position) != env.room_index(goal):
        return doorway_crossing_policy(env)
    return _unit_toward(position, goal, env.config.max_action_magnitude)


POLICIES: dict[str, Callable[[TwoRoomEnv, NDArray[np.float32] | None], NDArray[np.float32]]] = {
    "random": random_policy,
    "collision_seeking": collision_seeking_policy,
    "doorway_crossing": doorway_crossing_policy,
    "goal_directed": goal_directed_policy,
}


def _policy_for_split(config: DatasetConfig, split: str, trajectory_index: int) -> PolicyName:
    if split == "val_wall_collision":
        return "collision_seeking"
    if split == "val_planning":
        return "goal_directed"
    if split == "train_in_distribution":
        total = sum(config.train_policy_weights.values())
        point = ((trajectory_index + 0.5) / _trajectory_count(config, split)) * total
        cumulative = 0.0
        for policy, weight in config.train_policy_weights.items():
            cumulative += weight
            if point <= cumulative:
                return policy  # type: ignore[return-value]
        return next(reversed(config.train_policy_weights))  # type: ignore[return-value]
    return "random"


def generate_trajectory(config: DatasetConfig, split: str, trajectory_index: int) -> TrajectoryRecord:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    seed_sequence = np.random.SeedSequence([config.seed, SPLITS.index(split), trajectory_index])
    episode_seed = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])
    rng = np.random.default_rng(episode_seed)
    length = config.long_episode_length if split == "val_long_horizon" else config.standard_episode_length
    env_config = replace(config.environment, episode_length=length, seed=episode_seed)
    layout = sample_layout(env_config, _split_ranges(config, split), rng)
    env = TwoRoomEnv(env_config, layout)
    env.reset(seed=episode_seed)
    goal = np.full(2, np.nan, dtype=np.float32)
    if split == "val_planning":
        start = env.sample_valid_state(room=trajectory_index % 2)
        env.reset(position=start)
        goal = env.sample_valid_state(room=1 - env.room_index(start))
    policy_name = _policy_for_split(config, split, trajectory_index)
    policy = POLICIES[policy_name]
    observations = [env.render_observation()]
    states = [env.get_state().position]
    actions, executed, flags, types = [], [], [], []
    for _ in range(length):
        action = policy(env, goal if np.isfinite(goal).all() else None)
        result = env.step(action)
        observations.append(result.observation)
        states.append(result.state.position)
        actions.append(result.commanded_action)
        executed.append(result.executed_displacement)
        flags.append(result.collision)
        types.append(int(result.collision_type))
    record = TrajectoryRecord(
        observations=np.asarray(observations, dtype=np.float32),
        states=np.asarray(states, dtype=np.float32),
        commanded_actions=np.asarray(actions, dtype=np.float32),
        executed_displacements=np.asarray(executed, dtype=np.float32),
        collision_flags=np.asarray(flags, dtype=np.bool_),
        collision_types=np.asarray(types, dtype=np.uint8), layout=layout.to_array(), goal=goal,
        episode_seed=episode_seed, environment_config_id=env_config.config_id,
    )
    record.validate()
    return record


def _stack_records(records: list[TrajectoryRecord]) -> dict[str, NDArray[Any]]:
    fields = ("observations", "states", "commanded_actions", "executed_displacements", "collision_flags", "collision_types", "layout", "goal")
    arrays = {field: np.stack([getattr(record, field) for record in records]) for field in fields}
    arrays["episode_seed"] = np.asarray([record.episode_seed for record in records], dtype=np.uint32)
    arrays["environment_config_id"] = np.asarray(
        [record.environment_config_id for record in records], dtype=np.str_
    )
    return arrays


def generate_dataset(config: DatasetConfig, output_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(output_dir or config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1, "generator_version": GENERATOR_VERSION, "name": config.name,
        "seed": config.seed, "config": _jsonable(asdict(config)), "splits": {},
    }
    for split in config.splits:
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        count = _trajectory_count(config, split)
        shards: list[str] = []
        transitions = collisions = room_crossings = 0
        episode_length = config.long_episode_length if split == "val_long_horizon" else config.standard_episode_length
        for start in range(0, count, config.trajectories_per_shard):
            records = [generate_trajectory(config, split, index)
                       for index in range(start, min(count, start + config.trajectories_per_shard))]
            shard_name = f"shard-{start // config.trajectories_per_shard:05d}.npz"
            np.savez_compressed(split_dir / shard_name, **_stack_records(records))
            shards.append(f"{split}/{shard_name}")
            transitions += sum(record.commanded_actions.shape[0] for record in records)
            collisions += sum(int(record.collision_flags.sum()) for record in records)
            room_crossings += sum(int(np.count_nonzero(np.diff(_room_series(record)))) for record in records)
        manifest["splits"][split] = {
            "num_trajectories": count, "num_transitions": transitions,
            "collision_transitions": collisions, "collision_rate": collisions / transitions,
            "room_crossings": room_crossings, "episode_length": episode_length,
            "shards": shards,
        }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return manifest


def _trajectory_count(config: DatasetConfig, split: str) -> int:
    return (config.trajectories_per_split if isinstance(config.trajectories_per_split, int)
            else config.trajectories_per_split[split])


def _room_series(record: TrajectoryRecord) -> NDArray[np.int8]:
    axis = 0 if record.layout[0] == 0 else 1
    return (record.states[:, axis] >= record.layout[1]).astype(np.int8)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


class ShardedTrajectoryDataset:
    """Lazy-at-shard-granularity NumPy dataset with manifest validation."""

    def __init__(self, root: str | Path, split: str, validation_mode: Literal["full", "metadata"] = "full"):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or split not in self.manifest.get("splits", {}):
            raise ValueError(f"invalid manifest or missing split: {split}")
        self.split = split
        info = self.manifest["splits"][split]
        self.shards = tuple(info["shards"])
        self.length = int(info["num_trajectories"])
        self.shard_open_count = 0
        self.validation_mode = validation_mode
        self._cached_shard_index: int | None = None
        self._cached_arrays: dict[str, NDArray[Any]] | None = None
        self._counts: list[int] = []
        for shard in self.shards:
            path = self.root / shard
            self.shard_open_count += 1
            if validation_mode == "metadata":
                shapes = _validate_shard_metadata(path)
                self._counts.append(int(shapes["states"][0]))
            else:
                with np.load(path, allow_pickle=False) as data:
                    _validate_shard(data)
                    self._counts.append(int(data["states"].shape[0]))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> TrajectoryRecord:
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        offset = index
        for shard_index, (shard, count) in enumerate(zip(self.shards, self._counts)):
            if offset < count:
                data = self._load_shard(shard_index, shard)
                record = TrajectoryRecord(
                    observations=data["observations"][offset], states=data["states"][offset],
                    commanded_actions=data["commanded_actions"][offset],
                    executed_displacements=data["executed_displacements"][offset],
                    collision_flags=data["collision_flags"][offset], collision_types=data["collision_types"][offset],
                    layout=data["layout"][offset], goal=data["goal"][offset],
                    episode_seed=int(data["episode_seed"][offset]),
                    environment_config_id=str(data["environment_config_id"][offset]),
                )
                record.validate()
                return record
            offset -= count
        raise IndexError(index)

    def _load_shard(self, shard_index: int, shard: str) -> dict[str, NDArray[Any]]:
        if self._cached_shard_index != shard_index or self._cached_arrays is None:
            with np.load(self.root / shard, allow_pickle=False) as archive:
                self.shard_open_count += 1
                self._cached_arrays = {field: np.asarray(archive[field]) for field in archive.files}
                _validate_shard(self._cached_arrays)
            self._cached_shard_index = shard_index
        return self._cached_arrays

    def __iter__(self) -> Iterator[TrajectoryRecord]:
        for index in range(self.length):
            yield self[index]


def _validate_shard(data: Any) -> None:
    required = {"observations", "states", "commanded_actions", "executed_displacements", "collision_flags", "collision_types", "layout", "goal", "episode_seed", "environment_config_id"}
    missing = required - set(data.files if hasattr(data, "files") else data.keys())
    if missing:
        raise ValueError(f"shard missing fields: {sorted(missing)}")
    count = data["states"].shape[0]
    if any(data[field].shape[0] != count for field in required):
        raise ValueError("shard fields have inconsistent trajectory counts")


def _validate_shard_metadata(path: Path) -> dict[str, tuple[int, ...]]:
    """Read NPY headers inside an NPZ without materializing compressed arrays."""
    required = {"observations", "states", "commanded_actions", "executed_displacements", "collision_flags", "collision_types", "layout", "goal", "episode_seed", "environment_config_id"}
    shapes: dict[str, tuple[int, ...]] = {}
    with zipfile.ZipFile(path) as archive:
        members = {name.removesuffix(".npy"): name for name in archive.namelist() if name.endswith(".npy")}
        missing = required - members.keys()
        if missing: raise ValueError(f"shard missing fields: {sorted(missing)}")
        for field in required:
            with archive.open(members[field]) as handle:
                version = np.lib.format.read_magic(handle)
                header = (np.lib.format.read_array_header_1_0(handle) if version == (1, 0)
                          else np.lib.format.read_array_header_2_0(handle))
                shapes[field] = tuple(int(value) for value in header[0])
    count = shapes["states"][0]
    if any(shapes[field][0] != count for field in required):
        raise ValueError("shard fields have inconsistent trajectory counts")
    return shapes
