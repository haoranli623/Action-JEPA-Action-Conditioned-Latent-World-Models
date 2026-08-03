from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import (
    ShardedTrajectoryDataset, dataset_config_from_dict, generate_dataset, generate_trajectory,
)
from action_jepa.envs import CollisionType, LayoutRanges, Range


class TrajectoryDatasetTest(unittest.TestCase):
    def test_split_specific_counts_stream_to_manifest(self) -> None:
        raw = load_json_config(ROOT / "configs/data/tiny_fixture.json")
        raw["trajectories_per_split"] = {split: 1 for split in raw.get("splits", (
            "train_in_distribution", "val_normal", "val_wall_collision", "val_long_horizon",
            "val_unseen_wall_position", "val_unseen_door_position", "val_unseen_door_width", "val_planning"))}
        config = dataset_config_from_dict(raw)
        with tempfile.TemporaryDirectory() as directory:
            manifest = generate_dataset(config, directory)
            self.assertTrue(all(item["num_trajectories"] == 1 for item in manifest["splits"].values()))

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = dataset_config_from_dict(load_json_config(ROOT / "configs/data/tiny_fixture.json"))

    def test_ood_supports_are_disjoint(self) -> None:
        self.config.ranges.validate_disjoint()
        self.assertFalse(self.config.ranges.train.wall_position.overlaps(self.config.ranges.unseen_wall_position.wall_position))
        self.assertFalse(self.config.ranges.train.doorway_center.overlaps(self.config.ranges.unseen_door_position.doorway_center))
        self.assertFalse(self.config.ranges.train.doorway_width.overlaps(self.config.ranges.unseen_door_width.doorway_width))

    def test_all_committed_dataset_configs_validate(self) -> None:
        for path in sorted(path for path in (ROOT / "configs/data").glob("*.json") if not path.name.startswith("windows_")):
            with self.subTest(path=path.name):
                dataset_config_from_dict(load_json_config(path))

    def test_overlapping_ood_support_is_rejected(self) -> None:
        invalid = LayoutRanges(Range(0.5, 0.7), Range(0.4, 0.6), Range(0.18, 0.24))
        from dataclasses import replace
        with self.assertRaises(ValueError):
            replace(self.config.ranges, unseen_wall_position=invalid).validate_disjoint()

    def test_generation_is_exactly_deterministic(self) -> None:
        first = generate_trajectory(self.config, "train_in_distribution", 0)
        second = generate_trajectory(self.config, "train_in_distribution", 0)
        for field in ("observations", "states", "commanded_actions", "executed_displacements", "collision_flags", "collision_types", "layout", "goal"):
            np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
        self.assertEqual(first.episode_seed, second.episode_seed)

    def test_shapes_alignment_labels_and_metadata(self) -> None:
        record = generate_trajectory(self.config, "val_wall_collision", 0)
        self.assertEqual(record.observations.shape, (7, 2, 32, 32))
        self.assertEqual(record.states.shape, (7, 2))
        self.assertEqual(record.commanded_actions.shape, (6, 2))
        np.testing.assert_allclose(np.diff(record.states, axis=0), record.executed_displacements, atol=2e-6)
        np.testing.assert_array_equal(record.collision_flags, record.collision_types != int(CollisionType.NONE))
        self.assertTrue(record.environment_config_id.startswith("two_room_v1:"))
        self.assertGreaterEqual(record.collision_flags.sum(), 1)

    def test_split_layout_semantics_and_long_horizon(self) -> None:
        train = generate_trajectory(self.config, "train_in_distribution", 0)
        wall = generate_trajectory(self.config, "val_unseen_wall_position", 0)
        door = generate_trajectory(self.config, "val_unseen_door_position", 0)
        width = generate_trajectory(self.config, "val_unseen_door_width", 0)
        long = generate_trajectory(self.config, "val_long_horizon", 0)
        self.assertTrue(self.config.ranges.train.wall_position.low <= train.layout[1] <= self.config.ranges.train.wall_position.high)
        self.assertTrue(self.config.ranges.unseen_wall_position.wall_position.low <= wall.layout[1] <= self.config.ranges.unseen_wall_position.wall_position.high)
        self.assertTrue(self.config.ranges.unseen_door_position.doorway_center.low <= door.layout[3] <= self.config.ranges.unseen_door_position.doorway_center.high)
        self.assertTrue(self.config.ranges.unseen_door_width.doorway_width.low <= width.layout[4] <= self.config.ranges.unseen_door_width.doorway_width.high)
        self.assertEqual(long.commanded_actions.shape[0], self.config.long_episode_length)

    def test_planning_start_goal_are_valid_and_opposite_rooms(self) -> None:
        record = generate_trajectory(self.config, "val_planning", 1)
        self.assertTrue(np.isfinite(record.goal).all())
        axis = 0 if record.layout[0] == 0 else 1
        wall = record.layout[1]
        self.assertNotEqual(record.states[0, axis] >= wall, record.goal[axis] >= wall)

    def test_save_load_round_trip_and_manifest_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = generate_dataset(self.config, directory)
            manifest_disk = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(manifest_disk["generator_version"], "1.0.0")
            self.assertEqual(set(manifest_disk["splits"]), set(self.config.splits))
            self.assertIn("manifest_sha256", manifest)
            dataset = ShardedTrajectoryDataset(directory, "train_in_distribution")
            self.assertEqual(len(dataset), self.config.trajectories_per_split)
            original = generate_trajectory(self.config, "train_in_distribution", 0)
            loaded = dataset[0]
            for field in ("observations", "states", "commanded_actions", "executed_displacements", "collision_flags", "collision_types", "layout", "goal"):
                np.testing.assert_array_equal(getattr(original, field), getattr(loaded, field))
            self.assertEqual(original.environment_config_id, loaded.environment_config_id)
            info = manifest_disk["splits"]["train_in_distribution"]
            self.assertEqual(info["num_transitions"], self.config.trajectories_per_split * self.config.standard_episode_length)
            self.assertEqual(info["shards"], sorted(info["shards"]))

    def test_fixture_reproducibility_across_directories(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            generate_dataset(self.config, first)
            generate_dataset(self.config, second)
            a = ShardedTrajectoryDataset(first, "val_normal")
            b = ShardedTrajectoryDataset(second, "val_normal")
            for index in range(len(a)):
                np.testing.assert_array_equal(a[index].observations, b[index].observations)
                np.testing.assert_array_equal(a[index].states, b[index].states)


if __name__ == "__main__":
    unittest.main()
