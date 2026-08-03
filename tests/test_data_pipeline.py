from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import (
    GeometricTransform, LoaderConfig, NormalizationStats, SequenceWindowDataset,
    ShardedTrajectoryDataset, WindowConfig, dataset_config_from_dict, fit_normalization,
    generate_dataset, make_dataloader, pipeline_config_from_dict, summarize_dataset,
    transform_window, write_summary, make_sampler,
)
from action_jepa.data.augmentations import choose_transform, validate_render_equivalence
from action_jepa.envs import EnvironmentConfig


class DataPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        generation = dataset_config_from_dict(load_json_config(ROOT / "configs/data/tiny_fixture.json"))
        generate_dataset(generation, cls.temp.name)
        cls.train = ShardedTrajectoryDataset(cls.temp.name, "train_in_distribution")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_window_count_indexing_and_alignment(self) -> None:
        config = WindowConfig(context_length=2, prediction_horizon=2, stride=1)
        dataset = SequenceWindowDataset(self.train, config)
        self.assertEqual(len(dataset), 8)
        sample = dataset.numpy_sample(0, augment=False)
        self.assertEqual(sample["start_index"], 0)
        np.testing.assert_array_equal(sample["context_observations"], sample["observations"][:2])
        np.testing.assert_array_equal(sample["target_observations"], sample["observations"][2:])
        np.testing.assert_array_equal(sample["prediction_actions"], sample["commanded_actions"][1:])
        np.testing.assert_allclose(np.diff(sample["states"], axis=0), sample["executed_displacements"], atol=2e-6)
        self.assertLessEqual(sample["start_index"] + len(sample["commanded_actions"]), 6)

    def test_one_step_multi_step_and_short_trajectory_handling(self) -> None:
        one = SequenceWindowDataset(self.train, WindowConfig(1, 1))
        multi = SequenceWindowDataset(self.train, WindowConfig(2, 4))
        too_long = SequenceWindowDataset(self.train, WindowConfig(4, 4))
        self.assertEqual(len(one), 12)
        self.assertEqual(len(multi), 4)
        self.assertEqual(len(too_long), 0)
        self.assertEqual(too_long.discarded_trajectories, 2)

    def test_random_horizons_and_random_starts_are_deterministic(self) -> None:
        config = WindowConfig(2, 4, horizon_mode="random", allowed_horizons=(1, 2, 4), random_start=True, seed=123)
        first, second = SequenceWindowDataset(self.train, config), SequenceWindowDataset(self.train, config)
        self.assertEqual(len(first), len(self.train))
        self.assertEqual([first.numpy_sample(i)["prediction_horizon"] for i in range(len(first))],
                         [second.numpy_sample(i)["prediction_horizon"] for i in range(len(second))])
        self.assertEqual([first.numpy_sample(i)["start_index"] for i in range(len(first))],
                         [second.numpy_sample(i)["start_index"] for i in range(len(second))])

    def test_augmentation_round_trip_alignment_and_render_equivalence(self) -> None:
        dataset = SequenceWindowDataset(self.train, WindowConfig(1, 6))
        original = dataset.numpy_sample(0, augment=False)
        env_raw = self.train.manifest["config"]["environment"].copy()
        env_raw["resolution"] = tuple(env_raw["resolution"])
        env_raw["world_bounds"] = tuple(env_raw["world_bounds"])
        environment = EnvironmentConfig(**env_raw)
        for transform in (GeometricTransform.HORIZONTAL, GeometricTransform.VERTICAL, GeometricTransform.ROTATE_180):
            with self.subTest(transform=transform):
                once = transform_window(original, transform, dataset.world_bounds)
                twice = transform_window(once, transform, dataset.world_bounds)
                for field in ("observations", "states", "commanded_actions", "executed_displacements", "goal", "layout_metadata", "collisions", "collision_types"):
                    np.testing.assert_allclose(twice[field], original[field], atol=2e-6, equal_nan=True)
                np.testing.assert_allclose(np.diff(once["states"], axis=0), once["executed_displacements"], atol=2e-6)
                np.testing.assert_array_equal(once["collisions"], original["collisions"])
                validate_render_equivalence(once, environment)

    def test_every_frame_receives_same_transform_and_seed_choice_is_stable(self) -> None:
        probabilities = {"identity": 0.0, "horizontal": 1.0, "vertical": 0.0, "rotate_180": 0.0}
        dataset = SequenceWindowDataset(self.train, WindowConfig(1, 6))
        original = dataset.numpy_sample(0, augment=False)
        transformed = transform_window(original, GeometricTransform.HORIZONTAL, dataset.world_bounds)
        np.testing.assert_array_equal(transformed["observations"], np.flip(original["observations"], axis=-1))
        self.assertEqual(choose_transform(probabilities, 5, 10), choose_transform(probabilities, 5, 10))

    def test_normalization_is_train_only_persistent_and_invertible(self) -> None:
        stats = fit_normalization(self.train)
        value = self.train[0].states
        np.testing.assert_allclose(stats.inverse("states", stats.transform("states", value)), value, atol=1e-6)
        np.testing.assert_array_equal(stats.transform("observations", self.train[0].observations), self.train[0].observations)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            stats.save(path)
            loaded = NormalizationStats.load(path)
            self.assertEqual(stats, loaded)
        with self.assertRaises(ValueError):
            fit_normalization(ShardedTrajectoryDataset(self.temp.name, "val_normal"))

    def test_collate_masks_shapes_and_no_device_transfer(self) -> None:
        config = WindowConfig(2, 4, horizon_mode="random", allowed_horizons=(1, 2, 4), seed=4)
        dataset = SequenceWindowDataset(self.train, config)
        loader = make_dataloader(dataset, LoaderConfig(batch_size=3, num_workers=0, shuffle=False))
        batch = next(iter(loader))
        self.assertEqual(batch["observations"].shape[:2], (3, 6))
        self.assertEqual(batch["commanded_actions"].shape[:2], (3, 5))
        self.assertEqual(batch["target_observations"].shape[:2], (3, 4))
        self.assertEqual(batch["target_valid_mask"].sum().item(), batch["prediction_horizon"].sum().item())
        self.assertEqual(batch["observations"].device.type, "cpu")

    def test_optional_fields_and_stable_aliases(self) -> None:
        full = SequenceWindowDataset(self.train, WindowConfig(2, 2))[0]
        self.assertIn("actions", full); self.assertIn("goals", full); self.assertIn("valid_mask", full)
        reduced = SequenceWindowDataset(
            self.train, WindowConfig(2, 2, include_goals=False, include_collisions=False, include_layout=False)
        )[0]
        for field in ("goal", "goals", "collisions", "collision_types", "layout_metadata"):
            self.assertNotIn(field, reduced)

    def test_validation_keeps_incomplete_batch_and_multiworker_matches(self) -> None:
        dataset = SequenceWindowDataset(self.train, WindowConfig(2, 2, seed=8))
        zero = list(make_dataloader(dataset, LoaderConfig(batch_size=3, num_workers=0, shuffle=False)))
        multi = list(make_dataloader(dataset, LoaderConfig(batch_size=3, num_workers=2, shuffle=False, persistent_workers=False)))
        self.assertEqual([len(batch["states"]) for batch in zero], [3, 3, 2])
        self.assertEqual([len(batch["states"]) for batch in multi], [3, 3, 2])
        for left, right in zip(zero, multi):
            torch.testing.assert_close(left["states"], right["states"])

    def test_uniform_trajectory_sampler_equalizes_episode_probability(self) -> None:
        dataset = SequenceWindowDataset(self.train, WindowConfig(2, 2))
        # Simulate unequal episode window counts without changing trajectory data.
        dataset._index = dataset._index[:-2]
        sampler = make_sampler(dataset, "uniform_trajectories", seed=17)
        self.assertIsNotNone(sampler)
        weights = sampler.weights.tolist()  # type: ignore[union-attr]
        totals: dict[int, float] = {}
        for weight, (episode_id, _) in zip(weights, dataset._index):
            totals[episode_id] = totals.get(episode_id, 0.0) + weight
        self.assertEqual(set(totals), {0, 1})
        self.assertAlmostEqual(totals[0], totals[1])

    def test_loader_config_rejects_unknown_sampler(self) -> None:
        with self.assertRaises(ValueError):
            LoaderConfig(sampling_strategy="not-a-strategy")  # type: ignore[arg-type]

    def test_shard_local_sampler_is_complete_deterministic_and_local(self) -> None:
        dataset = SequenceWindowDataset(self.train, WindowConfig(2, 2))
        first = list(make_sampler(dataset, "shard_local", seed=12))
        second_dataset = SequenceWindowDataset(self.train, WindowConfig(2, 2))
        second = list(make_sampler(second_dataset, "shard_local", seed=12))
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), list(range(len(dataset))))
        boundaries = np.cumsum(self.train._counts)
        shard_series = [int(np.searchsorted(boundaries, dataset._index[index][0], side="right")) for index in first]
        # Each shard appears in one contiguous block.
        self.assertEqual(len([i for i in range(1, len(shard_series)) if shard_series[i] != shard_series[i-1]]) + 1,
                         len(set(shard_series)))

    def test_diagnostics_are_deterministic_and_serializable(self) -> None:
        window = WindowConfig(2, 2)
        first = summarize_dataset(self.train, [window])
        second = summarize_dataset(self.train, [window])
        self.assertEqual(first, second)
        self.assertEqual(first["windows"][0]["num_valid_windows"], 8)
        json.dumps(first, sort_keys=True)
        with tempfile.TemporaryDirectory() as directory:
            write_summary(first, Path(directory) / "summary.json", Path(directory) / "summary.md")
            self.assertTrue((Path(directory) / "summary.md").read_text().startswith("# Dataset summary"))

    def test_all_window_configs_validate(self) -> None:
        for path in sorted((ROOT / "configs/data").glob("windows_*.json")):
            with self.subTest(path=path.name):
                pipeline_config_from_dict(load_json_config(path))


if __name__ == "__main__":
    unittest.main()
