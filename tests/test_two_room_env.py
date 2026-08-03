from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.envs import (
    CollisionType, EnvironmentConfig, Layout, LayoutRanges, Range, TwoRoomEnv,
    sample_layout, validate_layout,
)


class TwoRoomEnvironmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EnvironmentConfig(
            resolution=(64, 64), wall_orientation="vertical", wall_thickness=0.025,
            agent_radius=0.025, max_action_magnitude=2.0, episode_length=10, seed=3,
        )
        self.layout = Layout("vertical", 0.5, 0.025, 0.5, 0.2)
        self.env = TwoRoomEnv(self.config, self.layout)

    def test_world_pixel_round_trip_and_orientation(self) -> None:
        for point in (np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([0.31, 0.72])):
            row, col = self.env.world_to_pixel(point)
            np.testing.assert_allclose(self.env.pixel_to_world(row, col), point, atol=2e-7)
        self.assertEqual(self.env.world_to_pixel(np.array([0.0, 1.0])), (0.0, 0.0))

    def test_render_is_deterministic_semantic_float32(self) -> None:
        self.env.reset(position=np.array([0.2, 0.5]))
        first = self.env.render_observation()
        second = self.env.render_observation()
        self.assertEqual(first.shape, (2, 64, 64))
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(first[0].sum(), 0)
        self.assertGreater(first[1].sum(), 0)

    def test_wall_has_doorway_gap(self) -> None:
        self.env.reset(position=np.array([0.2, 0.2]))
        obs = self.env.render_observation()
        door_row, wall_col = self.env.world_to_pixel(np.array([0.5, 0.5]))
        solid_row, _ = self.env.world_to_pixel(np.array([0.5, 0.2]))
        self.assertEqual(obs[1, round(door_row), round(wall_col)], 0.0)
        self.assertEqual(obs[1, round(solid_row), round(wall_col)], 1.0)

    def test_agent_renders_near_boundary(self) -> None:
        self.env.reset(position=np.array([0.025, 0.5]))
        self.assertGreater(self.env.render_observation()[0, :, :3].sum(), 0)

    def test_free_movement(self) -> None:
        self.env.reset(position=np.array([0.2, 0.5]))
        result = self.env.step(np.array([0.1, 0.0]))
        self.assertFalse(result.collision)
        np.testing.assert_allclose(result.state.position, [0.3, 0.5], atol=1e-6)

    def test_every_outer_boundary_and_radius(self) -> None:
        cases = (([0.2, 0.5], [-1, 0], 0, 0.025), ([0.8, 0.5], [1, 0], 0, 0.975),
                 ([0.2, 0.2], [0, -1], 1, 0.025), ([0.2, 0.8], [0, 1], 1, 0.975))
        for start, action, axis, expected in cases:
            with self.subTest(action=action):
                self.env.reset(position=np.array(start))
                result = self.env.step(np.array(action))
                self.assertEqual(result.collision_type, CollisionType.BOUNDARY)
                self.assertAlmostEqual(float(result.state.position[axis]), expected, places=5)

    def test_interior_wall_and_no_tunneling(self) -> None:
        self.env.reset(position=np.array([0.2, 0.2]))
        result = self.env.step(np.array([0.8, 0.0]))
        self.assertEqual(result.collision_type, CollisionType.INTERIOR_WALL)
        self.assertLess(result.state.position[0], 0.5)
        self.assertAlmostEqual(float(result.state.position[0]), 0.5 - 0.0125 - 0.025, places=5)

    def test_doorway_traversal(self) -> None:
        self.env.reset(position=np.array([0.2, 0.5]))
        result = self.env.step(np.array([0.6, 0.0]))
        self.assertFalse(result.collision)
        self.assertGreater(result.state.position[0], 0.5)

    def test_diagonal_collision_and_grazing_contact(self) -> None:
        self.env.reset(position=np.array([0.2, 0.2]))
        self.assertEqual(self.env.step(np.array([0.6, 0.2])).collision_type, CollisionType.INTERIOR_WALL)
        self.env.reset(position=np.array([0.2, 0.424999]))
        self.assertEqual(self.env.step(np.array([0.6, 0.0])).collision_type, CollisionType.INTERIOR_WALL)

    def test_parallel_movement_and_repeated_contact_are_stable(self) -> None:
        surface_x = 0.5 - 0.0125 - 0.025
        self.env.reset(position=np.array([surface_x, 0.2]))
        parallel = self.env.step(np.array([0.0, 0.05]))
        self.assertFalse(parallel.collision)
        first = self.env.step(np.array([0.1, 0.0]))
        second = self.env.step(np.array([0.1, 0.0]))
        self.assertTrue(first.collision and second.collision)
        self.assertLessEqual(float(np.linalg.norm(second.executed_displacement)), 2e-6)

    def test_action_is_clipped_deterministically(self) -> None:
        config = replace(self.config, max_action_magnitude=0.1)
        a, b = TwoRoomEnv(config, self.layout), TwoRoomEnv(config, self.layout)
        for env in (a, b):
            env.reset(seed=44, position=np.array([0.2, 0.5]))
        ra, rb = a.step(np.array([1.0, 0.0])), b.step(np.array([1.0, 0.0]))
        np.testing.assert_array_equal(ra.state.position, rb.state.position)
        self.assertAlmostEqual(float(np.linalg.norm(ra.commanded_action)), 0.1, places=6)

    def test_seeded_sampling_is_valid_and_reproducible(self) -> None:
        a, b = TwoRoomEnv(self.config, self.layout), TwoRoomEnv(self.config, self.layout)
        a.reset(seed=99)
        b.reset(seed=99)
        np.testing.assert_array_equal(a.get_state().position, b.get_state().position)
        for _ in range(100):
            self.assertTrue(a.is_valid_position(a.sample_valid_state()))

    def test_seeded_layout_and_validation_for_both_orientations(self) -> None:
        ranges = LayoutRanges(Range(0.4, 0.6), Range(0.35, 0.65), Range(0.15, 0.25))
        one = sample_layout(self.config, ranges, np.random.default_rng(123))
        two = sample_layout(self.config, ranges, np.random.default_rng(123))
        self.assertEqual(one, two)
        horizontal_config = replace(self.config, wall_orientation="horizontal")
        horizontal = sample_layout(horizontal_config, ranges, np.random.default_rng(2))
        validate_layout(horizontal_config, horizontal)
        env = TwoRoomEnv(horizontal_config, horizontal)
        for _ in range(50):
            self.assertTrue(env.is_valid_position(env.sample_valid_state()))

    def test_horizontal_wall_collision_and_doorway_traversal(self) -> None:
        config = replace(self.config, wall_orientation="horizontal")
        layout = Layout("horizontal", 0.5, 0.025, 0.5, 0.2)
        env = TwoRoomEnv(config, layout)
        env.reset(position=np.array([0.2, 0.2]))
        self.assertEqual(env.step(np.array([0.0, 0.6])).collision_type, CollisionType.INTERIOR_WALL)
        env.reset(position=np.array([0.5, 0.2]))
        self.assertFalse(env.step(np.array([0.0, 0.6])).collision)

    def test_rounded_wall_corner_does_not_use_box_approximation(self) -> None:
        # This point is inside the corner's expanded bounding box but outside the
        # exact radius arc, and therefore is valid for a disk agent.
        point = np.array([0.4635, 0.424], dtype=np.float32)
        self.assertTrue(self.env.is_valid_position(point))
        self.env.reset(position=point)

    def test_invalid_doorway_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_layout(self.config, replace(self.layout, doorway_width=0.04))


if __name__ == "__main__":
    unittest.main()
