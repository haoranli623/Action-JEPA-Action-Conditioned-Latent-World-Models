from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from action_jepa.envs import EnvironmentConfig, Layout, TwoRoomEnv
from action_jepa.planning import MPCObjectiveWeights
from run_mpc_root_cause_diagnostics import _binary_metrics, _ranking_metrics
from run_true_dynamics_cem_diagnostic import simulate


class RootCauseMetricTest(unittest.TestCase):
    def test_candidate_ranking_metrics_distinguish_correct_and_reversed_order(self) -> None:
        true = np.asarray([0.0, 1.0, 2.0, 3.0])
        collision = np.asarray([0, 0, 1, 1])
        correct = _ranking_metrics(true, true.copy(), collision,
                                   np.asarray([0.1, 0.2, 0.8, 0.9]))
        reversed_order = _ranking_metrics(true, -true, collision,
                                          np.asarray([0.9, 0.8, 0.2, 0.1]))
        self.assertAlmostEqual(correct["spearman"], 1.0)
        self.assertAlmostEqual(correct["kendall"], 1.0)
        self.assertAlmostEqual(correct["top_1_regret"], 0.0)
        self.assertAlmostEqual(reversed_order["spearman"], -1.0)
        self.assertAlmostEqual(reversed_order["kendall"], -1.0)
        self.assertEqual(reversed_order["top_1_regret"], 3.0)

    def test_collision_metrics_include_ranking_and_calibration(self) -> None:
        metrics = _binary_metrics(np.asarray([0.05, 0.10, 0.90, 0.95]),
                                  np.asarray([0, 0, 1, 1]))
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)
        self.assertEqual(metrics["false_negative_rate"], 0.0)
        self.assertEqual(len(metrics["histogram"]), 10)

    def test_fast_true_dynamics_cost_matches_public_environment_steps(self) -> None:
        config = EnvironmentConfig(max_action_magnitude=0.08, episode_length=8)
        layout = Layout("vertical", 0.5, 0.025, 0.5, 0.22)
        env = TwoRoomEnv(config, layout)
        start = np.asarray([0.35, 0.2], dtype=np.float32)
        goal = np.asarray([0.8, 0.8], dtype=np.float32)
        sequence = torch.tensor([[[0.08, 0.0], [0.08, 0.0],
                                  [0.0, 0.08], [0.0, 0.08]]])
        weights = MPCObjectiveWeights()
        fast = float(simulate(env, start, sequence, goal, weights)[0])

        env.reset(position=start)
        distances = []
        collisions = 0
        initial_distance = float(np.linalg.norm(start - goal))
        for action in sequence[0].numpy():
            result = env.step(action)
            distances.append(float(np.linalg.norm(result.state.position - goal)))
            collisions += int(result.collision)
        actions = sequence[0].numpy()
        expected = (
            distances[-1] / math.sqrt(2.0)
            + 0.25 * np.mean(np.asarray(distances) - initial_distance) / math.sqrt(2.0)
            + 2.0 * collisions / len(actions)
            + 0.01 * np.linalg.norm(actions, axis=-1).mean() / 0.08
            + 0.05 * np.linalg.norm(np.diff(actions, axis=0), axis=-1).mean() / 0.16
        )
        self.assertAlmostEqual(fast, float(expected), places=6)


if __name__ == "__main__":
    unittest.main()
