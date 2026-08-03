from __future__ import annotations

import unittest

import torch

from action_jepa.models import JEPA, MLPDynamics, SmallConvEncoder
from action_jepa.planning import (CEMConfig, MPCObjectiveWeights, cem_optimize_actions,
    latent_cem_mpc, score_predicted_trajectory, synthetic_collision_ranking_gate,
    tiny_true_dynamics_baselines)


class CoordinateHead(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[..., :2]


class CollisionHead(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[..., 2:3]


class MPCV2ScoringTest(unittest.TestCase):
    def test_collision_penalty_changes_ranking_and_rejects_wall_crossing(self) -> None:
        result = synthetic_collision_ranking_gate()
        self.assertTrue(result["passed"])
        self.assertEqual(result["without_collision_best"], 0)
        self.assertEqual(result["with_collision_best"], 1)

    def test_objective_terms_have_documented_sign_and_normalization(self) -> None:
        latents = torch.tensor([[[0.25, 0.0, 0.0], [0.50, 0.0, 0.0]]])
        initial = torch.tensor([[0.0, 0.0, 0.0]])
        actions = torch.tensor([[[0.08, 0.0], [0.08, 0.0]]])
        terms = score_predicted_trajectory(latents, actions, torch.tensor([1.0, 0.0]),
            CoordinateHead(), CollisionHead(), initial, max_action_magnitude=0.08,
            world_diagonal=1.0, weights=MPCObjectiveWeights())
        self.assertAlmostEqual(float(terms["final_goal"]), 0.5)
        self.assertLess(float(terms["progress"]), 0.0)
        self.assertAlmostEqual(float(terms["collision"]), 0.5)
        self.assertAlmostEqual(float(terms["action_magnitude"]), 1.0)
        self.assertAlmostEqual(float(terms["action_smoothness"]), 0.0)
        self.assertAlmostEqual(float(terms["predicted_initial_distance"]), 1.0)
        self.assertAlmostEqual(float(terms["predicted_final_distance"]), 0.5)
        self.assertAlmostEqual(float(terms["predicted_distance_progress"]), 0.5)

    def test_collision_probe_is_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a collision probe"):
            score_predicted_trajectory(torch.zeros(1, 2, 3), torch.zeros(1, 2, 2),
                torch.zeros(2), CoordinateHead(), None, torch.zeros(1, 3),
                max_action_magnitude=0.08)  # type: ignore[arg-type]


class CEMTest(unittest.TestCase):
    def test_cem_is_deterministic_bounded_and_temporally_chunked(self) -> None:
        config = CEMConfig(population_size=64, elite_fraction=0.125, iterations=3,
                           horizon=12, action_chunks=3)
        target = torch.tensor([0.06, -0.01])
        score = lambda actions: (actions - target).square().mean(dim=(1, 2))
        first = cem_optimize_actions(score, config, max_action_magnitude=0.08, seed=4)
        second = cem_optimize_actions(score, config, max_action_magnitude=0.08, seed=4)
        torch.testing.assert_close(first.action_sequence, second.action_sequence, rtol=0, atol=0)
        self.assertLessEqual(float(first.action_sequence.norm(dim=-1).max()), 0.080001)
        self.assertEqual(len(first.iteration_diagnostics), config.iterations)
        self.assertTrue(all(row["elite_action_diversity"] >= 0
                            for row in first.iteration_diagnostics))
        for chunk in first.action_sequence.reshape(3, 4, 2):
            torch.testing.assert_close(chunk, chunk[:1].expand_as(chunk))

    def test_learned_latent_cem_is_deterministic(self) -> None:
        model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=1),
                     MLPDynamics(8, hidden_dim=12, seed=2))
        coordinate = torch.nn.Linear(8, 2); collision = torch.nn.Linear(8, 1)
        context = torch.zeros(2, 2, 32, 32)
        config = CEMConfig(population_size=16, elite_fraction=0.25, iterations=2,
                           horizon=4, action_chunks=2)
        first = latent_cem_mpc(model, context, torch.tensor([0.8, 0.2]), coordinate,
            collision, cem=config, max_action_magnitude=0.08, seed=9)
        second = latent_cem_mpc(model, context, torch.tensor([0.8, 0.2]), coordinate,
            collision, cem=config, max_action_magnitude=0.08, seed=9)
        torch.testing.assert_close(first.action_sequence, second.action_sequence, rtol=0, atol=0)
        self.assertLessEqual(float(first.action_sequence.norm(dim=-1).max()), 0.080001)


class TrueDynamicsGateTest(unittest.TestCase):
    def test_true_dynamics_cem_beats_random_on_tiny_fixture(self) -> None:
        result = tiny_true_dynamics_baselines()
        self.assertTrue(result["passed"])
        random = result["baselines"]["random_actions"]
        cem = result["baselines"]["true_dynamics_cem"]
        self.assertGreater(cem["success"], random["success"])
        self.assertGreaterEqual(random["mean_goal_distance"] - cem["mean_goal_distance"], 0.10)


if __name__ == "__main__":
    unittest.main()
