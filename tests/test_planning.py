from __future__ import annotations

import unittest

import torch

from action_jepa.models import JEPA, MLPDynamics, SmallConvEncoder
from action_jepa.planning import latent_random_shooting


class LatentMPCTest(unittest.TestCase):
    def test_random_shooting_is_deterministic_and_bounded(self) -> None:
        model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=1),
                     MLPDynamics(8, hidden_dim=12, seed=2))
        probe = torch.nn.Linear(8, 2)
        context = torch.zeros(2, 2, 32, 32)
        first = latent_random_shooting(model, context, torch.tensor([0.8, 0.2]), probe,
                                       candidate_count=16, horizon=4, seed=9)
        second = latent_random_shooting(model, context, torch.tensor([0.8, 0.2]), probe,
                                        candidate_count=16, horizon=4, seed=9)
        torch.testing.assert_close(first.action_sequence, second.action_sequence)
        self.assertLessEqual(float(first.action_sequence.norm(dim=-1).max()), 0.120001)
        self.assertEqual(first.candidate_count, 16)
        self.assertEqual(first.horizon, 4)


if __name__ == "__main__":
    unittest.main()
