from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

from action_jepa.evaluation import future_observation_invariant
from action_jepa.losses import collapse_diagnostics, masked_prediction_loss, vicreg_regularization
from action_jepa.models import GRUDynamics, JEPA, MLPDynamics, SmallConvEncoder
from action_jepa.training import EMASchedule, LossConfig, Trainer, load_checkpoint, save_checkpoint, update_ema


def make_batch(batch: int = 3, context: int = 2, horizon: int = 3) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    return {"context_observations": torch.rand(batch, context, 2, 64, 64, generator=generator),
            "target_observations": torch.rand(batch, horizon, 2, 64, 64, generator=generator),
            "prediction_actions": torch.rand(batch, horizon, 2, generator=generator),
            "target_valid_mask": torch.ones(batch, horizon, dtype=torch.bool),
            "executed_displacements": torch.full((batch, horizon, 2), 999.0)}


class EncoderDynamicsTest(unittest.TestCase):
    def test_encoder_shapes_seed_and_parameter_count(self) -> None:
        first, second = SmallConvEncoder(latent_dim=16, seed=5), SmallConvEncoder(latent_dim=16, seed=5)
        self.assertEqual(first(torch.zeros(2, 2, 64, 64)).shape, (2, 16))
        self.assertEqual(first(torch.zeros(2, 2, 32, 32)).shape, (2, 16))
        self.assertEqual(first(torch.zeros(2, 3, 2, 64, 64)).shape, (2, 3, 16))
        for left, right in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(left, right)
        self.assertGreater(first.num_parameters, 0)

    def test_mlp_action_sensitivity_and_agnostic_invariance(self) -> None:
        latent, zero, one = torch.randn(2, 8), torch.zeros(2, 2), torch.ones(2, 2)
        conditioned = MLPDynamics(8, hidden_dim=16, seed=2)
        agnostic = MLPDynamics(8, hidden_dim=16, action_conditioned=False, seed=2)
        self.assertFalse(torch.equal(conditioned.predict_next(latent, zero)[0], conditioned.predict_next(latent, one)[0]))
        torch.testing.assert_close(agnostic.predict_next(latent, zero)[0], agnostic.predict_next(latent, one)[0])
        self.assertEqual(conditioned.rollout(latent, torch.randn(2, 4, 2)).predicted_latents.shape, (2, 4, 8))

    def test_gru_shapes_and_hidden_reset(self) -> None:
        model = GRUDynamics(8, hidden_dim=10, seed=3)
        latent, actions = torch.randn(2, 8), torch.randn(2, 4, 2)
        first, second = model.rollout(latent, actions), model.rollout(latent, actions)
        self.assertEqual(first.predicted_latents.shape, (2, 4, 8))
        self.assertEqual(first.hidden_states.shape, (2, 4, 10))
        torch.testing.assert_close(first.predicted_latents, second.predicted_latents)


class JEPALifecycleCausalityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, normalization="batch", seed=1),
                          MLPDynamics(8, hidden_dim=12, seed=2))
        self.batch = make_batch()

    def test_target_frozen_eval_and_optimizer_exclusion(self) -> None:
        self.model.train()
        self.assertFalse(self.model.target_encoder.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.model.target_encoder.parameters()))
        optimizer = torch.optim.SGD(self.model.trainable_parameters(), lr=0.01)
        ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        self.assertFalse(any(id(parameter) in ids for parameter in self.model.target_encoder.parameters()))
        before = copy.deepcopy(self.model.target_encoder.state_dict())
        output = self.model(self.batch["context_observations"], self.batch["target_observations"],
                            self.batch["prediction_actions"], self.batch["target_valid_mask"])
        output.predicted_latents.sum().backward()
        self.assertTrue(all(parameter.grad is None for parameter in self.model.target_encoder.parameters()))
        for key, value in before.items():
            torch.testing.assert_close(value, self.model.target_encoder.state_dict()[key])

    def test_ema_parameter_and_buffers(self) -> None:
        with torch.no_grad():
            next(self.model.online_encoder.parameters()).add_(2.0)
            for buffer in self.model.online_encoder.buffers():
                buffer.add_(1) if not buffer.is_floating_point() else buffer.add_(2.0)
        target_before = copy.deepcopy(self.model.target_encoder.state_dict())
        update_ema(self.model.online_encoder, self.model.target_encoder, 0.5)
        for key, target in self.model.target_encoder.state_dict().items():
            online, before = self.model.online_encoder.state_dict()[key], target_before[key]
            expected = (before * 0.5 + online * 0.5) if target.is_floating_point() else online
            torch.testing.assert_close(target, expected)

    def test_future_observation_and_action_causality(self) -> None:
        context, target, actions, mask = (self.batch[key] for key in
            ("context_observations", "target_observations", "prediction_actions", "target_valid_mask"))
        self.assertTrue(future_observation_invariant(self.model, context, target, actions, mask))
        original = self.model(context, target, actions, mask).predicted_latents
        changed = actions.clone(); changed[:, 1] += 10
        altered = self.model(context, target, changed, mask).predicted_latents
        torch.testing.assert_close(original[:, 0], altered[:, 0])
        self.assertFalse(torch.equal(original[:, 1:], altered[:, 1:]))

    def test_teacher_forcing_and_padding_isolation(self) -> None:
        context, target, actions, mask = (self.batch[key] for key in
            ("context_observations", "target_observations", "prediction_actions", "target_valid_mask"))
        recurrent = self.model(context, target, actions, mask, "recurrent").predicted_latents
        recurrent_changed = self.model(context, target + 5, actions, mask, "recurrent").predicted_latents
        torch.testing.assert_close(recurrent, recurrent_changed)
        teacher = self.model(context, target, actions, mask, "teacher_forced").predicted_latents
        teacher_changed = self.model(context, target + 5, actions, mask, "teacher_forced").predicted_latents
        torch.testing.assert_close(teacher[:, 0], teacher_changed[:, 0])
        self.assertFalse(torch.equal(teacher[:, 1:], teacher_changed[:, 1:]))
        short_mask = mask.clone(); short_mask[:, 2] = False
        noisy = actions.clone(); noisy[:, 2] = 1e6
        first = self.model(context, target, actions, short_mask).predicted_latents
        second = self.model(context, target, noisy, short_mask).predicted_latents
        torch.testing.assert_close(first, second)


class LossTrainerCheckpointTest(unittest.TestCase):
    def test_prediction_masks_discount_and_vicreg_edges(self) -> None:
        prediction, target = torch.tensor([[[1.0], [2.0]], [[3.0], [100.0]]]), torch.zeros(2, 2, 1)
        mask = torch.tensor([[True, True], [True, False]])
        output = masked_prediction_loss(prediction, target, mask, gamma=0.5)
        torch.testing.assert_close(output.per_horizon, torch.tensor([5.0, 4.0]))
        self.assertAlmostEqual(float(output.loss), (5 + 2) / 1.5, places=6)
        padded = prediction.clone(); padded[1, 1] = -999
        torch.testing.assert_close(output.loss, masked_prediction_loss(padded, target, mask, gamma=0.5).loss)
        single = vicreg_regularization(torch.ones(1, 1, 3), torch.ones(1, 1, dtype=torch.bool))
        self.assertTrue(torch.isfinite(single.loss)); self.assertEqual(float(single.covariance_loss), 0.0)
        empty = vicreg_regularization(torch.ones(1, 1, 3), torch.zeros(1, 1, dtype=torch.bool))
        self.assertEqual(float(empty.loss), 0.0)
        self.assertTrue(all(torch.isfinite(value) for value in collapse_diagnostics(prediction, mask).values()))

    def test_schedule_training_checkpoint_and_resume(self) -> None:
        torch.manual_seed(4)
        model = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=4), MLPDynamics(8, hidden_dim=12, seed=5))
        optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-3)
        ema = EMASchedule(0.8, 0.99, 4)
        trainer = Trainer(model, optimizer, ema, LossConfig(variance_weight=0.1, covariance_weight=0.01), gradient_clip=1.0)
        metrics = trainer.step(make_batch(batch=2))
        self.assertEqual(metrics["split"], "train"); self.assertEqual(trainer.state.step, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, None, ema, trainer.state, {"seed": 4})
            restored = JEPA(SmallConvEncoder(latent_dim=8, base_channels=4, seed=9), MLPDynamics(8, hidden_dim=12, seed=9))
            restored_optimizer = torch.optim.Adam(restored.trainable_parameters(), lr=1e-3)
            restored_ema = EMASchedule()
            state, payload = load_checkpoint(path, restored, restored_optimizer, None, restored_ema)
            self.assertEqual(state, trainer.state); self.assertEqual(payload["resolved_config"], {"seed": 4})
            self.assertEqual(restored_ema.state_dict(), ema.state_dict())
            for left, right in zip(model.state_dict().values(), restored.state_dict().values()):
                torch.testing.assert_close(left, right)
            # The same next batch produces an exactly matching continuation.
            continuation_batch = make_batch(batch=2)
            trainer.step(continuation_batch)
            restored_trainer = Trainer(restored, restored_optimizer, restored_ema,
                LossConfig(variance_weight=0.1, covariance_weight=0.01), gradient_clip=1.0)
            restored_trainer.state = state
            restored_trainer.step(continuation_batch)
            for left, right in zip(model.state_dict().values(), restored.state_dict().values()):
                torch.testing.assert_close(left, right)


if __name__ == "__main__":
    unittest.main()
