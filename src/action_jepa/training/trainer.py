"""Small deterministic JEPA trainer used by CPU smoke and later training systems."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from action_jepa.losses import collapse_diagnostics, masked_prediction_loss, vicreg_regularization
from action_jepa.models import JEPA, RolloutMode
from .ema import EMASchedule, update_ema
from .state import TrainerState


@dataclass(frozen=True)
class LossConfig:
    prediction_kind: str = "mse"
    temporal_discount: float = 1.0
    prediction_weight: float = 1.0
    variance_weight: float = 1.0
    covariance_weight: float = 0.04
    variance_threshold: float = 1.0


class Trainer:
    def __init__(self, model: JEPA, optimizer: torch.optim.Optimizer, ema_schedule: EMASchedule,
                 loss_config: LossConfig = LossConfig(), scheduler: Any = None,
                 gradient_clip: float | None = None, device: str | torch.device = "cpu",
                 gradient_accumulation_steps: int = 1, invalid_step_policy: str = "fail"):
        self.model, self.optimizer, self.ema_schedule = model, optimizer, ema_schedule
        self.loss_config, self.scheduler, self.gradient_clip = loss_config, scheduler, gradient_clip
        self.device, self.state = torch.device(device), TrainerState()
        if gradient_accumulation_steps <= 0 or invalid_step_policy not in ("fail", "skip"):
            raise ValueError("invalid gradient accumulation or invalid-step policy")
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.invalid_step_policy = invalid_step_policy
        self.model.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)

    def _inputs(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        required = ("context_observations", "target_observations", "prediction_actions", "target_valid_mask")
        if any(key not in batch for key in required):
            raise ValueError(f"batch must contain {required}; executed displacement is never a model input")
        return tuple(batch[key].to(self.device) for key in required)

    def step(self, batch: dict[str, torch.Tensor], mode: RolloutMode = "recurrent") -> dict[str, Any]:
        self.model.train()
        context, targets, actions, mask = self._inputs(batch)
        start = time.perf_counter()
        output = self.model(context, targets, actions, mask, mode)
        prediction = masked_prediction_loss(output.predicted_latents, output.target_latents, mask,
                                             self.loss_config.temporal_discount, self.loss_config.prediction_kind)
        vicreg = vicreg_regularization(output.predicted_latents, mask, self.loss_config.variance_weight,
                                       self.loss_config.covariance_weight, self.loss_config.variance_threshold)
        total = self.loss_config.prediction_weight * prediction.loss + vicreg.loss
        if not torch.isfinite(total):
            self.optimizer.zero_grad(set_to_none=True)
            self.state.skipped_steps += 1
            if self.invalid_step_policy == "skip":
                return {"step": self.state.step, "split": "train", "skipped": True, "reason": "non_finite_loss"}
            raise FloatingPointError("non-finite training loss")
        (total / self.gradient_accumulation_steps).backward()
        self.state.micro_step += 1
        trainable = list(self.model.trainable_parameters())
        updated = self.state.micro_step % self.gradient_accumulation_steps == 0
        gradient_norm = _gradient_norm(trainable)
        momentum = self.ema_schedule.value()
        if updated:
            gradient_norm = (torch.nn.utils.clip_grad_norm_(trainable, self.gradient_clip)
                             if self.gradient_clip is not None else gradient_norm)
            self.optimizer.step(); self.optimizer.zero_grad(set_to_none=True)
            momentum = self.ema_schedule.advance()
            update_ema(self.model.online_encoder, self.model.target_encoder, momentum)
            if self.scheduler is not None: self.scheduler.step()
            self.state.optimizer_steps += 1
        self.state.step += 1
        diagnostics = collapse_diagnostics(output.predicted_latents.detach(), mask)
        elapsed = time.perf_counter() - start
        metrics = _metrics(self.state, "train", total, prediction, vicreg, diagnostics,
                        self.optimizer.param_groups[0]["lr"], momentum, gradient_norm, elapsed)
        metrics["optimizer_updated"] = updated
        metrics["samples_per_second"] = context.shape[0] / max(elapsed, 1e-12)
        metrics["optimizer_steps_per_second"] = (1.0 / max(elapsed, 1e-12)) if updated else 0.0
        metrics["peak_device_memory_bytes"] = (torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda" else None)
        return metrics

    @torch.no_grad()
    def validate_batch(self, batch: dict[str, torch.Tensor], mode: RolloutMode = "recurrent") -> dict[str, Any]:
        self.model.eval()
        context, targets, actions, mask = self._inputs(batch)
        output = self.model(context, targets, actions, mask, mode)
        prediction = masked_prediction_loss(output.predicted_latents, output.target_latents, mask,
                                             self.loss_config.temporal_discount, self.loss_config.prediction_kind)
        vicreg = vicreg_regularization(output.predicted_latents, mask, self.loss_config.variance_weight,
                                       self.loss_config.covariance_weight, self.loss_config.variance_threshold)
        total = self.loss_config.prediction_weight * prediction.loss + vicreg.loss
        self.state.best_validation_loss = min(self.state.best_validation_loss, float(total))
        diagnostics = collapse_diagnostics(output.predicted_latents, mask)
        return _metrics(self.state, "validation", total, prediction, vicreg, diagnostics,
                        self.optimizer.param_groups[0]["lr"], self.ema_schedule.value(), torch.tensor(0.0), 0.0)


def _gradient_norm(parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    norms = [parameter.grad.norm() for parameter in parameters if parameter.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.tensor(0.0)


def _metrics(state: TrainerState, split: str, total: torch.Tensor, prediction: Any, vicreg: Any,
             diagnostics: dict[str, torch.Tensor], lr: float, momentum: float,
             gradient_norm: torch.Tensor, elapsed: float) -> dict[str, Any]:
    result: dict[str, Any] = {"step": state.step, "epoch": state.epoch, "split": split,
        "total_loss": float(total.detach()), "prediction_loss": float(prediction.loss.detach()),
        "vicreg_variance_loss": float(vicreg.variance_loss.detach()),
        "vicreg_covariance_loss": float(vicreg.covariance_loss.detach()),
        "per_horizon_losses": [float(value) for value in prediction.per_horizon.detach()],
        "learning_rate": float(lr), "ema_momentum": float(momentum),
        "gradient_norm": float(gradient_norm), "effective_valid_targets": int(prediction.valid_target_count),
        "wall_clock_seconds": float(elapsed)}
    result.update({key: float(value) for key, value in diagnostics.items()})
    if any(not math.isfinite(value) for key, value in result.items() if isinstance(value, float)):
        raise FloatingPointError("non-finite structured metric")
    return result
