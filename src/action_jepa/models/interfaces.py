"""Typed outputs shared by latent dynamics and JEPA models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

RolloutMode = Literal["recurrent", "teacher_forced"]


@dataclass
class DynamicsOutput:
    predicted_latents: torch.Tensor
    valid_mask: torch.Tensor
    hidden_states: torch.Tensor | None
    rollout_mode: RolloutMode


@dataclass
class JEPAOutput:
    predicted_latents: torch.Tensor
    target_latents: torch.Tensor
    valid_mask: torch.Tensor
    hidden_states: torch.Tensor | None
    online_latents: torch.Tensor | None
    rollout_mode: RolloutMode
    prediction_horizon: int
