"""Online/target JEPA wrapper with causal latent rollout."""

from __future__ import annotations

import copy
import torch
from torch import nn

from .dynamics import LatentDynamics
from .interfaces import JEPAOutput, RolloutMode


class JEPA(nn.Module):
    def __init__(self, online_encoder: nn.Module, dynamics: LatentDynamics):
        super().__init__()
        self.online_encoder = online_encoder
        self.target_encoder = copy.deepcopy(online_encoder)
        self.dynamics = dynamics
        self._freeze_target()

    def _freeze_target(self) -> None:
        self.target_encoder.eval()
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "JEPA":
        super().train(mode)
        self.target_encoder.eval()
        return self

    def trainable_parameters(self):
        yield from self.online_encoder.parameters()
        yield from self.dynamics.parameters()

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        return self.online_encoder(observations)

    @torch.no_grad()
    def encode_targets(self, observations: torch.Tensor) -> torch.Tensor:
        self.target_encoder.eval()
        return self.target_encoder(observations).detach()

    def forward(self, context_observations: torch.Tensor, target_observations: torch.Tensor,
                commanded_actions: torch.Tensor, valid_mask: torch.Tensor | None = None,
                mode: RolloutMode = "recurrent") -> JEPAOutput:
        if context_observations.ndim != 5 or target_observations.ndim != 5:
            raise ValueError("context and target observations must be [B,T,C,H,W]")
        initial = self.online_encoder(context_observations[:, -1])
        targets = self.encode_targets(target_observations)
        rollout = self.dynamics.rollout(initial, commanded_actions, mode=mode,
                                         teacher_latents=targets if mode == "teacher_forced" else None,
                                         valid_mask=valid_mask)
        return JEPAOutput(rollout.predicted_latents, targets, rollout.valid_mask,
                          rollout.hidden_states, initial[:, None], mode, commanded_actions.shape[1])
