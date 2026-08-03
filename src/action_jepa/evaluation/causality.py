"""Reusable causal-invariance checks."""

from __future__ import annotations

import torch
from action_jepa.models import JEPA


@torch.no_grad()
def future_observation_invariant(model: JEPA, context: torch.Tensor, targets: torch.Tensor,
                                 actions: torch.Tensor, mask: torch.Tensor) -> bool:
    first = model(context, targets, actions, mask, "recurrent").predicted_latents
    second = model(context, targets + torch.randn_like(targets), actions, mask, "recurrent").predicted_latents
    return bool(torch.equal(first, second))
