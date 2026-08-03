"""Deterministic module initialization helpers."""

from __future__ import annotations

import torch
from torch import nn


def initialize_module(module: nn.Module, seed: int) -> None:
    """Initialize without permanently changing the caller's torch RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for child in module.modules():
            if isinstance(child, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(child.weight, nonlinearity="relu")
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
            elif isinstance(child, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                if child.weight is not None:
                    nn.init.ones_(child.weight)
                if child.bias is not None:
                    nn.init.zeros_(child.bias)


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(parameter.numel() for parameter in module.parameters()
               if not trainable_only or parameter.requires_grad)
