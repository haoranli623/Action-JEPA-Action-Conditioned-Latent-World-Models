"""Trainer configuration and mutable progress state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainerState:
    epoch: int = 0
    step: int = 0
    micro_step: int = 0
    optimizer_steps: int = 0
    skipped_steps: int = 0
    best_validation_loss: float = float("inf")
