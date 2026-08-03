"""Versioned complete training checkpoints."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from action_jepa.models import JEPA
from .ema import EMASchedule
from .state import TrainerState

CHECKPOINT_SCHEMA_VERSION = 1


def save_checkpoint(path: str | Path, model: JEPA, optimizer: torch.optim.Optimizer,
                    scheduler: Any, ema_schedule: EMASchedule, state: TrainerState,
                    resolved_config: dict[str, Any], git_commit: str | None = None,
                    normalization_reference: str | None = None,
                    metric_log_reference: str | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "online_encoder": model.online_encoder.state_dict(), "target_encoder": model.target_encoder.state_dict(),
        "dynamics": model.dynamics.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "ema": ema_schedule.state_dict(), "trainer_state": state.__dict__.copy(),
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
        "resolved_config": resolved_config, "git_commit": git_commit,
        "normalization_reference": normalization_reference, "metric_log_reference": metric_log_reference,
    }
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, model: JEPA, optimizer: torch.optim.Optimizer | None = None,
                    scheduler: Any = None, ema_schedule: EMASchedule | None = None,
                    *, restore_rng: bool = True) -> tuple[TrainerState, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema {payload.get('schema_version')!r}; expected {CHECKPOINT_SCHEMA_VERSION}")
    model.online_encoder.load_state_dict(payload["online_encoder"])
    model.target_encoder.load_state_dict(payload["target_encoder"])
    model.dynamics.load_state_dict(payload["dynamics"])
    model._freeze_target()
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload["scheduler"] is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if ema_schedule is not None:
        ema_schedule.load_state_dict(payload["ema"])
    if restore_rng:
        torch.set_rng_state(payload["rng"]["torch"])
        np.random.set_state(payload["rng"]["numpy"])
        random.setstate(payload["rng"]["python"])
    return TrainerState(**payload["trainer_state"]), payload
