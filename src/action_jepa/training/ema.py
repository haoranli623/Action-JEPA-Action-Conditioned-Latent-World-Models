"""Safe EMA encoder updates and momentum schedules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import torch
from torch import nn


@dataclass
class EMASchedule:
    base_momentum: float = 0.99
    final_momentum: float | None = None
    total_steps: int = 1
    step: int = 0

    def __post_init__(self) -> None:
        final = self.base_momentum if self.final_momentum is None else self.final_momentum
        if not 0 <= self.base_momentum <= 1 or not 0 <= final <= 1 or self.total_steps <= 0:
            raise ValueError("EMA momenta must be in [0,1] and total_steps positive")
        self.final_momentum = final

    def value(self) -> float:
        if self.total_steps <= 1:
            return float(self.final_momentum)
        progress = min(self.step, self.total_steps - 1) / (self.total_steps - 1)
        interpolation = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.base_momentum + (float(self.final_momentum) - self.base_momentum) * interpolation

    def advance(self) -> float:
        momentum = self.value()
        self.step += 1
        return momentum

    def state_dict(self) -> dict[str, float | int | None]:
        return asdict(self)

    def load_state_dict(self, state: dict[str, float | int | None]) -> None:
        self.base_momentum = float(state["base_momentum"])
        self.final_momentum = float(state["final_momentum"]) if state["final_momentum"] is not None else None
        self.total_steps, self.step = int(state["total_steps"]), int(state["step"])


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None:
    if not 0 <= momentum <= 1:
        raise ValueError("EMA momentum must be in [0,1]")
    online_state, target_state = online.state_dict(), target.state_dict()
    if online_state.keys() != target_state.keys():
        raise ValueError("online and target encoder state schemas differ")
    for name, target_value in target_state.items():
        online_value = online_state[name]
        if target_value.is_floating_point():
            target_value.mul_(momentum).add_(online_value, alpha=1.0 - momentum)
        else:
            target_value.copy_(online_value)
