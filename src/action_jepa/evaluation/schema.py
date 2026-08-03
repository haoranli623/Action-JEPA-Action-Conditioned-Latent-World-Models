"""Versioned standardized evaluation result rows."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any

RESULT_SCHEMA_VERSION = 1
GROUPS = ("loss", "representation", "rollout", "action_sensitivity", "coordinate_probe",
          "collision_probe", "efficiency", "provenance")


@dataclass
class ResultRow:
    experiment_id: str
    run_id: str
    model_name: str
    seed: int
    split: str
    checkpoint_step: int
    horizon: int
    status: str = "available"
    schema_version: int = RESULT_SCHEMA_VERSION
    loss: dict[str, Any] = field(default_factory=dict)
    representation: dict[str, Any] = field(default_factory=dict)
    rollout: dict[str, Any] = field(default_factory=dict)
    action_sensitivity: dict[str, Any] = field(default_factory=dict)
    coordinate_probe: dict[str, Any] = field(default_factory=dict)
    collision_probe: dict[str, Any] = field(default_factory=dict)
    efficiency: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def validate_result(value: dict[str, Any]) -> None:
    required = {"schema_version", "experiment_id", "run_id", "model_name", "seed", "split",
                "checkpoint_step", "horizon", "status", *GROUPS}
    missing, unknown = required - value.keys(), value.keys() - required
    if missing or unknown:
        raise ValueError(f"invalid result fields; missing={sorted(missing)}, unknown={sorted(unknown)}")
    if value["schema_version"] != RESULT_SCHEMA_VERSION:
        raise ValueError("incompatible result schema")
    if any(not isinstance(value[group], dict) for group in GROUPS):
        raise TypeError("result metric groups must be objects")
