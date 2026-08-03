from __future__ import annotations
import hashlib, json
from .configuration import ExperimentConfig


def experiment_id(config: ExperimentConfig) -> str:
    payload = config.to_dict().copy()
    payload["runtime"] = {**payload["runtime"], "seed": 0}
    payload["experiment"] = {**payload["experiment"], "seeds": []}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def run_id(config: ExperimentConfig, seed: int | None = None) -> str:
    return f"{experiment_id(config)}-s{config.runtime.seed if seed is None else seed}"
