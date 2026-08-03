"""Strict dependency-free typed experiment configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class ExperimentGroup:
    name: str
    seeds: tuple[int, ...] = (0,)
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class DataGroup:
    dataset_root: str
    split: str = "train_in_distribution"
    context_length: int = 2
    prediction_horizon: int = 1
    allowed_horizons: tuple[int, ...] = (1,)
    stride: int = 1
    batch_size: int = 32
    num_workers: int = 0
    drop_last: bool = False
    normalization_path: str | None = None
    manifest_checksum: str | None = None
    normalization_checksum: str | None = None
    sampling_strategy: Literal["uniform_windows", "shard_local"] = "shard_local"


@dataclass(frozen=True)
class ModelGroup:
    name: str = "mlp_action_conditioned"
    action_dim: int = 2
    latent_dim: int = 128


@dataclass(frozen=True)
class EncoderGroup:
    input_channels: int = 2
    image_resolution: tuple[int, int] = (64, 64)
    base_channels: int = 16
    normalization: Literal["group", "batch", "none"] = "group"


@dataclass(frozen=True)
class DynamicsGroup:
    kind: Literal["mlp_action_agnostic", "mlp_action_conditioned", "gru", "transformer"] = "mlp_action_conditioned"
    hidden_dim: int = 256
    action_embedding_dim: int = 32
    model_width: int = 256
    num_layers: int = 4
    num_heads: int = 4
    feedforward_multiplier: int = 4
    dropout: float = 0.0
    max_horizon: int = 64


@dataclass(frozen=True)
class LossGroup:
    prediction_kind: Literal["mse", "normalized_mse", "cosine"] = "mse"
    temporal_discount: float = 1.0
    prediction_weight: float = 1.0
    variance_weight: float = 1.0
    covariance_weight: float = 0.04
    variance_threshold: float = 1.0


@dataclass(frozen=True)
class EMAGroup:
    base_momentum: float = 0.99
    final_momentum: float = 0.999
    total_steps: int = 1000


@dataclass(frozen=True)
class OptimizerGroup:
    kind: Literal["adamw"] = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    parameter_groups: tuple[str, ...] = ("online_encoder", "dynamics")


@dataclass(frozen=True)
class SchedulerGroup:
    kind: Literal["none", "cosine"] = "none"
    granularity: Literal["optimizer_step", "epoch"] = "optimizer_step"
    total_steps: int = 1000


@dataclass(frozen=True)
class TrainingGroup:
    max_steps: int = 1000
    rollout_mode: Literal["recurrent", "teacher_forced"] = "recurrent"
    gradient_accumulation_steps: int = 1
    gradient_clip: float | None = 1.0
    invalid_step_policy: Literal["fail", "skip"] = "fail"


@dataclass(frozen=True)
class ValidationGroup:
    split: str = "val_normal"
    every_steps: int = 100
    drop_last: bool = False
    best_metric: str = "total_loss"
    early_stopping_patience: int | None = None


@dataclass(frozen=True)
class EvaluationGroup:
    splits: tuple[str, ...] = ("val_normal",)
    horizons: tuple[int, ...] = (1, 5, 10, 20)
    teacher_forced_diagnostic: bool = True


@dataclass(frozen=True)
class ProbesGroup:
    coordinate: bool = True
    collision: bool = True
    epochs: int = 20
    learning_rate: float = 1e-2
    feature_source: Literal["online_observed", "target_observed", "recurrent_predicted", "teacher_forced_predicted"] = "online_observed"
    train_sources: tuple[str, ...] = ("online_observed", "target_observed", "recurrent_predicted", "teacher_forced_predicted")
    cross_source: bool = False


@dataclass(frozen=True)
class CheckpointingGroup:
    output_root: str = "outputs"
    save_best: bool = True
    save_last: bool = True
    overwrite: bool = False


@dataclass(frozen=True)
class LoggingGroup:
    jsonl: bool = True
    log_every_steps: int = 1


@dataclass(frozen=True)
class RuntimeGroup:
    device: str = "cpu"
    precision: Literal["float32", "float64"] = "float32"
    deterministic_algorithms: bool = False
    seed: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: ExperimentGroup
    data: DataGroup
    model: ModelGroup = field(default_factory=ModelGroup)
    encoder: EncoderGroup = field(default_factory=EncoderGroup)
    dynamics: DynamicsGroup = field(default_factory=DynamicsGroup)
    loss: LossGroup = field(default_factory=LossGroup)
    ema: EMAGroup = field(default_factory=EMAGroup)
    optimizer: OptimizerGroup = field(default_factory=OptimizerGroup)
    scheduler: SchedulerGroup = field(default_factory=SchedulerGroup)
    training: TrainingGroup = field(default_factory=TrainingGroup)
    validation: ValidationGroup = field(default_factory=ValidationGroup)
    evaluation: EvaluationGroup = field(default_factory=EvaluationGroup)
    probes: ProbesGroup = field(default_factory=ProbesGroup)
    checkpointing: CheckpointingGroup = field(default_factory=CheckpointingGroup)
    logging: LoggingGroup = field(default_factory=LoggingGroup)
    runtime: RuntimeGroup = field(default_factory=RuntimeGroup)

    def __post_init__(self) -> None:
        positive = {"context_length": self.data.context_length, "prediction_horizon": self.data.prediction_horizon,
                    "batch_size": self.data.batch_size, "latent_dim": self.model.latent_dim,
                    "hidden_dim": self.dynamics.hidden_dim, "max_steps": self.training.max_steps,
                    "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                    "validation_every_steps": self.validation.every_steps}
        bad = [name for name, value in positive.items() if value <= 0]
        if bad:
            raise ValueError(f"fields must be positive: {', '.join(bad)}")
        if not self.data.allowed_horizons or min(self.data.allowed_horizons) <= 0:
            raise ValueError("data.allowed_horizons must be nonempty and positive")
        if self.data.prediction_horizon < max(self.data.allowed_horizons):
            raise ValueError("prediction_horizon must cover every allowed_horizon")
        if self.validation.drop_last:
            raise ValueError("validation.drop_last must be false")
        if not self.validation.split.startswith("val_"):
            raise ValueError("validation.split must name a held-out validation split")
        if not (0 <= self.ema.base_momentum <= 1 and 0 <= self.ema.final_momentum <= 1):
            raise ValueError("EMA momentum must be in [0,1]")
        if "target_encoder" in self.optimizer.parameter_groups:
            raise ValueError("target_encoder must not appear in optimizer.parameter_groups")
        if self.dynamics.kind == "mlp_action_agnostic" and self.dynamics.action_embedding_dim != 0:
            raise ValueError("action-agnostic dynamics require action_embedding_dim=0")
        if self.dynamics.kind == "transformer" and self.dynamics.model_width % self.dynamics.num_heads:
            raise ValueError("Transformer model_width must be divisible by num_heads")
        if self.dynamics.kind == "transformer" and self.data.prediction_horizon > self.dynamics.max_horizon:
            raise ValueError("prediction horizon exceeds Transformer max_horizon")
        if self.training.rollout_mode == "teacher_forced" and "teacher_forced" not in self.experiment.tags:
            raise ValueError("teacher forcing requires an explicit teacher_forced experiment tag")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


GROUPS = {item.name: item.type for item in fields(ExperimentConfig)}


def _construct(cls: type[Any], raw: dict[str, Any], path: str) -> Any:
    if not isinstance(raw, dict):
        raise TypeError(f"{path} must be an object")
    hints = get_type_hints(cls)
    known = {item.name for item in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    values: dict[str, Any] = {}
    for name, value in raw.items():
        annotation = hints[name]
        if isinstance(annotation, type) and is_dataclass(annotation):
            values[name] = _construct(annotation, value, f"{path}.{name}")
        elif get_origin(annotation) is tuple:
            if not isinstance(value, (list, tuple)):
                raise TypeError(f"{path}.{name} must be an array")
            values[name] = tuple(value)
        else:
            if not _matches_type(value, annotation):
                raise TypeError(f"{path}.{name} has invalid type: {type(value).__name__}")
            values[name] = value
    try:
        return cls(**values)
    except TypeError as error:
        raise TypeError(f"invalid {path}: {error}") from error


def _matches_type(value: Any, annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Literal:
        return value in get_args(annotation)
    if origin in (Union, UnionType):
        return any(_matches_type(value, item) for item in get_args(annotation))
    if annotation is Any:
        return True
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation in (int, str, bool):
        return isinstance(value, annotation)
    return True


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return _construct(ExperimentConfig, raw, "config")


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    resolved = json.loads(json.dumps(raw))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be path=value: {item}")
        path, encoded = item.split("=", 1); keys = path.split(".")
        target = resolved
        for key in keys[:-1]:
            if key not in target or not isinstance(target[key], dict):
                raise ValueError(f"unknown override path: {path}")
            target = target[key]
        if keys[-1] not in target:
            raise ValueError(f"unknown override path: {path}")
        target[keys[-1]] = json.loads(encoded)
    return resolved


def resolve_config_layers(base: dict[str, Any], model: dict[str, Any] | None = None,
                          experiment: dict[str, Any] | None = None,
                          overrides: list[str] | None = None) -> ExperimentConfig:
    """Resolve precedence: base < model < experiment < CLI overrides."""
    def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        result = json.loads(json.dumps(left))
        for key, value in right.items():
            result[key] = merge(result[key], value) if key in result and isinstance(result[key], dict) and isinstance(value, dict) else value
        return result
    raw = merge(base, model or {}); raw = merge(raw, experiment or {}); raw = apply_overrides(raw, overrides or [])
    return _construct(ExperimentConfig, raw, "config")
