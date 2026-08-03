"""Unified prediction and generalization evaluation."""

from .causality import future_observation_invariant
from .rollout import evaluate_rollout
from .schema import RESULT_SCHEMA_VERSION, ResultRow, validate_result
from .metrics import horizon_metrics
from .action_sensitivity import action_sensitivity
from .aggregation import aggregate_results, write_aggregation
from .full_split import WeightedMetricAccumulator, evaluate_full_split

__all__ = ["future_observation_invariant", "evaluate_rollout", "RESULT_SCHEMA_VERSION",
           "ResultRow", "validate_result", "horizon_metrics", "action_sensitivity",
           "aggregate_results", "write_aggregation", "WeightedMetricAccumulator", "evaluate_full_split"]
