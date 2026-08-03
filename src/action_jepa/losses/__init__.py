"""JEPA prediction and representation regularization losses."""

from .diagnostics import collapse_diagnostics
from .prediction import PredictionLossOutput, masked_prediction_loss
from .vicreg import VICRegOutput, vicreg_regularization

__all__ = ["collapse_diagnostics", "PredictionLossOutput", "masked_prediction_loss",
           "VICRegOutput", "vicreg_regularization"]
