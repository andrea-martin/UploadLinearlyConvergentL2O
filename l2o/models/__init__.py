"""Learned augmentation models with explicit recurrent state."""

from .envelopes import ConstantPositiveEnvelope, PolynomialExponentialEnvelope
from .coordinatewise_lstm import (
    CoordinatewiseLSTMOptimizer,
    CoordinatewiseLSTMState,
    preprocess_log_sign_gradient,
)
from .recurrent_update import (
    BatchedLSTMState,
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
    StatelessBatchedLSTM,
    build_optimizer_features,
)

__all__ = [
    "BatchedLSTMState",
    "ConstantPositiveEnvelope",
    "ConstantRecurrentAugmentation",
    "CoordinatewiseLSTMOptimizer",
    "CoordinatewiseLSTMState",
    "OptimizerFeatureScales",
    "PolynomialExponentialEnvelope",
    "RecurrentAugmentation",
    "StatelessBatchedLSTM",
    "build_optimizer_features",
    "preprocess_log_sign_gradient",
]
