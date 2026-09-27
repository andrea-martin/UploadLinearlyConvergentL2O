"""Differentiable optimizer rollouts."""

from .nag import (
    NAGRolloutResult,
    nag_parameters,
    nag_rollout_metrics,
    rollout_augmented_nag,
)
from .logistic_regression import LogisticRolloutResult, rollout_logistic_first_order
from .logistic_nag import (
    LogisticNAGRolloutResult,
    logistic_nag_rollout_metrics,
    rollout_logistic_augmented_nag,
)
from .logistic_lgl2o import (
    LogisticLGL2ORolloutResult,
    rollout_logistic_lgl2o,
)
from .logistic_learned_optimizer import (
    LogisticLearnedOptimizerResult,
    logistic_learned_optimizer_metrics,
    rollout_logistic_learned_optimizer,
)
from .mpc import (
    FISTARolloutResult,
    MPCRolloutResult,
    PreconditionedPGDRolloutResult,
    diagonal_preconditioned_step,
    mpc_rollout_metrics,
    rollout_augmented_pgd,
    rollout_diagonally_preconditioned_pgd,
    rollout_fista,
)
from .mpc_augmented_fista import rollout_augmented_fista
from .mpc_lgl2o import MPCLGL2ORolloutResult, rollout_mpc_lgl2o
from .recording import RecordingMode

__all__ = [
    "NAGRolloutResult",
    "nag_parameters",
    "nag_rollout_metrics",
    "rollout_augmented_nag",
    "LogisticRolloutResult",
    "rollout_logistic_first_order",
    "LogisticNAGRolloutResult",
    "logistic_nag_rollout_metrics",
    "rollout_logistic_augmented_nag",
    "LogisticLGL2ORolloutResult",
    "rollout_logistic_lgl2o",
    "LogisticLearnedOptimizerResult",
    "logistic_learned_optimizer_metrics",
    "rollout_logistic_learned_optimizer",
    "MPCRolloutResult",
    "FISTARolloutResult",
    "PreconditionedPGDRolloutResult",
    "diagonal_preconditioned_step",
    "mpc_rollout_metrics",
    "rollout_augmented_pgd",
    "rollout_diagonally_preconditioned_pgd",
    "rollout_fista",
    "rollout_augmented_fista",
    "MPCLGL2ORolloutResult",
    "rollout_mpc_lgl2o",
    "RecordingMode",
]
