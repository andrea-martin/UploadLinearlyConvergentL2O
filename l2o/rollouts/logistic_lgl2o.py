"""Deterministic Loss-Guarded L2O for batched logistic objectives.

This implements Algorithm 1 of Prémont-Schwarz, Vítků, and Feyereisl
(ICML 2022): at every iteration, compare a black-box learned proposal with a
gradient-descent proposal and accept the point with lower objective value.
The learned proposal is intentionally injected as a callable so the guard is
independent of the learned optimizer architecture, as in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch

from l2o.tasks import BatchedLogisticTask


LearnedProposal = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, Any, int],
    tuple[torch.Tensor, Any],
]


@dataclass(frozen=True)
class LogisticLGL2ORolloutResult:
    """Full deterministic loss-guarded trajectory and guard decisions."""

    final_parameters: torch.Tensor
    final_state: Any
    objective_history: torch.Tensor
    gradient_norm_history: torch.Tensor
    learned_candidate_objective_history: torch.Tensor
    fallback_objective_history: torch.Tensor
    learned_selected_history: torch.Tensor

    @property
    def learned_selection_fraction(self) -> torch.Tensor:
        return self.learned_selected_history.to(
            dtype=self.objective_history.dtype
        ).mean()


def rollout_logistic_lgl2o(
    batch: BatchedLogisticTask,
    *,
    horizon: int,
    smoothness: float,
    learned_proposal: LearnedProposal,
    initial_state: Any = None,
    fallback_step_fraction: float = 1.0,
) -> LogisticLGL2ORolloutResult:
    r"""Run deterministic LGL2O with gradient descent as the safeguard.

    The fallback step is

    ``z_k = x_k - (fallback_step_fraction / smoothness) * grad f(x_k)``.

    Values in ``(0, 2)`` preserve the standard smooth-gradient descent
    decrease.  The default is the conventional ``1 / L`` step.  A strict
    objective comparison matches Algorithm 1: ties select the fallback.

    ``learned_proposal`` receives ``(x_k, f(x_k), grad f(x_k), state, k)`` and
    returns ``(y_k, next_state)``.  It is called exactly once per iteration.
    Its state transition is retained whether or not its proposed point is
    accepted, which treats the learned optimizer as a stateful black box that
    observes every accepted iterate.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if not math.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("smoothness must be finite and positive.")
    if smoothness < batch.l2_regularization:
        raise ValueError("smoothness cannot be below strong convexity.")
    if (
        not math.isfinite(fallback_step_fraction)
        or not 0 < fallback_step_fraction < 2
    ):
        raise ValueError("fallback_step_fraction must lie strictly in (0, 2).")

    step_size = batch.features.new_tensor(fallback_step_fraction / smoothness)
    current = batch.initial_parameters()
    state = initial_state
    initial_objective, initial_gradient = batch.objective_and_gradient(current)
    objectives = [initial_objective]
    gradient_norms = [
        torch.linalg.vector_norm(initial_gradient, dim=(1, 2))
    ]
    learned_candidate_objectives = []
    fallback_objectives = []
    learned_selected = []

    current_objective = initial_objective
    current_gradient = initial_gradient
    for iteration in range(horizon):
        candidate, state = learned_proposal(
            current,
            current_objective,
            current_gradient,
            state,
            iteration,
        )
        if candidate.shape != current.shape:
            raise ValueError(
                "The learned proposal must have shape "
                f"{tuple(current.shape)}, got {tuple(candidate.shape)}."
            )
        if candidate.device != current.device or candidate.dtype != current.dtype:
            raise ValueError(
                "The learned proposal must match the task device and dtype."
            )
        if not torch.isfinite(candidate).all():
            raise ValueError("The learned proposal must be finite.")

        fallback = current - step_size * current_gradient
        candidate_objective = batch.objective(candidate)
        fallback_objective = batch.objective(fallback)
        select_learned = candidate_objective < fallback_objective
        current = torch.where(
            select_learned[:, None, None], candidate, fallback
        )
        accepted_objective = torch.where(
            select_learned, candidate_objective, fallback_objective
        )
        accepted_gradient = batch.gradient(current)
        current_objective = accepted_objective
        current_gradient = accepted_gradient

        objectives.append(accepted_objective)
        gradient_norms.append(
            torch.linalg.vector_norm(accepted_gradient, dim=(1, 2))
        )
        learned_candidate_objectives.append(candidate_objective)
        fallback_objectives.append(fallback_objective)
        learned_selected.append(select_learned)

    return LogisticLGL2ORolloutResult(
        final_parameters=current,
        final_state=state,
        objective_history=torch.stack(objectives),
        gradient_norm_history=torch.stack(gradient_norms),
        learned_candidate_objective_history=torch.stack(
            learned_candidate_objectives
        ),
        fallback_objective_history=torch.stack(fallback_objectives),
        learned_selected_history=torch.stack(learned_selected),
    )
