"""Unprotected coordinatewise learned-optimizer rollout for logistic tasks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from l2o.models import CoordinatewiseLSTMOptimizer
from l2o.tasks import BatchedLogisticTask

from .recording import RecordingMode


@dataclass(frozen=True)
class LogisticLearnedOptimizerResult:
    meta_loss: torch.Tensor
    final_parameters: torch.Tensor
    terminal_objective: torch.Tensor | None
    terminal_gradient_norm: torch.Tensor | None
    mean_update_norm: torch.Tensor | None
    max_update_norm: torch.Tensor | None
    objective_history: torch.Tensor | None
    gradient_norm_history: torch.Tensor | None
    update_norm_history: torch.Tensor | None


def logistic_learned_optimizer_metrics(
    result: LogisticLearnedOptimizerResult,
) -> dict[str, torch.Tensor]:
    values = (
        result.terminal_objective,
        result.terminal_gradient_norm,
        result.mean_update_norm,
        result.max_update_norm,
    )
    if any(value is None for value in values):
        raise ValueError("Metrics require summary or full recording.")
    return {
        "meta_loss": result.meta_loss,
        "terminal_objective": result.terminal_objective,
        "terminal_gradient_norm": result.terminal_gradient_norm,
        "mean_update_norm": result.mean_update_norm,
        "max_update_norm": result.max_update_norm,
    }


def rollout_logistic_learned_optimizer(
    batch: BatchedLogisticTask,
    *,
    horizon: int,
    model: CoordinatewiseLSTMOptimizer,
    recording: RecordingMode | str = RecordingMode.FULL,
    optimal_objectives: torch.Tensor | None = None,
    terminal_gap_weight: float = 0.0,
    loss_start_iteration: int = 1,
) -> LogisticLearnedOptimizerResult:
    """Run the black-box L2O without a guard, as used for meta-training."""

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if not 1 <= loss_start_iteration <= horizon:
        raise ValueError("loss_start_iteration must lie between 1 and horizon.")
    if not math.isfinite(terminal_gap_weight) or terminal_gap_weight < 0:
        raise ValueError("terminal_gap_weight must be finite and nonnegative.")
    if optimal_objectives is None and terminal_gap_weight != 0:
        raise ValueError("A terminal gap penalty requires optimal objectives.")
    recording_mode = RecordingMode.parse(recording)
    keep_summary = recording_mode is not RecordingMode.NONE
    keep_full = recording_mode is RecordingMode.FULL

    current = batch.initial_parameters()
    state = model.initial_state(
        batch.batch_size, batch.dimension, reference=current
    )
    initial_objective = batch.objective(current).detach()
    if optimal_objectives is not None:
        if optimal_objectives.shape != (batch.batch_size,):
            raise ValueError("optimal_objectives must contain one value per task.")
        if (
            optimal_objectives.device != current.device
            or optimal_objectives.dtype != current.dtype
            or not torch.isfinite(optimal_objectives).all()
        ):
            raise ValueError("optimal_objectives must be finite and match the batch.")
        optimal_objectives = optimal_objectives.detach()
        initial_gap = initial_objective - optimal_objectives
        if torch.any(initial_gap <= 0):
            raise ValueError("Every optimum must be below its initial objective.")
    else:
        initial_gap = None

    objective_history = [initial_objective] if keep_full else None
    gradient_norm_history = (
        [torch.linalg.vector_norm(batch.gradient(current), dim=(1, 2))]
        if keep_full
        else None
    )
    update_norm_history = [] if keep_full else None
    loss_sum = current.new_zeros(())
    update_norm_sum = current.new_zeros(())
    max_update_norm = current.new_zeros(())

    for iteration in range(horizon):
        gradient = batch.gradient(current)
        update, state = model(gradient, state)
        current = current + update
        objective = batch.objective(current)
        contribution = (
            objective / initial_objective
            if optimal_objectives is None
            else (objective - optimal_objectives) / initial_gap
        )
        if iteration + 1 >= loss_start_iteration:
            loss_sum = loss_sum + contribution.sum()
        update_norm = update.squeeze(-1).abs().amax(dim=1)
        if keep_summary:
            update_norm_sum = update_norm_sum + update_norm.sum()
            max_update_norm = torch.maximum(max_update_norm, update_norm.max())
        if keep_full:
            objective_history.append(objective)
            gradient_norm_history.append(
                torch.linalg.vector_norm(batch.gradient(current), dim=(1, 2))
            )
            update_norm_history.append(update_norm)

    terminal_objective, terminal_gradient = batch.objective_and_gradient(current)
    loss_iterations = horizon - loss_start_iteration + 1
    meta_loss = loss_sum / (loss_iterations * batch.batch_size)
    if optimal_objectives is not None and terminal_gap_weight > 0:
        meta_loss = meta_loss + terminal_gap_weight * (
            (terminal_objective - optimal_objectives) / initial_gap
        ).mean()
    return LogisticLearnedOptimizerResult(
        meta_loss=meta_loss,
        final_parameters=current,
        terminal_objective=terminal_objective.mean() if keep_summary else None,
        terminal_gradient_norm=(
            torch.linalg.vector_norm(terminal_gradient, dim=(1, 2)).mean()
            if keep_summary
            else None
        ),
        mean_update_norm=(
            update_norm_sum / (horizon * batch.batch_size)
            if keep_summary
            else None
        ),
        max_update_norm=max_update_norm if keep_summary else None,
        objective_history=(
            torch.stack(objective_history) if keep_full else None
        ),
        gradient_norm_history=(
            torch.stack(gradient_norm_history) if keep_full else None
        ),
        update_norm_history=(
            torch.stack(update_norm_history) if keep_full else None
        ),
    )
