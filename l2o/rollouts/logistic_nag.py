"""Differentiable NAG with a decaying learned logistic-regression update."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
    build_optimizer_features,
)
from l2o.tasks import BatchedLogisticTask

from .recording import RecordingMode


@dataclass(frozen=True)
class LogisticNAGRolloutResult:
    meta_loss: torch.Tensor
    final_parameters: torch.Tensor
    terminal_objective: torch.Tensor | None
    terminal_gradient_norm: torch.Tensor | None
    mean_augmentation_norm: torch.Tensor | None
    max_augmentation_norm: torch.Tensor | None
    objective_history: torch.Tensor | None
    gradient_norm_history: torch.Tensor | None
    augmentation_norm_history: torch.Tensor | None
    envelope_history: torch.Tensor | None


def logistic_nag_rollout_metrics(
    result: LogisticNAGRolloutResult,
) -> dict[str, torch.Tensor]:
    values = (
        result.terminal_objective,
        result.terminal_gradient_norm,
        result.mean_augmentation_norm,
        result.max_augmentation_norm,
    )
    if any(value is None for value in values):
        raise ValueError("Metrics require summary or full recording.")
    return {
        "meta_loss": result.meta_loss,
        "terminal_objective": result.terminal_objective,
        "terminal_gradient_norm": result.terminal_gradient_norm,
        "mean_augmentation_norm": result.mean_augmentation_norm,
        "max_augmentation_norm": result.max_augmentation_norm,
    }


def rollout_logistic_augmented_nag(
    batch: BatchedLogisticTask,
    *,
    horizon: int,
    smoothness: float,
    model: RecurrentAugmentation | ConstantRecurrentAugmentation | None = None,
    normalize_features: bool = True,
    feature_scales: OptimizerFeatureScales | None = None,
    recording: RecordingMode | str = RecordingMode.FULL,
    optimal_objectives: torch.Tensor | None = None,
    terminal_gap_weight: float = 0.0,
    loss_start_iteration: int = 1,
    record_gradient_history: bool = True,
) -> LogisticNAGRolloutResult:
    """Run textbook strongly-convex NAG plus a vanishing perturbation.

    Supplying per-task ``optimal_objectives`` changes the meta-loss from mean
    relative objective to mean normalized objective gap. A nonnegative
    ``terminal_gap_weight`` additionally penalizes the normalized terminal gap.
    Defaults preserve the original training objective exactly.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if not 1 <= loss_start_iteration <= horizon:
        raise ValueError("loss_start_iteration must lie between 1 and horizon.")
    if smoothness < batch.l2_regularization:
        raise ValueError("smoothness cannot be below strong convexity.")
    if not math.isfinite(terminal_gap_weight) or terminal_gap_weight < 0:
        raise ValueError("terminal_gap_weight must be finite and nonnegative.")
    if optimal_objectives is None and terminal_gap_weight != 0:
        raise ValueError("A terminal gap penalty requires optimal objectives.")
    if model is not None:
        expected_input = 2 * batch.dimension + 1
        if model.direction_network.input_size != expected_input:
            raise ValueError(f"Model input size must be {expected_input}.")
        if model.direction_network.output_size != batch.dimension:
            raise ValueError(f"Model output size must be {batch.dimension}.")
    recording_mode = RecordingMode.parse(recording)
    keep_summary = recording_mode is not RecordingMode.NONE
    keep_full = recording_mode is RecordingMode.FULL
    step = batch.features.new_tensor(1.0 / smoothness)
    root_l = batch.features.new_tensor(smoothness).sqrt()
    root_mu = batch.features.new_tensor(batch.l2_regularization).sqrt()
    momentum = (root_l - root_mu) / (root_l + root_mu)

    current = batch.initial_parameters()
    previous = current.clone()
    initial_objective = batch.objective(current).detach()
    if optimal_objectives is not None:
        if optimal_objectives.shape != (batch.batch_size,):
            raise ValueError("optimal_objectives must contain one value per task.")
        if (
            optimal_objectives.device != batch.features.device
            or optimal_objectives.dtype != batch.features.dtype
        ):
            raise ValueError("optimal_objectives and batch must share device and dtype.")
        if not torch.isfinite(optimal_objectives).all():
            raise ValueError("optimal_objectives must be finite.")
        optimal_objectives = optimal_objectives.detach()
        initial_gap = initial_objective - optimal_objectives
        if torch.any(initial_gap <= 0):
            raise ValueError("Every optimal objective must be below its initial value.")
    else:
        initial_gap = None
    objective_history = [initial_objective] if keep_full else None
    gradient_norm_history = (
        [torch.linalg.vector_norm(batch.gradient(current), dim=(1, 2))]
        if keep_full and record_gradient_history
        else None
    )
    augmentation_norm_history = [] if keep_full else None
    envelope_history = [] if keep_full else None
    relative_objective_sum = current.new_zeros(())
    augmentation_norm_sum = current.new_zeros(())
    max_augmentation_norm = current.new_zeros(())
    state = (
        model.initial_state(batch.batch_size, reference=current)
        if model is not None
        else None
    )

    for iteration in range(horizon):
        extrapolated = current + momentum * (current - previous)
        objective_at_extrapolated, gradient = batch.objective_and_gradient(
            extrapolated
        )
        baseline_next = extrapolated - step * gradient
        if model is None:
            augmentation = torch.zeros_like(current)
            envelope = current.new_zeros(())
        else:
            features = build_optimizer_features(
                extrapolated,
                objective_at_extrapolated,
                gradient,
                normalize=normalize_features,
                feature_scales=feature_scales,
            )
            flat_augmentation, state = model(features, state, iteration)
            augmentation = flat_augmentation.unsqueeze(-1)
            envelope = model.envelope(iteration, reference=current)
        previous, current = current, baseline_next + augmentation
        objective = batch.objective(current)
        if optimal_objectives is None:
            meta_contribution = objective / initial_objective
        else:
            meta_contribution = (objective - optimal_objectives) / initial_gap
        if iteration + 1 >= loss_start_iteration:
            relative_objective_sum = relative_objective_sum + meta_contribution.sum()
        augmentation_norm = augmentation.squeeze(-1).abs().amax(dim=1)
        if keep_summary:
            augmentation_norm_sum = augmentation_norm_sum + augmentation_norm.sum()
            max_augmentation_norm = torch.maximum(
                max_augmentation_norm, augmentation_norm.max()
            )
        if keep_full:
            objective_history.append(objective)
            if gradient_norm_history is not None:
                gradient_norm_history.append(
                    torch.linalg.vector_norm(batch.gradient(current), dim=(1, 2))
                )
            augmentation_norm_history.append(augmentation_norm)
            envelope_history.append(envelope.expand(batch.batch_size))

    terminal_objective = batch.objective(current)
    terminal_gradient_norm = torch.linalg.vector_norm(
        batch.gradient(current), dim=(1, 2)
    )
    loss_iterations = horizon - loss_start_iteration + 1
    meta_loss = relative_objective_sum / (loss_iterations * batch.batch_size)
    if optimal_objectives is not None and terminal_gap_weight > 0:
        terminal_normalized_gap = (
            terminal_objective - optimal_objectives
        ) / initial_gap
        meta_loss = meta_loss + terminal_gap_weight * terminal_normalized_gap.mean()
    return LogisticNAGRolloutResult(
        meta_loss=meta_loss,
        final_parameters=current,
        terminal_objective=terminal_objective.mean() if keep_summary else None,
        terminal_gradient_norm=(
            terminal_gradient_norm.mean() if keep_summary else None
        ),
        mean_augmentation_norm=(
            augmentation_norm_sum / (horizon * batch.batch_size)
            if keep_summary
            else None
        ),
        max_augmentation_norm=max_augmentation_norm if keep_summary else None,
        objective_history=(
            torch.stack(objective_history) if keep_full else None
        ),
        gradient_norm_history=(
            torch.stack(gradient_norm_history)
            if gradient_norm_history is not None
            else None
        ),
        augmentation_norm_history=(
            torch.stack(augmentation_norm_history) if keep_full else None
        ),
        envelope_history=(
            torch.stack(envelope_history) if keep_full else None
        ),
    )
