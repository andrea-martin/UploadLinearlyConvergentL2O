"""Minimal, differentiable rollout of NAG with a learned augmentation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from l2o.models import RecurrentAugmentation, build_optimizer_features
from l2o.tasks import LinearSystemBatch
from .recording import RecordingMode


@dataclass(frozen=True)
class NAGRolloutResult:
    """Full histories from a batch of NAG trajectories."""

    meta_loss: torch.Tensor
    final_iterate: torch.Tensor
    terminal_objective: torch.Tensor | None
    terminal_residual_norm: torch.Tensor | None
    terminal_gradient_norm: torch.Tensor | None
    mean_augmentation_norm: torch.Tensor | None
    max_augmentation_norm: torch.Tensor | None
    iterate_history: torch.Tensor | None
    objective_history: torch.Tensor | None
    residual_norm_history: torch.Tensor | None
    gradient_norm_history: torch.Tensor | None
    augmentation_norm_history: torch.Tensor | None
    envelope_history: torch.Tensor | None


def nag_rollout_metrics(
    result: NAGRolloutResult,
) -> dict[str, torch.Tensor]:
    """Detach-free scalar summaries; the trainer handles detachment."""

    summaries = (
        result.terminal_objective,
        result.terminal_residual_norm,
        result.terminal_gradient_norm,
        result.mean_augmentation_norm,
        result.max_augmentation_norm,
    )
    if any(value is None for value in summaries):
        raise ValueError(
            "NAG metrics require recording='summary' or recording='full'."
        )
    return {
        "meta_loss": result.meta_loss,
        "terminal_objective": result.terminal_objective,
        "terminal_residual_norm": result.terminal_residual_norm,
        "terminal_gradient_norm": result.terminal_gradient_norm,
        "mean_augmentation_norm": result.mean_augmentation_norm,
        "max_augmentation_norm": result.max_augmentation_norm,
    }


def nag_parameters(
    batch: LinearSystemBatch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the robust quadratic NAG step size and momentum per task."""

    strong_convexity, smoothness, condition_number = batch.spectral_parameters()
    root = torch.sqrt(3.0 * condition_number + 1.0)
    step_size = 4.0 / (3.0 * smoothness + strong_convexity)
    momentum = (root - 2.0) / (root + 2.0)
    return step_size, momentum


def rollout_augmented_nag(
    batch: LinearSystemBatch,
    *,
    horizon: int,
    model: RecurrentAugmentation | None = None,
    normalize_features: bool = True,
    recording: RecordingMode | str = RecordingMode.FULL,
) -> NAGRolloutResult:
    """Roll out baseline or augmented NAG on ``f(x)=||Ax-b||^2``.

    Model features are evaluated at NAG's extrapolated point ``y_t``, matching
    the point at which the baseline gradient is evaluated. Passing ``None`` as
    the model produces the exact baseline recursion.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    recording_mode = RecordingMode.parse(recording)
    keep_summary = recording_mode is not RecordingMode.NONE
    keep_full = recording_mode is RecordingMode.FULL
    if model is not None:
        expected_input = 2 * batch.dimension + 1
        direction_network = model.direction_network
        if direction_network.input_size != expected_input:
            raise ValueError(
                f"Model input size must be {expected_input}, "
                f"got {direction_network.input_size}."
            )
        if direction_network.output_size != batch.dimension:
            raise ValueError(
                f"Model output size must be {batch.dimension}, "
                f"got {direction_network.output_size}."
            )

    step_size, momentum = nag_parameters(batch)
    step_size = step_size[:, None, None]
    momentum = momentum[:, None, None]
    current = batch.initial_point_column
    previous = current.clone()

    iterate_history = [current] if keep_full else None
    objective_history = [batch.objective(current)] if keep_full else None
    residual_norm_history = (
        [torch.linalg.vector_norm(batch.residual(current), dim=(-2, -1))]
        if keep_full
        else None
    )
    gradient_norm_history = (
        [torch.linalg.vector_norm(batch.gradient(current), dim=(-2, -1))]
        if keep_full
        else None
    )
    augmentation_norm_history = [] if keep_full else None
    envelope_history = [] if keep_full else None
    objective_sum = current.new_zeros(())
    augmentation_norm_sum = current.new_zeros(())
    max_augmentation_norm = current.new_zeros(())

    state = (
        model.initial_state(batch.batch_size, reference=current)
        if model is not None
        else None
    )

    for iteration in range(horizon):
        extrapolated = current + momentum * (current - previous)
        gradient = batch.gradient(extrapolated)
        baseline_next = extrapolated - step_size * gradient

        if model is None:
            augmentation = torch.zeros_like(current)
            envelope = current.new_zeros(())
        else:
            objective_at_extrapolated = batch.objective(extrapolated)
            features = build_optimizer_features(
                extrapolated,
                objective_at_extrapolated,
                gradient,
                normalize=normalize_features,
            )
            flat_augmentation, state = model(
                features, state, iteration=iteration
            )
            augmentation = flat_augmentation.unsqueeze(-1)
            envelope = model.envelope(iteration, reference=current)

        next_iterate = baseline_next + augmentation
        previous, current = current, next_iterate

        current_objective = batch.objective(current)
        objective_sum = objective_sum + current_objective.sum()
        augmentation_norm = augmentation.squeeze(-1).abs().amax(dim=1)
        if keep_summary:
            augmentation_norm_sum = augmentation_norm_sum + augmentation_norm.sum()
            max_augmentation_norm = torch.maximum(
                max_augmentation_norm, augmentation_norm.max()
            )
        if keep_full:
            iterate_history.append(current)
            objective_history.append(current_objective)
            residual_norm_history.append(
                torch.linalg.vector_norm(batch.residual(current), dim=(-2, -1))
            )
            gradient_norm_history.append(
                torch.linalg.vector_norm(batch.gradient(current), dim=(-2, -1))
            )
            augmentation_norm_history.append(augmentation_norm)
            envelope_history.append(envelope.expand(batch.batch_size))

    terminal_objective_per_task = batch.objective(current)
    terminal_residual_per_task = torch.linalg.vector_norm(
        batch.residual(current), dim=(-2, -1)
    )
    terminal_gradient_per_task = torch.linalg.vector_norm(
        batch.gradient(current), dim=(-2, -1)
    )
    return NAGRolloutResult(
        meta_loss=objective_sum / (horizon * batch.batch_size),
        final_iterate=current,
        terminal_objective=(
            terminal_objective_per_task.mean() if keep_summary else None
        ),
        terminal_residual_norm=(
            terminal_residual_per_task.mean() if keep_summary else None
        ),
        terminal_gradient_norm=(
            terminal_gradient_per_task.mean() if keep_summary else None
        ),
        mean_augmentation_norm=(
            augmentation_norm_sum / (horizon * batch.batch_size)
            if keep_summary
            else None
        ),
        max_augmentation_norm=(
            max_augmentation_norm if keep_summary else None
        ),
        iterate_history=(
            torch.stack(iterate_history, dim=0) if keep_full else None
        ),
        objective_history=(
            torch.stack(objective_history, dim=0) if keep_full else None
        ),
        residual_norm_history=(
            torch.stack(residual_norm_history, dim=0) if keep_full else None
        ),
        gradient_norm_history=(
            torch.stack(gradient_norm_history, dim=0) if keep_full else None
        ),
        augmentation_norm_history=(
            torch.stack(augmentation_norm_history, dim=0)
            if keep_full
            else None
        ),
        envelope_history=(
            torch.stack(envelope_history, dim=0) if keep_full else None
        ),
    )
