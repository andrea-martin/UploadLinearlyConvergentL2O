"""Differentiable projected-gradient rollouts for condensed MPC QPs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
    build_optimizer_features,
)
from l2o.tasks import MPCBatch
from .recording import RecordingMode


@dataclass(frozen=True)
class MPCRolloutResult:
    meta_loss: torch.Tensor
    final_control: torch.Tensor
    terminal_objective: torch.Tensor | None
    terminal_normalized_objective_gap: torch.Tensor | None
    terminal_projected_gradient_residual: torch.Tensor | None
    mean_augmentation_norm: torch.Tensor | None
    max_augmentation_norm: torch.Tensor | None
    maximum_constraint_violation: torch.Tensor | None
    maximum_envelope_violation: torch.Tensor | None
    control_history: torch.Tensor | None
    objective_history: torch.Tensor | None
    gradient_norm_history: torch.Tensor | None
    projected_gradient_residual_history: torch.Tensor | None
    augmentation_norm_history: torch.Tensor | None
    envelope_history: torch.Tensor | None
    maximum_violation_history: torch.Tensor | None
    terminal_regression_penalty: torch.Tensor | None = None


@dataclass(frozen=True)
class FISTARolloutResult:
    """Recorded iterates from accelerated projected gradient (FISTA)."""

    final_control: torch.Tensor
    control_history: torch.Tensor
    objective_history: torch.Tensor
    projected_gradient_residual_history: torch.Tensor
    maximum_violation_history: torch.Tensor


@dataclass(frozen=True)
class PreconditionedPGDRolloutResult:
    """Recorded iterates from diagonally preconditioned projected gradient."""

    final_control: torch.Tensor
    control_history: torch.Tensor
    objective_history: torch.Tensor
    projected_gradient_residual_history: torch.Tensor
    maximum_violation_history: torch.Tensor


def diagonal_preconditioned_step(problem) -> torch.Tensor:
    """Return a convergence-safe diagonal step for the condensed Hessian.

    With ``D = diag(H)^{-1}``, the update is
    ``u+ = project(u - D grad f(u) / L_D)``, where ``L_D`` is the largest
    eigenvalue of ``D^(1/2) H D^(1/2)``. This conservative step is monotone
    for the scaled quadratic. Box projection is unchanged under this diagonal
    metric.
    """

    hessian = problem.condensed_hessian
    diagonal = torch.diagonal(hessian)
    if torch.any(diagonal <= 0) or not torch.isfinite(diagonal).all():
        raise ValueError("The condensed Hessian must have a positive diagonal.")
    inverse_sqrt = diagonal.rsqrt()
    scaled_hessian = (
        inverse_sqrt[:, None] * hessian * inverse_sqrt[None, :]
    )
    scaled_smoothness = torch.linalg.eigvalsh(scaled_hessian).max()
    return diagonal.reciprocal() / scaled_smoothness


def rollout_diagonally_preconditioned_pgd(
    batch: MPCBatch,
    *,
    horizon: int,
    initial_control: torch.Tensor | None = None,
) -> PreconditionedPGDRolloutResult:
    """Run projected gradient with an offline diagonal Hessian scaling."""

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    step = diagonal_preconditioned_step(batch.problem)[None, :, None]
    current = (
        batch.initial_control()
        if initial_control is None
        else batch.project(initial_control)
    )
    residual_step = 1.0 / batch.problem.smoothness
    control_history = [current]
    objective_history = [batch.objective(current)]
    projected_gradient_residual_history = [
        torch.linalg.vector_norm(
            current
            - batch.project(
                current - residual_step * batch.gradient(current)
            ),
            dim=(-2, -1),
        )
    ]
    maximum_violation_history = [batch.maximum_violation(current)]
    for _ in range(horizon):
        current = batch.project(current - step * batch.gradient(current))
        control_history.append(current)
        objective_history.append(batch.objective(current))
        projected_gradient_residual_history.append(
            torch.linalg.vector_norm(
                current
                - batch.project(
                    current - residual_step * batch.gradient(current)
                ),
                dim=(-2, -1),
            )
        )
        maximum_violation_history.append(batch.maximum_violation(current))
    return PreconditionedPGDRolloutResult(
        final_control=current,
        control_history=torch.stack(control_history),
        objective_history=torch.stack(objective_history),
        projected_gradient_residual_history=torch.stack(
            projected_gradient_residual_history
        ),
        maximum_violation_history=torch.stack(maximum_violation_history),
    )


def rollout_fista(
    batch: MPCBatch,
    *,
    horizon: int,
    step_size: float | torch.Tensor | None = None,
    initial_control: torch.Tensor | None = None,
) -> FISTARolloutResult:
    """Run standard FISTA on the smooth QP plus feasible-set indicator.

    For box-constrained MPC, the proximal operator of the indicator is exactly
    ``batch.project``. Objective and feasibility histories are recorded at the
    projected (feasible) iterates, not at the extrapolated search points.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if step_size is None:
        step = 1.0 / batch.problem.smoothness
    else:
        step = torch.as_tensor(
            step_size,
            device=batch.initial_state.device,
            dtype=batch.initial_state.dtype,
        )
        if step.numel() != 1 or step <= 0:
            raise ValueError("step_size must be a positive scalar.")

    current = (
        batch.initial_control()
        if initial_control is None
        else batch.project(initial_control)
    )
    extrapolated = current
    momentum_scale = current.new_ones(())
    control_history = [current]
    objective_history = [batch.objective(current)]
    projected_gradient_residual_history = [
        torch.linalg.vector_norm(
            current - batch.project(current - step * batch.gradient(current)),
            dim=(-2, -1),
        )
    ]
    maximum_violation_history = [batch.maximum_violation(current)]

    for _ in range(horizon):
        next_control = batch.project(
            extrapolated - step * batch.gradient(extrapolated)
        )
        next_momentum_scale = 0.5 * (
            1.0 + torch.sqrt(1.0 + 4.0 * momentum_scale.square())
        )
        momentum = (momentum_scale - 1.0) / next_momentum_scale
        extrapolated = next_control + momentum * (next_control - current)
        current = next_control
        momentum_scale = next_momentum_scale

        control_history.append(current)
        objective_history.append(batch.objective(current))
        projected_gradient_residual_history.append(
            torch.linalg.vector_norm(
                current
                - batch.project(current - step * batch.gradient(current)),
                dim=(-2, -1),
            )
        )
        maximum_violation_history.append(batch.maximum_violation(current))

    return FISTARolloutResult(
        final_control=current,
        control_history=torch.stack(control_history),
        objective_history=torch.stack(objective_history),
        projected_gradient_residual_history=torch.stack(
            projected_gradient_residual_history
        ),
        maximum_violation_history=torch.stack(maximum_violation_history),
    )


def mpc_rollout_metrics(
    result: MPCRolloutResult,
) -> dict[str, torch.Tensor]:
    summaries = (
        result.terminal_objective,
        result.terminal_projected_gradient_residual,
        result.mean_augmentation_norm,
        result.max_augmentation_norm,
        result.maximum_constraint_violation,
        result.maximum_envelope_violation,
    )
    if any(value is None for value in summaries):
        raise ValueError(
            "MPC metrics require recording='summary' or recording='full'."
        )
    metrics = {
        "meta_loss": result.meta_loss,
        "terminal_objective": result.terminal_objective,
        "terminal_projected_gradient_residual": (
            result.terminal_projected_gradient_residual
        ),
        "mean_augmentation_norm": result.mean_augmentation_norm,
        "max_augmentation_norm": result.max_augmentation_norm,
        "max_constraint_violation": result.maximum_constraint_violation,
        "max_envelope_violation": result.maximum_envelope_violation,
    }
    if result.terminal_normalized_objective_gap is not None:
        metrics["terminal_normalized_objective_gap"] = (
            result.terminal_normalized_objective_gap
        )
    if result.terminal_regression_penalty is not None:
        metrics["terminal_regression_penalty"] = result.terminal_regression_penalty
    return metrics


def rollout_augmented_pgd(
    batch: MPCBatch,
    *,
    horizon: int,
    model: RecurrentAugmentation | ConstantRecurrentAugmentation | None = None,
    normalize_features: bool = True,
    feature_scales: OptimizerFeatureScales | None = None,
    step_size: float | torch.Tensor | None = None,
    optimal_objective: torch.Tensor | None = None,
    initial_objective_gap: torch.Tensor | None = None,
    initial_control: torch.Tensor | None = None,
    recording: RecordingMode | str = RecordingMode.FULL,
) -> MPCRolloutResult:
    """Roll out feasible baseline or recurrently augmented PGD.

    The baseline update is projected first. The raw learned augmentation is
    then added and projected again. The recorded augmentation is the realized
    feasible displacement from the baseline point.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    recording_mode = RecordingMode.parse(recording)
    keep_summary = recording_mode is not RecordingMode.NONE
    keep_full = recording_mode is RecordingMode.FULL
    if (optimal_objective is None) != (initial_objective_gap is None):
        raise ValueError(
            "optimal_objective and initial_objective_gap must be supplied together."
        )
    normalized_loss = optimal_objective is not None
    if normalized_loss:
        expected = (batch.batch_size,)
        if optimal_objective.shape != expected:
            raise ValueError(
                f"optimal_objective must have shape {expected}, "
                f"got {optimal_objective.shape}."
            )
        if initial_objective_gap.shape != expected:
            raise ValueError(
                f"initial_objective_gap must have shape {expected}, "
                f"got {initial_objective_gap.shape}."
            )
        for name, value in (
            ("optimal_objective", optimal_objective),
            ("initial_objective_gap", initial_objective_gap),
        ):
            if value.device != batch.initial_state.device:
                raise ValueError(f"{name} and batch must share a device.")
            if value.dtype != batch.initial_state.dtype:
                raise ValueError(f"{name} and batch must share a dtype.")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite.")
        if torch.any(initial_objective_gap <= 0):
            raise ValueError("initial_objective_gap must be strictly positive.")
    control_dimension = batch.problem.control_dimension
    if model is not None:
        expected_input = 2 * control_dimension + 1
        if model.direction_network.input_size != expected_input:
            raise ValueError(
                f"Model input size must be {expected_input}, "
                f"got {model.direction_network.input_size}."
            )
        if model.direction_network.output_size != control_dimension:
            raise ValueError(
                f"Model output size must be {control_dimension}, "
                f"got {model.direction_network.output_size}."
            )
    if step_size is None:
        step = 1.0 / batch.problem.smoothness
    else:
        step = torch.as_tensor(
            step_size,
            device=batch.initial_state.device,
            dtype=batch.initial_state.dtype,
        )
        if step.numel() != 1 or step <= 0:
            raise ValueError("step_size must be a positive scalar.")

    current = (
        batch.initial_control()
        if initial_control is None
        else batch.project(initial_control)
    )
    control_history = [current] if keep_full else None
    objective_history = [batch.objective(current)] if keep_full else None
    gradient_norm_history = (
        [torch.linalg.vector_norm(batch.gradient(current), dim=(-2, -1))]
        if keep_full
        else None
    )
    projected_gradient_residual_history = (
        [
            torch.linalg.vector_norm(
                current
                - batch.project(current - step * batch.gradient(current)),
                dim=(-2, -1),
            )
        ]
        if keep_full
        else None
    )
    maximum_violation_history = (
        [batch.maximum_violation(current)] if keep_full else None
    )
    augmentation_norm_history = [] if keep_full else None
    envelope_history = [] if keep_full else None
    objective_sum = current.new_zeros(())
    augmentation_norm_sum = current.new_zeros(())
    max_augmentation_norm = current.new_zeros(())
    maximum_constraint_violation = current.new_zeros(())
    maximum_envelope_violation = current.new_zeros(())
    state = (
        model.initial_state(batch.batch_size, reference=current)
        if model is not None
        else None
    )

    for iteration in range(horizon):
        objective = batch.objective(current)
        gradient = batch.gradient(current)
        baseline_next = batch.project(current - step * gradient)
        if model is None:
            realized_augmentation = torch.zeros_like(current)
            envelope = current.new_zeros(())
            next_control = baseline_next
        else:
            features = build_optimizer_features(
                current,
                objective,
                gradient,
                normalize=normalize_features,
                feature_scales=feature_scales,
            )
            raw_augmentation, state = model(features, state, iteration)
            candidate = baseline_next + raw_augmentation.unsqueeze(-1)
            next_control = batch.project(candidate)
            realized_augmentation = next_control - baseline_next
            envelope = model.envelope(iteration, reference=current)
        current = next_control

        current_objective = batch.objective(current)
        objective_for_loss = (
            (current_objective - optimal_objective) / initial_objective_gap
            if normalized_loss
            else current_objective
        )
        objective_sum = objective_sum + objective_for_loss.sum()
        augmentation_norm = realized_augmentation.squeeze(-1).abs().amax(dim=1)
        envelope_per_task = envelope.expand(batch.batch_size)
        envelope_violation = (
            augmentation_norm - envelope_per_task
        ).clamp_min(0)
        current_violation = batch.maximum_violation(current)
        if keep_summary:
            augmentation_norm_sum = augmentation_norm_sum + augmentation_norm.sum()
            max_augmentation_norm = torch.maximum(
                max_augmentation_norm, augmentation_norm.max()
            )
            maximum_constraint_violation = torch.maximum(
                maximum_constraint_violation, current_violation.max()
            )
            maximum_envelope_violation = torch.maximum(
                maximum_envelope_violation, envelope_violation.max()
            )
        if keep_full:
            control_history.append(current)
            objective_history.append(current_objective)
            gradient_norm_history.append(
                torch.linalg.vector_norm(batch.gradient(current), dim=(-2, -1))
            )
            projected_gradient_residual_history.append(
                torch.linalg.vector_norm(
                    current
                    - batch.project(current - step * batch.gradient(current)),
                    dim=(-2, -1),
                )
            )
            augmentation_norm_history.append(augmentation_norm)
            envelope_history.append(envelope_per_task)
            maximum_violation_history.append(current_violation)

    terminal_gradient = batch.gradient(current)
    terminal_residual = torch.linalg.vector_norm(
        current - batch.project(current - step * terminal_gradient),
        dim=(-2, -1),
    )
    return MPCRolloutResult(
        meta_loss=objective_sum / (horizon * batch.batch_size),
        final_control=current,
        terminal_objective=(
            batch.objective(current).mean() if keep_summary else None
        ),
        terminal_normalized_objective_gap=(
            (
                (
                    batch.objective(current) - optimal_objective
                )
                / initial_objective_gap
            ).mean()
            if keep_summary and normalized_loss
            else None
        ),
        terminal_projected_gradient_residual=(
            terminal_residual.mean() if keep_summary else None
        ),
        mean_augmentation_norm=(
            augmentation_norm_sum / (horizon * batch.batch_size)
            if keep_summary
            else None
        ),
        max_augmentation_norm=(
            max_augmentation_norm if keep_summary else None
        ),
        maximum_constraint_violation=(
            maximum_constraint_violation if keep_summary else None
        ),
        maximum_envelope_violation=(
            maximum_envelope_violation if keep_summary else None
        ),
        control_history=(
            torch.stack(control_history) if keep_full else None
        ),
        objective_history=(
            torch.stack(objective_history) if keep_full else None
        ),
        gradient_norm_history=(
            torch.stack(gradient_norm_history) if keep_full else None
        ),
        projected_gradient_residual_history=(
            torch.stack(projected_gradient_residual_history)
            if keep_full
            else None
        ),
        augmentation_norm_history=(
            torch.stack(augmentation_norm_history) if keep_full else None
        ),
        envelope_history=(
            torch.stack(envelope_history) if keep_full else None
        ),
        maximum_violation_history=(
            torch.stack(maximum_violation_history) if keep_full else None
        ),
    )
