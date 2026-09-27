"""Differentiable, per-iteration decaying corrections to standard MPC FISTA."""

from __future__ import annotations

import torch

from l2o.models import (
    OptimizerFeatureScales,
    RecurrentAugmentation,
    build_optimizer_features,
)
from l2o.tasks import MPCBatch

from .mpc import MPCRolloutResult
from .recording import RecordingMode


def rollout_augmented_fista(
    batch: MPCBatch,
    *,
    horizon: int,
    model: RecurrentAugmentation | None = None,
    normalize_features: bool = True,
    feature_scales: OptimizerFeatureScales | None = None,
    step_size: float | torch.Tensor | None = None,
    optimal_objective: torch.Tensor | None = None,
    initial_objective_gap: torch.Tensor | None = None,
    initial_control: torch.Tensor | None = None,
    recording: RecordingMode | str = RecordingMode.FULL,
) -> MPCRolloutResult:
    """Run FISTA with a feasible correction after every projected step.

    At iteration ``k``, the network sees ``[y_k, f(y_k), grad f(y_k)]``, where
    ``y_k`` is the extrapolated FISTA search point. Its correction is added to
    the *projected* nominal step and projected again. The corrected iterate is
    then used in the ordinary FISTA momentum update. No correction recovers
    ``rollout_fista`` exactly (including its momentum schedule).
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    recording_mode = RecordingMode.parse(recording)
    keep_summary = recording_mode is not RecordingMode.NONE
    keep_full = recording_mode is RecordingMode.FULL
    if (optimal_objective is None) != (initial_objective_gap is None):
        raise ValueError("Supply both oracle objective and initial gap, or neither.")
    normalized_loss = optimal_objective is not None
    if normalized_loss:
        expected = (batch.batch_size,)
        if optimal_objective.shape != expected or initial_objective_gap.shape != expected:
            raise ValueError("Oracle objective and initial gap must be per task.")
        if torch.any(initial_objective_gap <= 0):
            raise ValueError("Initial objective gaps must be positive.")
        for value in (optimal_objective, initial_objective_gap):
            if value.device != batch.initial_state.device or value.dtype != batch.initial_state.dtype:
                raise ValueError("Oracle tensors must match the batch device and dtype.")
            if not torch.isfinite(value).all():
                raise ValueError("Oracle tensors must be finite.")
    if model is not None:
        dimension = batch.problem.control_dimension
        if model.direction_network.input_size != 2 * dimension + 1:
            raise ValueError("Model feature dimension does not match the QP.")
        if model.direction_network.output_size != dimension:
            raise ValueError("Model output dimension does not match the QP.")
    step = (
        1.0 / batch.problem.smoothness
        if step_size is None
        else torch.as_tensor(
            step_size,
            device=batch.initial_state.device,
            dtype=batch.initial_state.dtype,
        )
    )
    if step.numel() != 1 or not torch.isfinite(step).all() or step <= 0:
        raise ValueError("step_size must be a finite positive scalar.")

    current = batch.initial_control() if initial_control is None else batch.project(initial_control)
    extrapolated = current
    momentum_scale = current.new_ones(())
    recurrent_state = (
        model.initial_state(batch.batch_size, reference=current)
        if model is not None
        else None
    )

    controls = [current] if keep_full else None
    objectives = [batch.objective(current)] if keep_full else None
    gradient_norms = (
        [torch.linalg.vector_norm(batch.gradient(current), dim=(-2, -1))]
        if keep_full else None
    )
    residuals = (
        [torch.linalg.vector_norm(
            current - batch.project(current - step * batch.gradient(current)),
            dim=(-2, -1),
        )] if keep_full else None
    )
    violations = [batch.maximum_violation(current)] if keep_full else None
    correction_norms = [] if keep_full else None
    envelopes = [] if keep_full else None
    loss_sum = current.new_zeros(())
    correction_sum = current.new_zeros(())
    maximum_correction = current.new_zeros(())
    maximum_violation = current.new_zeros(())
    maximum_envelope_violation = current.new_zeros(())

    for iteration in range(horizon):
        objective_at_search = batch.objective(extrapolated)
        gradient_at_search = batch.gradient(extrapolated)
        nominal = batch.project(extrapolated - step * gradient_at_search)
        if model is None:
            next_control = nominal
            envelope = current.new_zeros(())
        else:
            assert recurrent_state is not None
            features = build_optimizer_features(
                extrapolated,
                objective_at_search,
                gradient_at_search,
                normalize=normalize_features,
                feature_scales=feature_scales,
            )
            correction, recurrent_state = model(features, recurrent_state, iteration)
            next_control = batch.project(nominal + correction.unsqueeze(-1))
            envelope = model.envelope(iteration, reference=current)
        realized_correction = next_control - nominal

        next_momentum_scale = 0.5 * (
            1.0 + torch.sqrt(1.0 + 4.0 * momentum_scale.square())
        )
        momentum = (momentum_scale - 1.0) / next_momentum_scale
        extrapolated = next_control + momentum * (next_control - current)
        current = next_control
        momentum_scale = next_momentum_scale

        current_objective = batch.objective(current)
        loss_value = (
            (current_objective - optimal_objective) / initial_objective_gap
            if normalized_loss else current_objective
        )
        loss_sum = loss_sum + loss_value.sum()
        correction_norm = realized_correction.squeeze(-1).abs().amax(dim=1)
        current_violation = batch.maximum_violation(current)
        envelope_per_task = envelope.expand(batch.batch_size)
        if keep_summary:
            correction_sum = correction_sum + correction_norm.sum()
            maximum_correction = torch.maximum(maximum_correction, correction_norm.max())
            maximum_violation = torch.maximum(maximum_violation, current_violation.max())
            maximum_envelope_violation = torch.maximum(
                maximum_envelope_violation,
                (correction_norm - envelope_per_task).clamp_min(0).max(),
            )
        if keep_full:
            assert controls is not None and objectives is not None
            assert gradient_norms is not None and residuals is not None
            assert violations is not None and correction_norms is not None
            assert envelopes is not None
            controls.append(current)
            objectives.append(current_objective)
            gradient = batch.gradient(current)
            gradient_norms.append(torch.linalg.vector_norm(gradient, dim=(-2, -1)))
            residuals.append(torch.linalg.vector_norm(
                current - batch.project(current - step * gradient), dim=(-2, -1)
            ))
            violations.append(current_violation)
            correction_norms.append(correction_norm)
            envelopes.append(envelope_per_task)

    final_gradient = batch.gradient(current)
    terminal_residual = torch.linalg.vector_norm(
        current - batch.project(current - step * final_gradient), dim=(-2, -1)
    )
    return MPCRolloutResult(
        meta_loss=loss_sum / (horizon * batch.batch_size),
        final_control=current,
        terminal_objective=batch.objective(current).mean() if keep_summary else None,
        terminal_normalized_objective_gap=(
            ((batch.objective(current) - optimal_objective) / initial_objective_gap).mean()
            if keep_summary and normalized_loss else None
        ),
        terminal_projected_gradient_residual=terminal_residual.mean() if keep_summary else None,
        mean_augmentation_norm=(correction_sum / (horizon * batch.batch_size) if keep_summary else None),
        max_augmentation_norm=maximum_correction if keep_summary else None,
        maximum_constraint_violation=maximum_violation if keep_summary else None,
        maximum_envelope_violation=maximum_envelope_violation if keep_summary else None,
        control_history=torch.stack(controls) if keep_full else None,
        objective_history=torch.stack(objectives) if keep_full else None,
        gradient_norm_history=torch.stack(gradient_norms) if keep_full else None,
        projected_gradient_residual_history=torch.stack(residuals) if keep_full else None,
        augmentation_norm_history=torch.stack(correction_norms) if keep_full else None,
        envelope_history=torch.stack(envelopes) if keep_full else None,
        maximum_violation_history=torch.stack(violations) if keep_full else None,
    )
