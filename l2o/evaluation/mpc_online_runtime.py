"""Faithful batch-one MPC inference and timed closed-loop evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal

import torch

from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    RecurrentAugmentation,
    build_optimizer_features,
)
from l2o.tasks import LinearMPCProblem, MPCBatch


OnlineMethod = Literal["pgd", "learned", "lgl2o"]


@dataclass(frozen=True)
class TimedMPCEpisode:
    """One batch-size-one controller rollout with per-step inference timings."""

    total_cost: float
    solver_seconds: torch.Tensor
    online_seconds: torch.Tensor
    state_history: torch.Tensor
    action_history: torch.Tensor
    maximum_input_violation: float


def solve_box_qp_online(
    *,
    method: OnlineMethod,
    iterations: int,
    hessian: torch.Tensor,
    linear_term: torch.Tensor,
    constant_term: torch.Tensor | None,
    lower: torch.Tensor,
    upper: torch.Tensor,
    step_size: torch.Tensor | float,
    model: RecurrentAugmentation | ConstantRecurrentAugmentation | None = None,
    feature_scales: OptimizerFeatureScales | None = None,
    initial_control: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the exact trained PGD/learned-PGD recurrence without diagnostics.

    The gradient is reused to form the learned objective feature. Crucially,
    the learned displacement is added *after* the baseline box projection,
    as in ``rollout_augmented_pgd``.
    """

    if method not in {"pgd", "learned", "lgl2o"}:
        raise ValueError("method must be 'pgd', 'learned', or 'lgl2o'.")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative.")
    if method in {"learned", "lgl2o"} and (
        model is None or feature_scales is None or constant_term is None
    ):
        raise ValueError("Learned methods require the model, feature scales, and objective constant.")
    if method == "lgl2o" and not isinstance(model, ConstantRecurrentAugmentation):
        raise TypeError("LGL2O requires a nondecaying proposal model.")
    if method == "pgd" and model is not None:
        raise ValueError("PGD cannot use a learned model.")
    if linear_term.ndim != 3 or linear_term.shape[0] != 1 or linear_term.shape[-1] != 1:
        raise ValueError("linear_term must have shape [1, control_dimension, 1].")
    dimension = linear_term.shape[1]
    if hessian.shape != (dimension, dimension):
        raise ValueError("hessian has the wrong shape.")
    if lower.shape != linear_term.shape or upper.shape != linear_term.shape:
        raise ValueError("bounds must have the same shape as linear_term.")
    if initial_control is not None and initial_control.shape != linear_term.shape:
        raise ValueError("initial_control has the wrong shape.")

    current = torch.zeros_like(linear_term) if initial_control is None else initial_control
    current = torch.maximum(torch.minimum(current, upper), lower)
    recurrent_state = (
        model.initial_state(1, reference=current)
        if method in {"learned", "lgl2o"} else None
    )
    for iteration in range(iterations):
        gradient = hessian @ current + linear_term
        baseline_next = torch.maximum(
            torch.minimum(current - step_size * gradient, upper), lower
        )
        if method in {"learned", "lgl2o"}:
            # Since gradient = H u + q, this equals 0.5 u^T H u + q^T u + c.
            objective = (
                0.5 * current.mT @ (gradient + linear_term)
            ).reshape(1) + constant_term.reshape(1)
            features = build_optimizer_features(
                current,
                objective,
                gradient,
                normalize=False,
                feature_scales=feature_scales,
            )
            augmentation, recurrent_state = model(
                features, recurrent_state, iteration
            )
            candidate = torch.maximum(
                torch.minimum(baseline_next + augmentation.unsqueeze(-1), upper),
                lower,
            )
            if method == "lgl2o":
                # Exact QP losses, evaluated at the two feasible candidates.
                # The constant term cancels in the comparison.
                candidate_loss = (
                    0.5 * candidate.mT @ (hessian @ candidate)
                    + linear_term.mT @ candidate
                ).reshape(1)
                fallback_loss = (
                    0.5 * baseline_next.mT @ (hessian @ baseline_next)
                    + linear_term.mT @ baseline_next
                ).reshape(1)
                current = torch.where(
                    (candidate_loss < fallback_loss)[:, None, None],
                    candidate,
                    baseline_next,
                )
            else:
                current = candidate
        else:
            current = baseline_next
    return current


def run_timed_mpc_episode(
    problem: LinearMPCProblem,
    *,
    initial_state: torch.Tensor,
    reference_state: torch.Tensor,
    disturbances: torch.Tensor,
    method: OnlineMethod,
    iterations: int,
    model: RecurrentAugmentation | ConstantRecurrentAugmentation | None = None,
    feature_scales: OptimizerFeatureScales | None = None,
) -> TimedMPCEpisode:
    """Run a cold-start controller on one externally specified trajectory.

    ``solver_seconds`` times just the optimizer call. ``online_seconds`` also
    includes state-dependent condensed-QP assembly; both exclude stage-cost
    accounting and plant simulation. Each control step starts from zero.
    """

    state_dimension = problem.state_dimension
    if initial_state.shape != (state_dimension, 1):
        raise ValueError("initial_state must have shape [state_dimension, 1].")
    if reference_state.shape != initial_state.shape:
        raise ValueError("reference_state must match initial_state.")
    if disturbances.ndim != 3 or disturbances.shape[1:] != initial_state.shape:
        raise ValueError("disturbances must have shape [time, state_dimension, 1].")
    if disturbances.shape[0] == 0:
        raise ValueError("At least one control step is required.")
    if any(
        value.device != problem.dynamics.device or value.dtype != problem.dynamics.dtype
        for value in (initial_state, reference_state, disturbances)
    ):
        raise ValueError("states, reference, disturbances, and problem must share device/dtype.")
    if not all(torch.isfinite(value).all() for value in (initial_state, reference_state, disturbances)):
        raise ValueError("states, reference, and disturbances must be finite.")

    lower = problem.lower_bound[None, :, None]
    upper = problem.upper_bound[None, :, None]
    step_size = 1.0 / problem.smoothness
    state = initial_state[None]
    state_history = [initial_state]
    action_history = []
    solver_times = []
    online_times = []
    total_cost = state.new_zeros(())
    maximum_violation = 0.0

    with torch.no_grad():
        for time_index in range(disturbances.shape[0]):
            online_started = time.perf_counter_ns()
            batch = MPCBatch(problem, state, reference_state[None])
            linear_term = batch.linear_term
            constant_term = batch.constant_term if method in {"learned", "lgl2o"} else None
            solver_started = time.perf_counter_ns()
            planned_control = solve_box_qp_online(
                method=method,
                iterations=iterations,
                hessian=problem.condensed_hessian,
                linear_term=linear_term,
                constant_term=constant_term,
                lower=lower,
                upper=upper,
                step_size=step_size,
                model=model,
                feature_scales=feature_scales,
            )
            solver_ended = time.perf_counter_ns()
            solver_times.append((solver_ended - solver_started) * 1e-9)
            online_times.append((solver_ended - online_started) * 1e-9)

            maximum_violation = max(
                maximum_violation,
                float(batch.maximum_violation(planned_control)[0]),
            )
            action = planned_control[:, : problem.input_dimension]
            tracking_error = state - reference_state[None]
            stage_cost = (
                tracking_error.mT @ problem.state_cost @ tracking_error
                + action.mT @ problem.input_cost @ action
            ).reshape(())
            total_cost = total_cost + stage_cost
            state = (
                problem.dynamics @ state
                + problem.input_matrix @ action
                + disturbances[time_index][None]
            )
            state_history.append(state[0])
            action_history.append(action[0])

        terminal_error = state - reference_state[None]
        total_cost = total_cost + (
            terminal_error.mT @ problem.terminal_cost @ terminal_error
        ).reshape(())

    return TimedMPCEpisode(
        total_cost=float(total_cost),
        solver_seconds=torch.tensor(solver_times, dtype=torch.float64),
        online_seconds=torch.tensor(online_times, dtype=torch.float64),
        state_history=torch.stack(state_history),
        action_history=torch.stack(action_history),
        maximum_input_violation=maximum_violation,
    )
