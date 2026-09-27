"""Batched closed-loop MPC simulation with externally paired disturbances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from l2o.baselines import solve_mpc_batch_with_osqp
from l2o.models import OptimizerFeatureScales, RecurrentAugmentation
from l2o.rollouts import (
    rollout_augmented_fista,
    rollout_augmented_pgd,
    rollout_diagonally_preconditioned_pgd,
    rollout_fista,
)
from l2o.tasks import LinearMPCProblem, MPCBatch


@dataclass(frozen=True)
class ClosedLoopMPCResult:
    total_cost: torch.Tensor
    state_history: torch.Tensor
    control_history: torch.Tensor
    solver_objective_history: torch.Tensor
    solver_projected_gradient_residual_history: torch.Tensor
    solver_initial_control_history: torch.Tensor
    solver_planned_control_history: torch.Tensor
    maximum_planned_input_violation: torch.Tensor
    reference_history: torch.Tensor
    stage_cost_history: torch.Tensor
    terminal_cost: torch.Tensor


def simulate_mpc_closed_loop(
    problem: LinearMPCProblem,
    *,
    initial_state: torch.Tensor,
    disturbances: torch.Tensor,
    optimization_budget: int | None,
    reference_state: torch.Tensor | None = None,
    reference_trajectory: torch.Tensor | None = None,
    model: RecurrentAugmentation | None = None,
    normalize_features: bool = True,
    feature_scales: OptimizerFeatureScales | None = None,
    warm_start: bool = False,
    warm_start_tail: str = "repeat_last",
    solver: Literal["pgd", "preconditioned_pgd", "fista", "learned_fista", "osqp"] = "pgd",
) -> ClosedLoopMPCResult:
    """Simulate receding-horizon control for a batch of paired trials.

    ``disturbances[trial, time]`` is supplied by the caller and is never sampled
    internally. Calling this function for different solvers with the same
    tensors therefore gives an exactly paired comparison.
    """

    if solver not in {"pgd", "preconditioned_pgd", "fista", "learned_fista", "osqp"}:
        raise ValueError(
            "solver must be 'pgd', 'preconditioned_pgd', 'fista', 'learned_fista', or 'osqp'."
        )
    if solver == "osqp":
        if optimization_budget is not None:
            raise ValueError("optimization_budget must be None for OSQP.")
        if model is not None:
            raise ValueError("OSQP cannot use a learned correction.")
    else:
        if optimization_budget is None or optimization_budget < 0:
            raise ValueError(
                "optimization_budget must be nonnegative for PGD and FISTA."
            )
        if solver not in {"pgd", "learned_fista"} and model is not None:
            raise ValueError("A learned model can only augment PGD or FISTA.")
        if solver == "learned_fista" and model is None:
            raise ValueError("learned_fista requires a learned model.")
    expected_state_tail = (problem.state_dimension, 1)
    if initial_state.ndim != 3 or initial_state.shape[1:] != expected_state_tail:
        raise ValueError(
            "initial_state must have shape "
            f"[trials, {problem.state_dimension}, 1]."
        )
    if disturbances.ndim != 4:
        raise ValueError(
            "disturbances must have shape [trials, time, state, 1]."
        )
    trials = initial_state.shape[0]
    if disturbances.shape[0] != trials or disturbances.shape[2:] != expected_state_tail:
        raise ValueError("disturbance dimensions do not match initial_state/problem.")
    if disturbances.shape[1] <= 0:
        raise ValueError("At least one closed-loop time step is required.")
    tensors = (initial_state, disturbances)
    if any(tensor.device != problem.dynamics.device for tensor in tensors):
        raise ValueError("States, disturbances, and problem must share a device.")
    if any(tensor.dtype != problem.dynamics.dtype for tensor in tensors):
        raise ValueError("States, disturbances, and problem must share a dtype.")
    if not all(torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("States and disturbances must be finite.")
    if reference_state is not None and reference_trajectory is not None:
        raise ValueError(
            "Supply either reference_state or reference_trajectory, not both."
        )
    control_horizon = disturbances.shape[1]
    required_reference_steps = control_horizon + problem.horizon
    if reference_trajectory is not None:
        expected_trajectory_tail = (problem.state_dimension, 1)
        if (
            reference_trajectory.ndim != 4
            or reference_trajectory.shape[0] != trials
            or reference_trajectory.shape[2:] != expected_trajectory_tail
            or reference_trajectory.shape[1] < required_reference_steps
        ):
            raise ValueError(
                "reference_trajectory must have shape "
                f"[trials, at least {required_reference_steps}, "
                f"{problem.state_dimension}, 1]."
            )
        reference = reference_trajectory
    elif reference_state is not None:
        if reference_state.shape != initial_state.shape:
            raise ValueError(
                "reference_state must have the same shape as initial_state."
            )
        if reference_state.device != problem.dynamics.device:
            raise ValueError("reference_state and problem must share a device.")
        if reference_state.dtype != problem.dynamics.dtype:
            raise ValueError("reference_state and problem must share a dtype.")
        if not torch.isfinite(reference_state).all():
            raise ValueError("reference_state must be finite.")
        reference = reference_state[:, None].expand(
            -1,
            required_reference_steps,
            -1,
            -1,
        )
    else:
        reference = torch.zeros(
            trials,
            required_reference_steps,
            problem.state_dimension,
            1,
            device=initial_state.device,
            dtype=initial_state.dtype,
        )
    if reference.device != problem.dynamics.device:
        raise ValueError("reference_trajectory and problem must share a device.")
    if reference.dtype != problem.dynamics.dtype:
        raise ValueError("reference_trajectory and problem must share a dtype.")
    if not torch.isfinite(reference).all():
        raise ValueError("reference_trajectory must be finite.")

    state = initial_state
    state_history = [state]
    reference_history = [reference[:, 0]]
    control_history = []
    stage_cost_history = []
    solver_objective_history = []
    residual_history = []
    solver_initial_control_history = []
    solver_planned_control_history = []
    maximum_violation = state.new_zeros(trials)
    total_cost = state.new_zeros(trials)
    step_size = 1.0 / problem.smoothness
    initial_control: torch.Tensor | None = None

    for time in range(control_horizon):
        prediction_reference = reference[
            :, time : time + problem.horizon + 1
        ]
        batch = MPCBatch(problem, state, prediction_reference)
        solver_initial_control = (
            batch.initial_control()
            if initial_control is None
            else batch.project(initial_control)
        )
        if solver != "osqp" and optimization_budget == 0:
            planned_control = solver_initial_control
            solver_objective = batch.objective(planned_control)
            residual = torch.linalg.vector_norm(
                planned_control
                - batch.project(
                    planned_control - step_size * batch.gradient(planned_control)
                ),
                dim=(-2, -1),
            )
            planned_violation = batch.maximum_violation(planned_control)
        elif solver == "pgd":
            rollout = rollout_augmented_pgd(
                batch,
                horizon=int(optimization_budget),
                model=model,
                normalize_features=normalize_features,
                feature_scales=feature_scales,
                initial_control=solver_initial_control,
            )
            planned_control = rollout.final_control
            solver_objective = rollout.objective_history[-1]
            residual = rollout.projected_gradient_residual_history[-1]
            planned_violation = rollout.maximum_violation_history.max(dim=0).values
        elif solver == "fista":
            rollout = rollout_fista(
                batch,
                horizon=int(optimization_budget),
                initial_control=solver_initial_control,
            )
            planned_control = rollout.final_control
            solver_objective = rollout.objective_history[-1]
            residual = rollout.projected_gradient_residual_history[-1]
            planned_violation = rollout.maximum_violation_history.max(dim=0).values
        elif solver == "learned_fista":
            rollout = rollout_augmented_fista(
                batch,
                horizon=int(optimization_budget),
                model=model,
                normalize_features=normalize_features,
                feature_scales=feature_scales,
                initial_control=solver_initial_control,
            )
            planned_control = rollout.final_control
            solver_objective = rollout.objective_history[-1]
            residual = rollout.projected_gradient_residual_history[-1]
            planned_violation = rollout.maximum_violation_history.max(dim=0).values
        elif solver == "preconditioned_pgd":
            rollout = rollout_diagonally_preconditioned_pgd(
                batch,
                horizon=int(optimization_budget),
                initial_control=solver_initial_control,
            )
            planned_control = rollout.final_control
            solver_objective = rollout.objective_history[-1]
            residual = rollout.projected_gradient_residual_history[-1]
            planned_violation = rollout.maximum_violation_history.max(dim=0).values
        else:
            # Tight tolerances are sufficient for the controller reference;
            # disabling polishing avoids per-task console output in long runs.
            osqp_result = solve_mpc_batch_with_osqp(batch, polish=False)
            planned_control = osqp_result.control
            solver_objective = osqp_result.objective
            residual = osqp_result.projected_gradient_residual
            planned_violation = batch.maximum_violation(planned_control)

        action = planned_control[:, : problem.input_dimension]
        tracking_error = state - reference[:, time]
        stage_state_cost = (
            tracking_error.mT @ problem.state_cost @ tracking_error
        ).reshape(trials)
        stage_input_cost = (
            action.mT @ problem.input_cost @ action
        ).reshape(trials)
        stage_cost = stage_state_cost + stage_input_cost
        total_cost = total_cost + stage_cost
        state = (
            problem.dynamics @ state
            + problem.input_matrix @ action
            + disturbances[:, time]
        )

        state_history.append(state)
        reference_history.append(reference[:, time + 1])
        control_history.append(action)
        stage_cost_history.append(stage_cost)
        solver_objective_history.append(solver_objective)
        residual_history.append(residual)
        solver_initial_control_history.append(solver_initial_control)
        solver_planned_control_history.append(planned_control)
        maximum_violation = torch.maximum(maximum_violation, planned_violation)
        initial_control = (
            problem.shift_control_sequence(
                planned_control,
                tail=warm_start_tail,
            )
            if warm_start
            else None
        )

    terminal_tracking_error = state - reference[:, control_horizon]
    terminal_cost = (
        terminal_tracking_error.mT
        @ problem.terminal_cost
        @ terminal_tracking_error
    ).reshape(trials)
    total_cost = total_cost + terminal_cost
    return ClosedLoopMPCResult(
        total_cost=total_cost,
        state_history=torch.stack(state_history),
        control_history=torch.stack(control_history),
        solver_objective_history=torch.stack(solver_objective_history),
        solver_projected_gradient_residual_history=torch.stack(residual_history),
        solver_initial_control_history=torch.stack(
            solver_initial_control_history
        ),
        solver_planned_control_history=torch.stack(
            solver_planned_control_history
        ),
        maximum_planned_input_violation=maximum_violation,
        reference_history=torch.stack(reference_history),
        stage_cost_history=torch.stack(stage_cost_history),
        terminal_cost=terminal_cost,
    )
