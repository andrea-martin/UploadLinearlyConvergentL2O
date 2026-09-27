"""Reproducible reference trajectories for closed-loop MPC experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .mpc import LinearMPCProblem


@dataclass(frozen=True)
class QuadcopterTrajectoryDistribution:
    """Bounded smooth waypoint distribution for the 12-state benchmark.

    Each trajectory begins at the trial's initial yaw and position. Subsequent
    yaw/position waypoints are sampled independently from the declared box and
    joined with a cubic smoothstep. All angle/rate reference components not
    listed here remain zero.
    """

    number_of_waypoints: int = 4
    position_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_half_width: tuple[float, float, float] = (0.25, 0.25, 0.20)
    yaw_center: float = 1.0
    yaw_half_width: float = 0.15

    def __post_init__(self) -> None:
        if self.number_of_waypoints <= 0:
            raise ValueError("number_of_waypoints must be positive.")
        if len(self.position_center) != 3 or len(self.position_half_width) != 3:
            raise ValueError(
                "position_center and position_half_width must have three entries."
            )
        if any(width < 0 for width in self.position_half_width):
            raise ValueError("position_half_width entries must be nonnegative.")
        if self.yaw_half_width < 0:
            raise ValueError("yaw_half_width must be nonnegative.")
        values = (
            *self.position_center,
            *self.position_half_width,
            self.yaw_center,
            self.yaw_half_width,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Trajectory distribution parameters must be finite.")


def generate_quadcopter_reference_trajectories(
    problem: LinearMPCProblem,
    *,
    initial_state: torch.Tensor,
    number_of_steps: int,
    generator: torch.Generator,
    distribution: QuadcopterTrajectoryDistribution | None = None,
) -> torch.Tensor:
    """Generate paired smooth references with shape ``[trial, time, 12, 1]``.

    ``number_of_steps`` counts reference samples, including the initial sample.
    For a closed-loop horizon ``T`` and prediction horizon ``N``, callers need
    ``T + N`` samples so that every receding prediction window contains
    ``N + 1`` references.
    """

    if problem.state_dimension != 12 or problem.input_dimension != 4:
        raise ValueError(
            "Quadcopter trajectories require the 12-state, 4-input benchmark."
        )
    expected_tail = (problem.state_dimension, 1)
    if initial_state.ndim != 3 or initial_state.shape[1:] != expected_tail:
        raise ValueError(
            f"initial_state must have shape [trials, {problem.state_dimension}, 1]."
        )
    if initial_state.device != problem.dynamics.device:
        raise ValueError("initial_state and problem must share a device.")
    if initial_state.dtype != problem.dynamics.dtype:
        raise ValueError("initial_state and problem must share a dtype.")
    if not torch.isfinite(initial_state).all():
        raise ValueError("initial_state must be finite.")

    task_distribution = distribution or QuadcopterTrajectoryDistribution()
    number_of_knots = task_distribution.number_of_waypoints + 1
    if number_of_steps < number_of_knots:
        raise ValueError(
            "number_of_steps must be at least number_of_waypoints + 1."
        )

    trials = initial_state.shape[0]
    options = {
        "device": problem.dynamics.device,
        "dtype": problem.dynamics.dtype,
    }
    waypoint_states = torch.zeros(
        trials,
        number_of_knots,
        problem.state_dimension,
        1,
        **options,
    )
    tracked_indices = torch.tensor([2, 3, 4, 5], device=problem.dynamics.device)
    waypoint_states[:, 0, tracked_indices] = initial_state[:, tracked_indices]

    center = torch.tensor(
        (
            task_distribution.yaw_center,
            *task_distribution.position_center,
        ),
        **options,
    )
    half_width = torch.tensor(
        (
            task_distribution.yaw_half_width,
            *task_distribution.position_half_width,
        ),
        **options,
    )
    unit_noise = 2.0 * torch.rand(
        trials,
        task_distribution.number_of_waypoints,
        4,
        1,
        generator=generator,
        **options,
    ) - 1.0
    sampled = center[None, None, :, None] + (
        half_width[None, None, :, None] * unit_noise
    )
    waypoint_states[:, 1:, tracked_indices] = sampled

    knot_coordinate = torch.linspace(
        0.0,
        float(number_of_knots - 1),
        number_of_steps,
        **options,
    )
    left_index = torch.floor(knot_coordinate).to(torch.long)
    left_index = left_index.clamp_max(number_of_knots - 2)
    local_coordinate = knot_coordinate - left_index.to(knot_coordinate.dtype)
    local_coordinate[-1] = 1.0
    smooth_weight = (
        local_coordinate.square() * (3.0 - 2.0 * local_coordinate)
    )
    left = waypoint_states[:, left_index]
    right = waypoint_states[:, left_index + 1]
    return left + smooth_weight[None, :, None, None] * (right - left)


def generate_quadcopter_reference_ablation(
    problem: LinearMPCProblem,
    *,
    initial_state: torch.Tensor,
    number_of_steps: int,
    transition_steps: int,
    generator: torch.Generator,
    position_half_width: tuple[float, float, float] = (0.25, 0.25, 0.20),
    yaw_half_width: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Build a paired constant/smooth, yaw/pose reference ablation.

    Every mode shares one sampled terminal pose per trial. Smooth modes use a
    cubic transition from the trial's initial tracked coordinates to that
    target, then hold it. Yaw-only modes set all position references to zero.
    """

    if number_of_steps <= 0:
        raise ValueError("number_of_steps must be positive.")
    if transition_steps < 2 or transition_steps > number_of_steps:
        raise ValueError(
            "transition_steps must be between 2 and number_of_steps."
        )
    endpoint_path = generate_quadcopter_reference_trajectories(
        problem,
        initial_state=initial_state,
        number_of_steps=2,
        generator=generator,
        distribution=QuadcopterTrajectoryDistribution(
            number_of_waypoints=1,
            position_half_width=position_half_width,
            yaw_half_width=yaw_half_width,
        ),
    )
    target_pose = endpoint_path[:, -1]
    trials = initial_state.shape[0]
    constant_pose = target_pose[:, None].expand(
        -1,
        number_of_steps,
        -1,
        -1,
    ).clone()
    constant_yaw = torch.zeros_like(constant_pose)
    constant_yaw[:, :, 2] = target_pose[:, None, 2]

    smooth_weight = torch.ones(
        number_of_steps,
        device=problem.dynamics.device,
        dtype=problem.dynamics.dtype,
    )
    local_coordinate = torch.linspace(
        0.0,
        1.0,
        transition_steps,
        device=problem.dynamics.device,
        dtype=problem.dynamics.dtype,
    )
    smooth_weight[:transition_steps] = (
        local_coordinate.square() * (3.0 - 2.0 * local_coordinate)
    )
    weight = smooth_weight[None, :, None, None]

    smooth_pose_start = torch.zeros(
        trials,
        1,
        problem.state_dimension,
        1,
        device=problem.dynamics.device,
        dtype=problem.dynamics.dtype,
    )
    tracked_indices = torch.tensor(
        [2, 3, 4, 5],
        device=problem.dynamics.device,
    )
    smooth_pose_start[:, 0, tracked_indices] = initial_state[:, tracked_indices]
    smooth_pose = smooth_pose_start + weight * (
        target_pose[:, None] - smooth_pose_start
    )

    smooth_yaw = torch.zeros_like(smooth_pose)
    initial_yaw = initial_state[:, None, 2:3]
    smooth_yaw[:, :, 2:3] = initial_yaw + weight * (
        target_pose[:, None, 2:3] - initial_yaw
    )
    return {
        "constant_yaw": constant_yaw,
        "constant_pose": constant_pose,
        "smooth_yaw": smooth_yaw,
        "smooth_pose": smooth_pose,
    }
