"""Published linear MPC benchmarks used by the experiment entry points."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import ClassVar

import torch

from .mpc import LinearMPCProblem, MPCBatch


@dataclass(frozen=True)
class QuadcopterMPCBenchmark:
    """The linearized 12-state quadcopter problem from the OSQP MPC example.

    Controls are deviations from the hover rotor thrust. The first benchmark
    increment intentionally retains only the actuator box constraints: their
    projection is exact elementwise clipping, so PGD iteration cost remains
    transparent. State constraints can be added as a separate experiment.
    """

    problem: LinearMPCProblem
    batch: MPCBatch
    hover_input: torch.Tensor
    absolute_input_lower_bound: torch.Tensor
    absolute_input_upper_bound: torch.Tensor


@dataclass(frozen=True)
class QuadcopterTaskDistribution:
    """Bounded task distribution centred on the official OSQP example.

    ``spread=1`` is the declared in-distribution range. Initial states are
    local perturbations of the zero state and the reference remains a steady
    yaw command close to the OSQP value of one radian. ``spread>1`` expands
    the same box and is intended for explicit out-of-distribution tests.

    State order follows the model associated with the OSQP matrices:
    ``theta, phi, psi, x, y, z, theta_dot, phi_dot, psi_dot, x_dot,
    y_dot, z_dot``.
    """

    state_names: ClassVar[tuple[str, ...]] = (
        "theta",
        "phi",
        "psi",
        "x",
        "y",
        "z",
        "theta_dot",
        "phi_dot",
        "psi_dot",
        "x_dot",
        "y_dot",
        "z_dot",
    )
    nominal_initial_state: tuple[float, ...] = (0.0,) * 12
    initial_state_half_width: tuple[float, ...] = (
        math.radians(5.0),
        math.radians(5.0),
        math.radians(10.0),
        0.15,
        0.15,
        0.15,
        0.10,
        0.10,
        0.10,
        0.20,
        0.20,
        0.20,
    )
    reference_state_mean: tuple[float, ...] = (
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    reference_state_half_width: tuple[float, ...] = (
        0.0,
        0.0,
        0.15,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )

    def __post_init__(self) -> None:
        dimension = 12
        for name in (
            "nominal_initial_state",
            "initial_state_half_width",
            "reference_state_mean",
            "reference_state_half_width",
        ):
            if len(getattr(self, name)) != dimension:
                raise ValueError(f"{name} must have {dimension} entries.")
        if any(value < 0 for value in self.initial_state_half_width):
            raise ValueError(
                "initial_state_half_width entries must be nonnegative."
            )
        if any(value < 0 for value in self.reference_state_half_width):
            raise ValueError(
                "reference_state_half_width entries must be nonnegative."
            )


def generate_quadcopter_mpc_batch(
    benchmark: QuadcopterMPCBenchmark,
    *,
    batch_size: int,
    spread: float,
    generator: torch.Generator,
    distribution: QuadcopterTaskDistribution | None = None,
) -> MPCBatch:
    """Draw a reproducible bounded quadcopter task batch."""

    if spread <= 0:
        raise ValueError("spread must be positive.")
    task_distribution = distribution or QuadcopterTaskDistribution()
    tensor_options = {
        "device": benchmark.problem.dynamics.device,
        "dtype": benchmark.problem.dynamics.dtype,
    }
    initial_center = torch.tensor(
        task_distribution.nominal_initial_state,
        **tensor_options,
    )
    initial_half_width = spread * torch.tensor(
        task_distribution.initial_state_half_width,
        **tensor_options,
    )
    reference_center = torch.tensor(
        task_distribution.reference_state_mean,
        **tensor_options,
    )
    reference_half_width = spread * torch.tensor(
        task_distribution.reference_state_half_width,
        **tensor_options,
    )

    def sample_box(
        center: torch.Tensor,
        half_width: torch.Tensor,
    ) -> torch.Tensor:
        unit_noise = 2.0 * torch.rand(
            batch_size,
            benchmark.problem.state_dimension,
            1,
            generator=generator,
            **tensor_options,
        ) - 1.0
        return center[None, :, None] + half_width[None, :, None] * unit_noise

    return MPCBatch(
        problem=benchmark.problem,
        initial_state=sample_box(initial_center, initial_half_width),
        reference_state=sample_box(reference_center, reference_half_width),
    )


def build_quadcopter_mpc_benchmark(
    *,
    horizon: int = 10,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> QuadcopterMPCBenchmark:
    """Build the standard zero-state-to-one-radian-yaw tracking QP.

    Dynamics, weights, reference, hover input, and actuator limits follow the
    official OSQP linear MPC example:
    https://osqp.org/docs/examples/mpc.html
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    tensor_options = {"dtype": dtype, "device": device}
    dynamics = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
            [0.0488, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0016, 0.0, 0.0, 0.0992, 0.0, 0.0],
            [0.0, -0.0488, 0.0, 0.0, 1.0, 0.0, 0.0, -0.0016, 0.0, 0.0, 0.0992, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0992],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.9734, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0488, 0.0, 0.0, 0.0, 0.9846, 0.0],
            [0.0, -0.9734, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0488, 0.0, 0.0, 0.0, 0.9846],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9846],
        ],
        **tensor_options,
    )
    input_matrix = torch.tensor(
        [
            [0.0, -0.0726, 0.0, 0.0726],
            [-0.0726, 0.0, 0.0726, 0.0],
            [-0.0152, 0.0152, -0.0152, 0.0152],
            [0.0, -0.0006, 0.0, 0.0006],
            [0.0006, 0.0, -0.0006, 0.0],
            [0.0106, 0.0106, 0.0106, 0.0106],
            [0.0, -1.4512, 0.0, 1.4512],
            [-1.4512, 0.0, 1.4512, 0.0],
            [-0.3049, 0.3049, -0.3049, 0.3049],
            [0.0, -0.0236, 0.0, 0.0236],
            [0.0236, 0.0, -0.0236, 0.0],
            [0.2107, 0.2107, 0.2107, 0.2107],
        ],
        **tensor_options,
    )
    state_cost_diagonal = torch.tensor(
        [0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0],
        **tensor_options,
    )
    input_cost_diagonal = torch.full((4,), 0.1, **tensor_options)
    hover_input = torch.tensor([10.5916], **tensor_options)
    absolute_input_lower_bound = torch.full((4,), 9.6, **tensor_options)
    absolute_input_upper_bound = torch.full((4,), 13.0, **tensor_options)
    lower_deviation = absolute_input_lower_bound - hover_input
    upper_deviation = absolute_input_upper_bound - hover_input
    problem = LinearMPCProblem(
        dynamics=dynamics,
        input_matrix=input_matrix,
        state_cost=torch.diag(state_cost_diagonal),
        input_cost=torch.diag(input_cost_diagonal),
        terminal_cost=torch.diag(state_cost_diagonal),
        horizon=horizon,
        input_lower_bound=lower_deviation,
        input_upper_bound=upper_deviation,
    )
    initial_state = torch.zeros(1, 12, 1, **tensor_options)
    reference_state = torch.zeros(1, 12, 1, **tensor_options)
    reference_state[:, 2] = 1.0
    batch = MPCBatch(
        problem=problem,
        initial_state=initial_state,
        reference_state=reference_state,
    )
    return QuadcopterMPCBenchmark(
        problem=problem,
        batch=batch,
        hover_input=hover_input,
        absolute_input_lower_bound=absolute_input_lower_bound,
        absolute_input_upper_bound=absolute_input_upper_bound,
    )
