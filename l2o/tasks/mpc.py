"""Condensed finite-horizon linear MPC tasks with state-reference tracking."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.utils.data import Dataset


def _require_matrix(
    name: str,
    value: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}.")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains nonfinite values.")


def _expand_input_bound(
    *,
    name: str,
    value: float | torch.Tensor,
    horizon: int,
    input_dimension: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Expand a scalar, per-input, or full-horizon box bound."""

    bound = torch.as_tensor(
        value,
        device=reference.device,
        dtype=reference.dtype,
    ).reshape(-1)
    control_dimension = horizon * input_dimension
    if bound.numel() == 1:
        return bound.expand(control_dimension).clone()
    if bound.numel() == input_dimension:
        return bound.repeat(horizon)
    if bound.numel() == control_dimension:
        return bound.clone()
    raise ValueError(
        f"{name} must be scalar, have {input_dimension} per-input entries, "
        f"or have {control_dimension} full-horizon entries; got {bound.numel()}."
    )


@dataclass(frozen=True)
class LinearMPCProblem:
    """One finite-horizon LQR problem condensed into the control sequence."""

    dynamics: torch.Tensor
    input_matrix: torch.Tensor
    state_cost: torch.Tensor
    input_cost: torch.Tensor
    terminal_cost: torch.Tensor
    horizon: int
    input_lower_bound: float | torch.Tensor
    input_upper_bound: float | torch.Tensor
    state_map: torch.Tensor = field(init=False, repr=False)
    control_map: torch.Tensor = field(init=False, repr=False)
    condensed_hessian: torch.Tensor = field(init=False, repr=False)
    condensed_state_linear_map: torch.Tensor = field(init=False, repr=False)
    condensed_state_constant: torch.Tensor = field(init=False, repr=False)
    stacked_state_cost: torch.Tensor = field(init=False, repr=False)
    stacked_reference_map: torch.Tensor = field(init=False, repr=False)
    lower_bound: torch.Tensor = field(init=False, repr=False)
    upper_bound: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.dynamics.ndim != 2 or self.dynamics.shape[0] != self.dynamics.shape[1]:
            raise ValueError("dynamics must be square.")
        state_dimension = self.dynamics.shape[0]
        if self.input_matrix.ndim != 2 or self.input_matrix.shape[0] != state_dimension:
            raise ValueError("input_matrix has incompatible state dimension.")
        input_dimension = self.input_matrix.shape[1]
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        reference = self.dynamics
        tensors = (
            self.input_matrix,
            self.state_cost,
            self.input_cost,
            self.terminal_cost,
        )
        if any(tensor.device != reference.device for tensor in tensors):
            raise ValueError("All MPC matrices must use the same device.")
        if any(tensor.dtype != reference.dtype for tensor in tensors):
            raise ValueError("All MPC matrices must use the same dtype.")
        _require_matrix("state_cost", self.state_cost, (state_dimension, state_dimension))
        _require_matrix("terminal_cost", self.terminal_cost, (state_dimension, state_dimension))
        _require_matrix("input_cost", self.input_cost, (input_dimension, input_dimension))
        if not torch.isfinite(self.dynamics).all() or not torch.isfinite(self.input_matrix).all():
            raise ValueError("Dynamics matrices contain nonfinite values.")
        for name, matrix in (
            ("state_cost", self.state_cost),
            ("terminal_cost", self.terminal_cost),
            ("input_cost", self.input_cost),
        ):
            if not torch.allclose(matrix, matrix.mT):
                raise ValueError(f"{name} must be symmetric.")
        tolerance = 10.0 * torch.finfo(reference.dtype).eps
        for name, matrix in (
            ("state_cost", self.state_cost),
            ("terminal_cost", self.terminal_cost),
        ):
            if torch.linalg.eigvalsh(matrix).min() < -tolerance:
                raise ValueError(f"{name} must be positive semidefinite.")
        if torch.linalg.eigvalsh(self.input_cost).min() <= tolerance:
            raise ValueError("input_cost must be positive definite.")

        state_map, control_map = self._prediction_maps()
        q_bar = torch.block_diag(
            *([self.state_cost] * self.horizon + [self.terminal_cost])
        )
        r_bar = torch.block_diag(*([self.input_cost] * self.horizon))
        hessian = 2.0 * (control_map.mT @ q_bar @ control_map + r_bar)
        state_linear_map = 2.0 * control_map.mT @ q_bar @ state_map
        state_constant = state_map.mT @ q_bar @ state_map
        reference_map = torch.eye(
            state_dimension,
            device=reference.device,
            dtype=reference.dtype,
        ).repeat(self.horizon + 1, 1)

        lower = _expand_input_bound(
            name="input_lower_bound",
            value=self.input_lower_bound,
            horizon=self.horizon,
            input_dimension=input_dimension,
            reference=reference,
        )
        upper = _expand_input_bound(
            name="input_upper_bound",
            value=self.input_upper_bound,
            horizon=self.horizon,
            input_dimension=input_dimension,
            reference=reference,
        )
        if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
            raise ValueError("Input bounds must be finite.")
        if torch.any(lower >= upper):
            raise ValueError("Every input lower bound must be below its upper bound.")

        object.__setattr__(self, "state_map", state_map)
        object.__setattr__(self, "control_map", control_map)
        object.__setattr__(self, "condensed_hessian", hessian)
        object.__setattr__(self, "condensed_state_linear_map", state_linear_map)
        object.__setattr__(self, "condensed_state_constant", state_constant)
        object.__setattr__(self, "stacked_state_cost", q_bar)
        object.__setattr__(self, "stacked_reference_map", reference_map)
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)

    @property
    def state_dimension(self) -> int:
        return self.dynamics.shape[0]

    @property
    def input_dimension(self) -> int:
        return self.input_matrix.shape[1]

    @property
    def control_dimension(self) -> int:
        return self.horizon * self.input_dimension

    @property
    def smoothness(self) -> torch.Tensor:
        return torch.linalg.eigvalsh(self.condensed_hessian).max()

    @property
    def strong_convexity(self) -> torch.Tensor:
        return torch.linalg.eigvalsh(self.condensed_hessian).min()

    def _prediction_maps(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.state_dimension
        m = self.input_dimension
        state_map = self.dynamics.new_zeros(((self.horizon + 1) * n, n))
        control_map = self.dynamics.new_zeros(
            ((self.horizon + 1) * n, self.horizon * m)
        )
        state_map[:n] = torch.eye(n, device=self.dynamics.device, dtype=self.dynamics.dtype)
        for time in range(1, self.horizon + 1):
            state_map[time * n : (time + 1) * n] = torch.linalg.matrix_power(
                self.dynamics, time
            )
            for control_time in range(time):
                block = (
                    torch.linalg.matrix_power(
                        self.dynamics, time - control_time - 1
                    )
                    @ self.input_matrix
                )
                control_map[
                    time * n : (time + 1) * n,
                    control_time * m : (control_time + 1) * m,
                ] = block
        return state_map, control_map

    def shift_control_sequence(
        self,
        control: torch.Tensor,
        *,
        tail: str = "repeat_last",
    ) -> torch.Tensor:
        """Shift a planned sequence by one MPC step and keep it feasible.

        ``tail="repeat_last"`` repeats the final planned input. ``tail="zero"``
        appends the zero input, projected onto the feasible input box.
        """

        expected_tail = (self.control_dimension, 1)
        if control.ndim != 3 or control.shape[1:] != expected_tail:
            raise ValueError(
                "control must have shape "
                f"[batch, {self.control_dimension}, 1], got {control.shape}."
            )
        if control.device != self.dynamics.device:
            raise ValueError("control and problem must share a device.")
        if control.dtype != self.dynamics.dtype:
            raise ValueError("control and problem must share a dtype.")
        if not torch.isfinite(control).all():
            raise ValueError("control contains nonfinite values.")
        if tail not in {"repeat_last", "zero"}:
            raise ValueError("tail must be 'repeat_last' or 'zero'.")

        blocks = control.reshape(
            control.shape[0],
            self.horizon,
            self.input_dimension,
            1,
        )
        terminal = (
            blocks[:, -1:]
            if tail == "repeat_last"
            else torch.zeros_like(blocks[:, -1:])
        )
        shifted = torch.cat((blocks[:, 1:], terminal), dim=1).reshape_as(control)
        lower = self.lower_bound[None, :, None]
        upper = self.upper_bound[None, :, None]
        return torch.maximum(torch.minimum(shifted, upper), lower)


@dataclass(frozen=True)
class MPCBatch:
    """A batch of condensed QPs differing in initial state and reference.

    ``reference_state`` may be either a constant reference with shape
    ``[batch, state, 1]`` or an explicit prediction-window trajectory with
    shape ``[batch, horizon + 1, state, 1]``.
    """

    problem: LinearMPCProblem
    initial_state: torch.Tensor
    reference_state: torch.Tensor | None = None

    def __post_init__(self) -> None:
        expected_tail = (self.problem.state_dimension, 1)
        if self.initial_state.ndim != 3 or self.initial_state.shape[1:] != expected_tail:
            raise ValueError(
                "initial_state must have shape "
                f"[batch, {expected_tail[0]}, 1], got {self.initial_state.shape}."
            )
        if self.initial_state.device != self.problem.dynamics.device:
            raise ValueError("initial_state and problem must use the same device.")
        if self.initial_state.dtype != self.problem.dynamics.dtype:
            raise ValueError("initial_state and problem must use the same dtype.")
        if not torch.isfinite(self.initial_state).all():
            raise ValueError("initial_state contains nonfinite values.")
        if self.reference_state is not None:
            constant_shape = self.initial_state.shape
            trajectory_shape = (
                self.batch_size,
                self.problem.horizon + 1,
                self.problem.state_dimension,
                1,
            )
            if self.reference_state.shape not in {
                constant_shape,
                trajectory_shape,
            }:
                raise ValueError(
                    "reference_state must have shape "
                    f"{constant_shape} for a constant reference or "
                    f"{trajectory_shape} for a trajectory, got "
                    f"{self.reference_state.shape}."
                )
            if self.reference_state.device != self.problem.dynamics.device:
                raise ValueError("reference_state and problem must use the same device.")
            if self.reference_state.dtype != self.problem.dynamics.dtype:
                raise ValueError("reference_state and problem must use the same dtype.")
            if not torch.isfinite(self.reference_state).all():
                raise ValueError("reference_state contains nonfinite values.")

    @property
    def batch_size(self) -> int:
        return self.initial_state.shape[0]

    @property
    def effective_reference_state(self) -> torch.Tensor:
        """Return the constant reference used by legacy/static task code."""

        if self.reference_state is None:
            return torch.zeros_like(self.initial_state)
        if self.reference_state.ndim != 3:
            raise ValueError(
                "This batch has a time-varying reference; use "
                "effective_reference_trajectory instead."
            )
        return self.reference_state

    @property
    def effective_reference(self) -> torch.Tensor:
        """Return the supplied reference without expanding constant inputs."""

        if self.reference_state is None:
            return torch.zeros_like(self.initial_state)
        return self.reference_state

    @property
    def effective_reference_trajectory(self) -> torch.Tensor:
        """Return references as ``[batch, horizon + 1, state, 1]``."""

        reference = self.effective_reference
        if reference.ndim == 4:
            return reference
        return reference[:, None].expand(
            -1,
            self.problem.horizon + 1,
            -1,
            -1,
        )

    @property
    def stacked_tracking_error_without_control(self) -> torch.Tensor:
        stacked_reference = self.effective_reference_trajectory.reshape(
            self.batch_size,
            (self.problem.horizon + 1) * self.problem.state_dimension,
            1,
        )
        return (
            self.problem.state_map @ self.initial_state
            - stacked_reference
        )

    @property
    def linear_term(self) -> torch.Tensor:
        return (
            2.0
            * self.problem.control_map.mT
            @ self.problem.stacked_state_cost
            @ self.stacked_tracking_error_without_control
        )

    @property
    def constant_term(self) -> torch.Tensor:
        error = self.stacked_tracking_error_without_control
        value = (
            error.mT
            @ self.problem.stacked_state_cost
            @ error
        )
        return value.reshape(self.batch_size)

    def initial_control(self) -> torch.Tensor:
        zeros = self.initial_state.new_zeros(
            self.batch_size, self.problem.control_dimension, 1
        )
        return self.project(zeros)

    def objective(self, control: torch.Tensor) -> torch.Tensor:
        self._validate_control(control)
        quadratic = 0.5 * control.mT @ self.problem.condensed_hessian @ control
        linear = self.linear_term.mT @ control
        return (quadratic + linear).reshape(self.batch_size) + self.constant_term

    def gradient(self, control: torch.Tensor) -> torch.Tensor:
        self._validate_control(control)
        return self.problem.condensed_hessian @ control + self.linear_term

    def predicted_states(self, control: torch.Tensor) -> torch.Tensor:
        """Return predicted states with shape ``[batch, horizon + 1, state, 1]``."""

        self._validate_control(control)
        stacked = (
            self.problem.state_map @ self.initial_state
            + self.problem.control_map @ control
        )
        return stacked.reshape(
            self.batch_size,
            self.problem.horizon + 1,
            self.problem.state_dimension,
            1,
        )

    def project(self, control: torch.Tensor) -> torch.Tensor:
        self._validate_control(control)
        lower = self.problem.lower_bound[None, :, None]
        upper = self.problem.upper_bound[None, :, None]
        return torch.maximum(torch.minimum(control, upper), lower)

    def maximum_violation(self, control: torch.Tensor) -> torch.Tensor:
        self._validate_control(control)
        lower = self.problem.lower_bound[None, :, None]
        upper = self.problem.upper_bound[None, :, None]
        violation = torch.maximum(lower - control, control - upper).clamp_min(0)
        return violation.amax(dim=(-2, -1))

    def _validate_control(self, control: torch.Tensor) -> None:
        expected = (self.batch_size, self.problem.control_dimension, 1)
        if control.shape != expected:
            raise ValueError(f"control must have shape {expected}, got {control.shape}.")
        if control.device != self.initial_state.device:
            raise ValueError("control and batch must use the same device.")
        if control.dtype != self.initial_state.dtype:
            raise ValueError("control and batch must use the same dtype.")


class FixedMPCDataset(Dataset):
    """Finite collection of initial-state/reference pairs for one problem."""

    def __init__(self, batch: MPCBatch) -> None:
        self.problem = batch.problem
        self.initial_states = batch.initial_state
        self.reference_states = batch.effective_reference

    def __len__(self) -> int:
        return self.initial_states.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.initial_states[index], self.reference_states[index]

    def collate(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> MPCBatch:
        return collate_mpc_batch(self.problem, samples)


def collate_mpc_batch(
    problem: LinearMPCProblem,
    samples: list[tuple[torch.Tensor, torch.Tensor]],
) -> MPCBatch:
    if not samples:
        raise ValueError("Cannot collate an empty collection.")
    initial_states, reference_states = zip(*samples, strict=True)
    return MPCBatch(
        problem=problem,
        initial_state=torch.stack(initial_states),
        reference_state=torch.stack(reference_states),
    )


def generate_mpc_batch(
    problem: LinearMPCProblem,
    *,
    batch_size: int,
    initial_state_std: tuple[float, ...],
    generator: torch.Generator,
    reference_state_mean: tuple[float, ...] | None = None,
    reference_state_std: tuple[float, ...] | None = None,
) -> MPCBatch:
    """Generate fixed initial-state/reference pairs from one explicit RNG."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if len(initial_state_std) != problem.state_dimension:
        raise ValueError(
            "initial_state_std must have one entry per state dimension."
        )
    if any(value < 0 for value in initial_state_std):
        raise ValueError("initial_state_std entries must be nonnegative.")
    standard_deviation = problem.dynamics.new_tensor(initial_state_std)[None, :, None]
    initial_state = torch.randn(
        batch_size,
        problem.state_dimension,
        1,
        device=problem.dynamics.device,
        dtype=problem.dynamics.dtype,
        generator=generator,
    ) * standard_deviation
    if reference_state_mean is None:
        reference_mean = problem.dynamics.new_zeros(problem.state_dimension)
    else:
        if len(reference_state_mean) != problem.state_dimension:
            raise ValueError(
                "reference_state_mean must have one entry per state dimension."
            )
        reference_mean = problem.dynamics.new_tensor(reference_state_mean)
    if reference_state_std is None:
        reference_std = problem.dynamics.new_zeros(problem.state_dimension)
    else:
        if len(reference_state_std) != problem.state_dimension:
            raise ValueError(
                "reference_state_std must have one entry per state dimension."
            )
        if any(value < 0 for value in reference_state_std):
            raise ValueError("reference_state_std entries must be nonnegative.")
        reference_std = problem.dynamics.new_tensor(reference_state_std)
    reference_state = reference_mean[None, :, None] + torch.randn(
        batch_size,
        problem.state_dimension,
        1,
        device=problem.dynamics.device,
        dtype=problem.dynamics.dtype,
        generator=generator,
    ) * reference_std[None, :, None]
    return MPCBatch(
        problem=problem,
        initial_state=initial_state,
        reference_state=reference_state,
    )
