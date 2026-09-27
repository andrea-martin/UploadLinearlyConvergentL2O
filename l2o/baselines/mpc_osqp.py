"""High-accuracy OSQP baseline for condensed box-constrained MPC QPs."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy import sparse
import torch

from l2o.tasks import LinearMPCProblem, MPCBatch


@dataclass(frozen=True)
class OSQPMPCResult:
    control: torch.Tensor
    objective: torch.Tensor
    projected_gradient_residual: torch.Tensor
    iterations: tuple[int, ...]
    statuses: tuple[str, ...]
    setup_time_seconds: float
    solve_time_seconds: tuple[float, ...]


@dataclass(frozen=True)
class OSQPSingleResult:
    """One solve from a reusable, pre-factorized OSQP workspace."""

    control: np.ndarray
    iterations: int
    status: str
    wall_time_seconds: float
    internal_run_time_seconds: float


class ReusableOSQPMPCSolver:
    """OSQP workspace whose constant MPC factorization is built only once."""

    def __init__(
        self,
        problem: LinearMPCProblem,
        *,
        absolute_tolerance: float = 1e-6,
        relative_tolerance: float = 1e-6,
        maximum_iterations: int = 100_000,
        polish: bool = False,
    ) -> None:
        try:
            import osqp
        except ImportError as error:
            raise ImportError(
                "The OSQP comparison requires the optional 'osqp' package. "
                "Install requirements-mpc.txt in the project environment."
            ) from error
        if absolute_tolerance <= 0 or relative_tolerance <= 0:
            raise ValueError("OSQP tolerances must be positive.")
        if maximum_iterations <= 0:
            raise ValueError("maximum_iterations must be positive.")
        self.problem = problem
        self.dimension = problem.control_dimension
        hessian = problem.condensed_hessian.detach().cpu().double().numpy()
        lower = problem.lower_bound.detach().cpu().double().numpy()
        upper = problem.upper_bound.detach().cpu().double().numpy()
        self._solver = osqp.OSQP()
        setup_started = time.perf_counter()
        self._solver.setup(
            P=sparse.csc_matrix(np.triu(hessian)),
            q=np.zeros(self.dimension, dtype=np.float64),
            A=sparse.eye(self.dimension, format="csc"),
            l=lower,
            u=upper,
            eps_abs=absolute_tolerance,
            eps_rel=relative_tolerance,
            max_iter=maximum_iterations,
            polishing=polish,
            warm_starting=True,
            verbose=False,
        )
        self.setup_time_seconds = time.perf_counter() - setup_started

    def solve(
        self,
        linear_term: np.ndarray,
        *,
        initial_control: np.ndarray | None = None,
    ) -> OSQPSingleResult:
        """Update ``q``, explicitly initialize OSQP, and solve one QP.

        Supplying ``initial_control=None`` is a reproducible cold start: both
        primal and dual variables are reset to zero, so no state leaks from a
        preceding solve in the reused workspace.
        """

        linear_term = np.asarray(linear_term, dtype=np.float64).reshape(-1)
        if linear_term.shape != (self.dimension,) or not np.isfinite(
            linear_term
        ).all():
            raise ValueError("linear_term has an invalid shape or value.")
        if initial_control is None:
            primal = np.zeros(self.dimension, dtype=np.float64)
        else:
            primal = np.asarray(initial_control, dtype=np.float64).reshape(-1)
            if primal.shape != (self.dimension,) or not np.isfinite(primal).all():
                raise ValueError("initial_control has an invalid shape or value.")
        started = time.perf_counter()
        self._solver.update(q=linear_term)
        self._solver.warm_start(
            x=primal,
            y=np.zeros(self.dimension, dtype=np.float64),
        )
        result = self._solver.solve(raise_error=True)
        wall_time = time.perf_counter() - started
        status = str(result.info.status)
        if result.x is None or status.lower() not in {"solved", "solved inaccurate"}:
            raise RuntimeError(f"OSQP failed with status '{status}'.")
        return OSQPSingleResult(
            control=np.asarray(result.x, dtype=np.float64).copy(),
            iterations=int(result.info.iter),
            status=status,
            wall_time_seconds=wall_time,
            internal_run_time_seconds=float(result.info.run_time),
        )


def solve_mpc_batch_with_osqp(
    batch: MPCBatch,
    *,
    absolute_tolerance: float = 1e-9,
    relative_tolerance: float = 1e-9,
    polish: bool = True,
    maximum_iterations: int = 100_000,
) -> OSQPMPCResult:
    """Solve every condensed QP in ``batch`` to high accuracy with OSQP.

    The Hessian, identity constraint matrix, and their factorization are shared
    across the batch. Only the task-dependent linear term is updated.
    """

    try:
        import osqp
    except ImportError as error:
        raise ImportError(
            "The OSQP comparison requires the optional 'osqp' package. "
            "Install requirements-mpc.txt in the project environment."
        ) from error
    if absolute_tolerance <= 0 or relative_tolerance <= 0:
        raise ValueError("OSQP tolerances must be positive.")
    if maximum_iterations <= 0:
        raise ValueError("maximum_iterations must be positive.")

    problem = batch.problem
    hessian = problem.condensed_hessian.detach().cpu().double().numpy()
    linear_terms = (
        batch.linear_term.detach().cpu().double().squeeze(-1).numpy()
    )
    lower = problem.lower_bound.detach().cpu().double().numpy()
    upper = problem.upper_bound.detach().cpu().double().numpy()
    dimension = problem.control_dimension

    quadratic_matrix = sparse.csc_matrix(np.triu(hessian))
    constraint_matrix = sparse.eye(dimension, format="csc")
    solver = osqp.OSQP()
    setup_started = time.perf_counter()
    solver.setup(
        P=quadratic_matrix,
        q=linear_terms[0],
        A=constraint_matrix,
        l=lower,
        u=upper,
        eps_abs=absolute_tolerance,
        eps_rel=relative_tolerance,
        max_iter=maximum_iterations,
        polishing=polish,
        warm_starting=False,
        verbose=False,
    )
    setup_time = time.perf_counter() - setup_started

    solutions: list[np.ndarray] = []
    iterations: list[int] = []
    statuses: list[str] = []
    solve_times: list[float] = []
    for index, linear_term in enumerate(linear_terms):
        if index:
            solver.update(q=linear_term)
        solve_started = time.perf_counter()
        result = solver.solve(raise_error=True)
        solve_times.append(time.perf_counter() - solve_started)
        status = str(result.info.status)
        statuses.append(status)
        iterations.append(int(result.info.iter))
        if result.x is None or status.lower() not in {"solved", "solved inaccurate"}:
            raise RuntimeError(
                f"OSQP failed on task {index} with status '{status}'."
            )
        solutions.append(np.asarray(result.x, dtype=np.float64))

    control = torch.as_tensor(
        np.stack(solutions),
        dtype=batch.initial_state.dtype,
        device=batch.initial_state.device,
    ).unsqueeze(-1)
    step = 1.0 / problem.smoothness
    residual = torch.linalg.vector_norm(
        control - batch.project(control - step * batch.gradient(control)),
        dim=(-2, -1),
    )
    return OSQPMPCResult(
        control=control,
        objective=batch.objective(control),
        projected_gradient_residual=residual,
        iterations=tuple(iterations),
        statuses=tuple(statuses),
        setup_time_seconds=setup_time,
        solve_time_seconds=tuple(solve_times),
    )
