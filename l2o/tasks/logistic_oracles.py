"""High-accuracy reference solutions for logistic-regression tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .logistic_regression import BinaryLogisticRegressionTask


@dataclass(frozen=True)
class LogisticOracleSolution:
    parameters: torch.Tensor
    objective: torch.Tensor
    gradient_norm: torch.Tensor
    objective_error_upper_bound: torch.Tensor
    iterations: int
    function_evaluations: int
    scipy_success: bool
    scipy_message: str


def solve_logistic_with_lbfgs(
    task: BinaryLogisticRegressionTask,
    *,
    initial_parameters: torch.Tensor | None = None,
    max_iterations: int = 500,
    gradient_tolerance: float = 1e-9,
) -> LogisticOracleSolution:
    """Solve a strongly convex task using double-precision SciPy L-BFGS-B."""

    from scipy.optimize import minimize

    if task.features.device.type != "cpu" or task.features.dtype != torch.float64:
        raise ValueError("The reference solver requires a float64 CPU task.")
    if max_iterations <= 0 or gradient_tolerance <= 0:
        raise ValueError("Solver limits and tolerances must be positive.")
    initial = (
        task.features.new_zeros(task.dimension, 1)
        if initial_parameters is None
        else initial_parameters.detach().clone()
    )
    task._validate_parameters(initial)

    def objective_and_gradient(flat_parameters: np.ndarray) -> tuple[float, np.ndarray]:
        parameters = torch.from_numpy(flat_parameters).reshape(task.dimension, 1)
        with torch.inference_mode():
            objective, gradient = task.objective_and_gradient(parameters)
        return float(objective), gradient.reshape(-1).numpy().copy()

    result = minimize(
        objective_and_gradient,
        initial.reshape(-1).numpy(),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": max_iterations,
            "gtol": gradient_tolerance,
            "ftol": 1e-15,
            "maxls": 50,
        },
    )
    parameters = torch.from_numpy(np.asarray(result.x)).reshape(task.dimension, 1)
    with torch.inference_mode():
        objective, gradient = task.objective_and_gradient(parameters)
        gradient_norm = torch.linalg.vector_norm(gradient)
    objective_error_upper_bound = gradient_norm.square() / (
        2.0 * task.strong_convexity
    )
    # Strong convexity gives f(x)-f* <= ||grad f(x)||^2/(2 mu). At the
    # double-precision function-change limit this is a more relevant and less
    # brittle reference-quality certificate than SciPy's success flag alone.
    acceptable_objective_error = max(gradient_tolerance, 1e-10)
    if (
        not torch.isfinite(objective)
        or float(objective_error_upper_bound) > acceptable_objective_error
    ):
        raise RuntimeError(
            "L-BFGS-B did not produce an accurate reference: "
            f"success={result.success}, gradient_norm={float(gradient_norm):.3e}, "
            f"objective_error_bound={float(objective_error_upper_bound):.3e}, "
            f"message={result.message}"
        )
    return LogisticOracleSolution(
        parameters=parameters,
        objective=objective,
        gradient_norm=gradient_norm,
        objective_error_upper_bound=objective_error_upper_bound,
        iterations=int(result.nit),
        function_evaluations=int(result.nfev),
        scipy_success=bool(result.success),
        scipy_message=str(result.message),
    )
