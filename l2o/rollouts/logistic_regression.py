"""Gradient and accelerated-gradient baselines for logistic regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from l2o.tasks.logistic_regression import BinaryLogisticRegressionTask


@dataclass(frozen=True)
class LogisticRolloutResult:
    method: str
    final_parameters: torch.Tensor
    objective_history: torch.Tensor
    gradient_norm_history: torch.Tensor


def rollout_logistic_first_order(
    task: BinaryLogisticRegressionTask,
    *,
    iterations: int,
    method: Literal["gd", "nag"],
    initial_parameters: torch.Tensor | None = None,
    smoothness: float | torch.Tensor | None = None,
) -> LogisticRolloutResult:
    """Run full-batch GD or strongly-convex NAG with a safe fixed step."""

    if iterations <= 0:
        raise ValueError("iterations must be positive.")
    if method not in {"gd", "nag"}:
        raise ValueError("method must be 'gd' or 'nag'.")
    current = (
        task.features.new_zeros(task.dimension, 1)
        if initial_parameters is None
        else initial_parameters.clone()
    )
    task._validate_parameters(current)
    previous = current.clone()
    smoothness_tensor = (
        task.smoothness_upper_bound
        if smoothness is None
        else task.features.new_tensor(smoothness)
    )
    if smoothness_tensor.ndim != 0 or not torch.isfinite(smoothness_tensor):
        raise ValueError("smoothness must be one finite scalar.")
    if float(smoothness_tensor) < task.strong_convexity:
        raise ValueError("smoothness cannot be below strong convexity.")
    step = 1.0 / smoothness_tensor
    momentum = (
        (
            torch.sqrt(smoothness_tensor)
            - smoothness_tensor.new_tensor(task.strong_convexity).sqrt()
        )
        / (
            torch.sqrt(smoothness_tensor)
            + smoothness_tensor.new_tensor(task.strong_convexity).sqrt()
        )
        if method == "nag"
        else smoothness_tensor.new_zeros(())
    )
    initial_objective, initial_gradient = task.objective_and_gradient(current)
    objectives = [initial_objective]
    gradient_norms = [torch.linalg.vector_norm(initial_gradient)]
    for _ in range(iterations):
        evaluation_point = current + momentum * (current - previous)
        _, gradient = task.objective_and_gradient(evaluation_point)
        previous, current = current, evaluation_point - step * gradient
        current_objective, current_gradient = task.objective_and_gradient(current)
        objectives.append(current_objective)
        gradient_norms.append(torch.linalg.vector_norm(current_gradient))
    return LogisticRolloutResult(
        method=method,
        final_parameters=current,
        objective_history=torch.stack(objectives),
        gradient_norm_history=torch.stack(gradient_norms),
    )
