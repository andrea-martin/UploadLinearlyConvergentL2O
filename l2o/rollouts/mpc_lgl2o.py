"""Exact-objective loss guard for a nondecaying learned MPC/PGD proposal."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from l2o.models import (
    ConstantRecurrentAugmentation,
    OptimizerFeatureScales,
    build_optimizer_features,
)
from l2o.tasks import MPCBatch


@dataclass(frozen=True)
class MPCLGL2ORolloutResult:
    """Feasible trajectory, both proposal losses, and per-QP guard choices."""

    final_control: torch.Tensor
    final_state: object
    control_history: torch.Tensor
    objective_history: torch.Tensor
    learned_candidate_objective_history: torch.Tensor
    fallback_objective_history: torch.Tensor
    learned_selected_history: torch.Tensor
    maximum_violation_history: torch.Tensor

    @property
    def learned_selection_fraction(self) -> torch.Tensor:
        return self.learned_selected_history.to(
            dtype=self.objective_history.dtype
        ).mean()


def rollout_mpc_lgl2o(
    batch: MPCBatch,
    *,
    horizon: int,
    model: ConstantRecurrentAugmentation,
    normalize_features: bool = False,
    feature_scales: OptimizerFeatureScales | None = None,
    initial_control: torch.Tensor | None = None,
) -> MPCLGL2ORolloutResult:
    r"""Guard the same nondecaying learned PGD proposal against PGD.

    From the *accepted* current point, form the PGD fallback
    ``z = project(u - grad f(u)/L)`` and the learned proposal
    ``y = project(z + v_theta(u, f(u), grad f(u), state))``. Select ``y``
    only when its exact QP objective is strictly below ``f(z)``; ties use
    PGD. The recurrent state advances even if the proposal is rejected.

    The guard ensures per-step objective dominance over the fallback from
    the same accepted point, not pathwise dominance over an independent PGD
    rollout. The comparison costs two candidate objective evaluations.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    dimension = batch.problem.control_dimension
    if model.direction_network.input_size != 2 * dimension + 1:
        raise ValueError("Model input dimension does not match the QP.")
    if model.direction_network.output_size != dimension:
        raise ValueError("Model output dimension does not match the QP.")

    current = (
        batch.initial_control()
        if initial_control is None
        else batch.project(initial_control)
    )
    state = model.initial_state(batch.batch_size, reference=current)
    step = 1.0 / batch.problem.smoothness
    controls = [current]
    objectives = [batch.objective(current)]
    violations = [batch.maximum_violation(current)]
    candidate_objectives = []
    fallback_objectives = []
    selections = []

    for iteration in range(horizon):
        objective = objectives[-1]
        gradient = batch.gradient(current)
        fallback = batch.project(current - step * gradient)
        features = build_optimizer_features(
            current,
            objective,
            gradient,
            normalize=normalize_features,
            feature_scales=feature_scales,
        )
        correction, state = model(features, state, iteration)
        if correction.shape != (batch.batch_size, dimension):
            raise ValueError("Model correction shape does not match the QP batch.")
        if not torch.isfinite(correction).all():
            raise ValueError("Model correction must be finite.")
        candidate = batch.project(fallback + correction.unsqueeze(-1))
        candidate_objective = batch.objective(candidate)
        fallback_objective = batch.objective(fallback)
        selected = candidate_objective < fallback_objective
        current = torch.where(selected[:, None, None], candidate, fallback)
        accepted_objective = torch.where(
            selected, candidate_objective, fallback_objective
        )

        controls.append(current)
        objectives.append(accepted_objective)
        violations.append(batch.maximum_violation(current))
        candidate_objectives.append(candidate_objective)
        fallback_objectives.append(fallback_objective)
        selections.append(selected)

    return MPCLGL2ORolloutResult(
        final_control=current,
        final_state=state,
        control_history=torch.stack(controls),
        objective_history=torch.stack(objectives),
        learned_candidate_objective_history=torch.stack(candidate_objectives),
        fallback_objective_history=torch.stack(fallback_objectives),
        learned_selected_history=torch.stack(selections),
        maximum_violation_history=torch.stack(violations),
    )
