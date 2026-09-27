"""Episode-preserving oracle MPC datasets collected from closed-loop rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from l2o.models import OptimizerFeatureScales

from .mpc import LinearMPCProblem, MPCBatch
from .mpc_oracles import OracleMPCBatch


ROLLOUT_DATASET_SCHEMA_VERSION = 1


class FixedOracleMPCRolloutDataset(Dataset):
    """Flatten complete episodes into labelled QPs without losing provenance."""

    def __init__(
        self,
        *,
        problem: LinearMPCProblem,
        qp_states: torch.Tensor,
        reference_states: torch.Tensor,
        optimal_objectives: torch.Tensor,
        optimal_controls: torch.Tensor,
    ) -> None:
        expected_state_tail = (problem.state_dimension, 1)
        expected_control_tail = (problem.control_dimension, 1)
        if qp_states.ndim != 4 or qp_states.shape[2:] != expected_state_tail:
            raise ValueError(
                "qp_states must have shape "
                f"[episodes, time, {problem.state_dimension}, 1]."
            )
        episodes, control_horizon = qp_states.shape[:2]
        if episodes <= 0 or control_horizon <= 0:
            raise ValueError("At least one episode and control step are required.")
        if reference_states.shape != (
            episodes,
            problem.state_dimension,
            1,
        ):
            raise ValueError(
                "reference_states must have shape "
                f"[{episodes}, {problem.state_dimension}, 1]."
            )
        if optimal_objectives.shape != (episodes, control_horizon):
            raise ValueError(
                "optimal_objectives must have shape "
                f"[{episodes}, {control_horizon}]."
            )
        if optimal_controls.shape != (
            episodes,
            control_horizon,
            *expected_control_tail,
        ):
            raise ValueError(
                "optimal_controls must have shape "
                f"[{episodes}, {control_horizon}, "
                f"{problem.control_dimension}, 1]."
            )
        tensors = (
            qp_states,
            reference_states,
            optimal_objectives,
            optimal_controls,
        )
        if any(tensor.device != problem.dynamics.device for tensor in tensors):
            raise ValueError("Dataset tensors and problem must share a device.")
        if any(tensor.dtype != problem.dynamics.dtype for tensor in tensors):
            raise ValueError("Dataset tensors and problem must share a dtype.")
        if not all(torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError("Dataset tensors must be finite.")

        self.problem = problem
        self.qp_states = qp_states
        self.reference_states = reference_states
        self.optimal_objectives = optimal_objectives
        self.optimal_controls = optimal_controls
        self.episode_count = episodes
        self.control_horizon = control_horizon

    def __len__(self) -> int:
        return self.episode_count * self.control_horizon

    def episode_and_time(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return divmod(index, self.control_horizon)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        episode, time = self.episode_and_time(index)
        return (
            self.qp_states[episode, time],
            self.reference_states[episode],
            self.optimal_objectives[episode, time],
        )

    def collate(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> OracleMPCBatch:
        if not samples:
            raise ValueError("Cannot collate an empty collection.")
        states, references, objectives = zip(*samples, strict=True)
        return OracleMPCBatch(
            mpc=MPCBatch(
                problem=self.problem,
                initial_state=torch.stack(states),
                reference_state=torch.stack(references),
            ),
            optimal_objective=torch.stack(objectives),
        )


def dataset_from_rollout_payload(
    payload: dict[str, Any],
    *,
    problem: LinearMPCProblem,
) -> FixedOracleMPCRolloutDataset:
    """Validate a serialized rollout payload and expose its training QPs."""

    if int(payload.get("schema_version", -1)) != ROLLOUT_DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported rollout dataset schema version.")
    metadata = payload.get("metadata")
    tensors = payload.get("tensors")
    if not isinstance(metadata, dict) or not isinstance(tensors, dict):
        raise ValueError("Rollout payload must contain metadata and tensors.")
    if int(metadata.get("prediction_horizon", -1)) != problem.horizon:
        raise ValueError("Dataset and problem prediction horizons do not match.")
    if int(metadata.get("state_dimension", -1)) != problem.state_dimension:
        raise ValueError("Dataset and problem state dimensions do not match.")
    if int(metadata.get("input_dimension", -1)) != problem.input_dimension:
        raise ValueError("Dataset and problem input dimensions do not match.")
    required = (
        "qp_states",
        "reference_states",
        "oracle_objectives",
        "oracle_controls",
    )
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"Rollout payload is missing tensors: {missing}.")
    return FixedOracleMPCRolloutDataset(
        problem=problem,
        qp_states=tensors["qp_states"].to(problem.dynamics),
        reference_states=tensors["reference_states"].to(problem.dynamics),
        optimal_objectives=tensors["oracle_objectives"].to(problem.dynamics),
        optimal_controls=tensors["oracle_controls"].to(problem.dynamics),
    )


def load_rollout_dataset(
    path: Path,
    *,
    problem: LinearMPCProblem,
    map_location: str | torch.device = "cpu",
) -> tuple[FixedOracleMPCRolloutDataset, dict[str, Any]]:
    """Load one saved split and return both its dataset and complete payload."""

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Rollout dataset file must contain a dictionary.")
    return dataset_from_rollout_payload(payload, problem=problem), payload


def estimate_rollout_feature_scales(
    dataset: FixedOracleMPCRolloutDataset,
    *,
    quantile: float = 0.95,
) -> OptimizerFeatureScales:
    """Estimate fixed robust group scales from training QPs only.

    The iterate scale is the largest feasible input magnitude. Objective and
    gradient scales are the requested quantiles of their zero-start magnitudes
    over the complete rollout dataset.
    """

    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must lie in (0, 1].")
    problem = dataset.problem
    flat_states = dataset.qp_states.reshape(
        len(dataset),
        problem.state_dimension,
        1,
    )
    flat_references = dataset.reference_states[:, None].expand(
        -1,
        dataset.control_horizon,
        -1,
        -1,
    ).reshape_as(flat_states)
    batch = MPCBatch(
        problem=problem,
        initial_state=flat_states,
        reference_state=flat_references,
    )
    zero = batch.initial_control()
    objective_magnitude = batch.objective(zero).abs()
    gradient_magnitude = torch.linalg.vector_norm(
        batch.gradient(zero),
        ord=float("inf"),
        dim=(-2, -1),
    )
    level = objective_magnitude.new_tensor(quantile)
    iterate_scale = float(
        torch.maximum(
            problem.lower_bound.abs(),
            problem.upper_bound.abs(),
        ).max()
    )
    objective_scale = float(torch.quantile(objective_magnitude, level))
    gradient_scale = float(torch.quantile(gradient_magnitude, level))
    return OptimizerFeatureScales(
        iterate=iterate_scale,
        objective=objective_scale,
        gradient=gradient_scale,
    )
