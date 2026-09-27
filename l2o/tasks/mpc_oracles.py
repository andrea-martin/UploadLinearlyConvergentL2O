"""MPC batches annotated with fixed high-accuracy objective references."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .mpc import LinearMPCProblem, MPCBatch


@dataclass(frozen=True)
class OracleMPCBatch:
    """An MPC batch plus detached per-task optimal objective values."""

    mpc: MPCBatch
    optimal_objective: torch.Tensor

    def __post_init__(self) -> None:
        expected = (self.mpc.batch_size,)
        if self.optimal_objective.shape != expected:
            raise ValueError(
                f"optimal_objective must have shape {expected}, "
                f"got {self.optimal_objective.shape}."
            )
        if self.optimal_objective.device != self.mpc.initial_state.device:
            raise ValueError("optimal_objective and MPC tasks must share a device.")
        if self.optimal_objective.dtype != self.mpc.initial_state.dtype:
            raise ValueError("optimal_objective and MPC tasks must share a dtype.")
        if not torch.isfinite(self.optimal_objective).all():
            raise ValueError("optimal_objective must be finite.")
        if torch.any(self.initial_objective_gap <= 0):
            raise ValueError(
                "Every oracle objective must be below the zero-start objective."
            )

    @property
    def batch_size(self) -> int:
        return self.mpc.batch_size

    @property
    def initial_objective_gap(self) -> torch.Tensor:
        initial = self.mpc.initial_control()
        return self.mpc.objective(initial) - self.optimal_objective


class FixedOracleMPCDataset(Dataset):
    """Fixed initial-state/reference/oracle tuples for one MPC problem."""

    def __init__(self, batch: OracleMPCBatch) -> None:
        self.problem = batch.mpc.problem
        self.initial_states = batch.mpc.initial_state
        self.reference_states = batch.mpc.effective_reference
        self.optimal_objectives = batch.optimal_objective

    def __len__(self) -> int:
        return self.initial_states.shape[0]

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.initial_states[index],
            self.reference_states[index],
            self.optimal_objectives[index],
        )

    def collate(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> OracleMPCBatch:
        if not samples:
            raise ValueError("Cannot collate an empty collection.")
        initial, reference, optimum = zip(*samples, strict=True)
        return OracleMPCBatch(
            mpc=MPCBatch(
                problem=self.problem,
                initial_state=torch.stack(initial),
                reference_state=torch.stack(reference),
            ),
            optimal_objective=torch.stack(optimum),
        )
