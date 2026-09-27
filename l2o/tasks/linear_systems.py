"""Validated least-squares tasks for the augmented-NAG experiment."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LinearSystemDistribution:
    """Perturbations around one nominal square linear system."""

    matrix_noise_std: float = 1.0
    rhs_noise_std: float = 0.2
    initial_point_std: float = 1e-4

    def __post_init__(self) -> None:
        for name in ("matrix_noise_std", "rhs_noise_std", "initial_point_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative.")


@dataclass(frozen=True)
class LinearSystemBatch:
    r"""A batch of objectives ``f_i(x) = ||A_i x - b_i||_2^2``."""

    matrix: torch.Tensor
    rhs: torch.Tensor
    initial_point: torch.Tensor

    def __post_init__(self) -> None:
        if self.matrix.ndim != 3:
            raise ValueError("matrix must have shape [batch, rows, dimension].")
        batch_size, rows, dimension = self.matrix.shape
        if rows != dimension:
            raise ValueError("The minimal NAG experiment requires square matrices.")
        if self.rhs.shape not in ((batch_size, rows), (batch_size, rows, 1)):
            raise ValueError("rhs must have shape [batch, rows] or [batch, rows, 1].")
        if self.initial_point.shape not in (
            (batch_size, dimension),
            (batch_size, dimension, 1),
        ):
            raise ValueError(
                "initial_point must have shape [batch, dimension] "
                "or [batch, dimension, 1]."
            )
        tensors = (self.matrix, self.rhs, self.initial_point)
        if any(tensor.device != self.matrix.device for tensor in tensors):
            raise ValueError("All batch tensors must use the same device.")
        if any(tensor.dtype != self.matrix.dtype for tensor in tensors):
            raise ValueError("All batch tensors must use the same dtype.")
        if not all(torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError("Linear-system batch contains nonfinite values.")

    @property
    def batch_size(self) -> int:
        return self.matrix.shape[0]

    @property
    def dimension(self) -> int:
        return self.matrix.shape[2]

    @property
    def rhs_column(self) -> torch.Tensor:
        return self.rhs.reshape(self.batch_size, -1, 1)

    @property
    def initial_point_column(self) -> torch.Tensor:
        return self.initial_point.reshape(self.batch_size, self.dimension, 1)

    def residual(self, iterate: torch.Tensor) -> torch.Tensor:
        self._validate_iterate(iterate)
        return self.matrix @ iterate - self.rhs_column

    def objective(self, iterate: torch.Tensor) -> torch.Tensor:
        residual = self.residual(iterate)
        return residual.square().sum(dim=(-2, -1))

    def gradient(self, iterate: torch.Tensor) -> torch.Tensor:
        residual = self.residual(iterate)
        return 2.0 * self.matrix.mT @ residual

    def spectral_parameters(
        self,
        *,
        rank_tolerance: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return strong convexity, smoothness, and condition number per task."""

        singular_values = torch.linalg.svdvals(self.matrix)
        sigma_max = singular_values[:, 0]
        sigma_min = singular_values[:, -1]
        if rank_tolerance is None:
            rank_tolerance = (
                torch.finfo(self.matrix.dtype).eps
                * self.dimension
                * sigma_max.max().item()
            )
        if torch.any(sigma_min <= rank_tolerance):
            raise ValueError(
                "NAG tuning requires every task matrix to have full numerical rank."
            )
        strong_convexity = 2.0 * sigma_min.square()
        smoothness = 2.0 * sigma_max.square()
        condition_number = smoothness / strong_convexity
        return strong_convexity, smoothness, condition_number

    def _validate_iterate(self, iterate: torch.Tensor) -> None:
        expected = (self.batch_size, self.dimension, 1)
        if iterate.shape != expected:
            raise ValueError(f"iterate must have shape {expected}, got {iterate.shape}.")
        if iterate.device != self.matrix.device or iterate.dtype != self.matrix.dtype:
            raise ValueError("iterate must match batch device and dtype.")


class FixedLinearSystemDataset(Dataset):
    """Finite, immutable collection of pre-generated linear-system tasks."""

    def __init__(self, batch: LinearSystemBatch) -> None:
        self.matrix = batch.matrix
        self.rhs = batch.rhs.reshape(batch.batch_size, batch.dimension)
        self.initial_point = batch.initial_point_column

    def __len__(self) -> int:
        return self.matrix.shape[0]

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.matrix[index], self.rhs[index], self.initial_point[index]


def collate_linear_system_batch(
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> LinearSystemBatch:
    """Collate finite task samples into the rollout's validated batch type."""

    if not samples:
        raise ValueError("Cannot collate an empty collection.")
    matrices, right_hand_sides, initial_points = zip(*samples, strict=True)
    return LinearSystemBatch(
        matrix=torch.stack(matrices),
        rhs=torch.stack(right_hand_sides),
        initial_point=torch.stack(initial_points),
    )


def generate_linear_system_batch(
    nominal_matrix: torch.Tensor,
    nominal_rhs: torch.Tensor,
    *,
    batch_size: int,
    distribution: LinearSystemDistribution,
    generator: torch.Generator,
) -> LinearSystemBatch:
    """Generate a fixed batch using only the supplied random generator."""

    if nominal_matrix.ndim != 2 or nominal_matrix.shape[0] != nominal_matrix.shape[1]:
        raise ValueError("nominal_matrix must be square.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    dimension = nominal_matrix.shape[0]
    nominal_rhs = nominal_rhs.reshape(-1)
    if nominal_rhs.shape[0] != dimension:
        raise ValueError("nominal_rhs dimension does not match nominal_matrix.")
    if nominal_rhs.device != nominal_matrix.device:
        raise ValueError("nominal_matrix and nominal_rhs must share a device.")
    if nominal_rhs.dtype != nominal_matrix.dtype:
        raise ValueError("nominal_matrix and nominal_rhs must share a dtype.")

    noise_options = {
        "device": nominal_matrix.device,
        "dtype": nominal_matrix.dtype,
        "generator": generator,
    }
    matrix = nominal_matrix.unsqueeze(0).expand(batch_size, -1, -1).clone()
    matrix = matrix + distribution.matrix_noise_std * torch.randn(
        batch_size, dimension, dimension, **noise_options
    )
    rhs = nominal_rhs.unsqueeze(0).expand(batch_size, -1).clone()
    rhs = rhs + distribution.rhs_noise_std * torch.randn(
        batch_size, dimension, **noise_options
    )
    initial_point = distribution.initial_point_std * torch.randn(
        batch_size, dimension, 1, **noise_options
    )
    return LinearSystemBatch(matrix, rhs, initial_point)
