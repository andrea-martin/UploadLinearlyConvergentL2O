"""Strongly convex full-batch logistic-regression tasks."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from itertools import combinations
from pathlib import Path
import struct

import torch
from torch.utils.data import Dataset

from l2o.reproducibility import make_generator
from l2o.splits import SplitIndices


EVEN_DIGITS = (0, 2, 4, 6, 8)


@dataclass(frozen=True)
class LogisticSpectralConstants:
    """Global curvature constants for one regularized logistic task family."""

    strong_convexity: float
    smoothness: float
    gram_largest_eigenvalue: float

    @property
    def condition_number(self) -> float:
        return self.smoothness / self.strong_convexity


@dataclass(frozen=True)
class BinaryLogisticRegressionTask:
    r"""Regularized objective on fixed features and labels in ``{-1, +1}``.

    The intercept is treated as an ordinary feature and is regularized. Thus
    ``l2_regularization > 0`` makes the complete objective strongly convex.
    """

    features: torch.Tensor
    labels: torch.Tensor
    l2_regularization: float

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[0] <= 0:
            raise ValueError("features must have shape [samples, dimension].")
        if self.labels.shape != (self.features.shape[0],):
            raise ValueError("labels must contain one value per sample.")
        if self.labels.device != self.features.device:
            raise ValueError("features and labels must share a device.")
        if self.labels.dtype != self.features.dtype:
            raise ValueError("features and labels must share a dtype.")
        if not torch.isfinite(self.features).all() or not torch.isfinite(
            self.labels
        ).all():
            raise ValueError("features and labels must be finite.")
        if not torch.all((self.labels == -1) | (self.labels == 1)):
            raise ValueError("labels must take values only in {-1, +1}.")
        if self.l2_regularization <= 0:
            raise ValueError("l2_regularization must be positive.")

    @property
    def sample_count(self) -> int:
        return self.features.shape[0]

    @property
    def dimension(self) -> int:
        return self.features.shape[1]

    @property
    def strong_convexity(self) -> float:
        return float(self.l2_regularization)

    @property
    def smoothness_upper_bound(self) -> torch.Tensor:
        # lambda_max(X^T X / N) <= trace(X^T X / N).
        mean_squared_row_norm = self.features.square().sum(dim=1).mean()
        return 0.25 * mean_squared_row_norm + self.l2_regularization

    def _validate_parameters(self, parameters: torch.Tensor) -> None:
        if parameters.shape != (self.dimension, 1):
            raise ValueError(
                f"parameters must have shape {(self.dimension, 1)}, "
                f"got {tuple(parameters.shape)}."
            )
        if parameters.device != self.features.device:
            raise ValueError("parameters and task must share a device.")
        if parameters.dtype != self.features.dtype:
            raise ValueError("parameters and task must share a dtype.")
        if not torch.isfinite(parameters).all():
            raise ValueError("parameters must be finite.")

    def objective_and_gradient(
        self, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate loss and gradient while reusing the computed margins."""

        self._validate_parameters(parameters)
        margins = self.labels[:, None] * (self.features @ parameters)
        data_loss = torch.nn.functional.softplus(-margins).mean()
        regularizer = 0.5 * self.l2_regularization * parameters.square().sum()
        weights = -self.labels[:, None] * torch.sigmoid(-margins)
        gradient = (
            self.features.mT @ weights / self.sample_count
            + self.l2_regularization * parameters
        )
        return data_loss + regularizer, gradient

    def objective(self, parameters: torch.Tensor) -> torch.Tensor:
        self._validate_parameters(parameters)
        margins = self.labels[:, None] * (self.features @ parameters)
        return (
            torch.nn.functional.softplus(-margins).mean()
            + 0.5 * self.l2_regularization * parameters.square().sum()
        )

    def gradient(self, parameters: torch.Tensor) -> torch.Tensor:
        return self.objective_and_gradient(parameters)[1]


@dataclass(frozen=True)
class BatchedLogisticTask:
    """A batch of label tasks sharing one full feature matrix."""

    features: torch.Tensor
    labels: torch.Tensor
    l2_regularization: float
    task_indices: torch.Tensor

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[0] <= 0:
            raise ValueError("features must have shape [samples, dimension].")
        if self.labels.ndim != 2 or self.labels.shape[1] != self.features.shape[0]:
            raise ValueError("labels must have shape [batch, samples].")
        if self.task_indices.shape != (self.labels.shape[0],):
            raise ValueError("task_indices must contain one index per task.")
        if self.features.device != self.labels.device:
            raise ValueError("features and labels must share a device.")
        if self.features.dtype != self.labels.dtype:
            raise ValueError("features and labels must share a dtype.")
        if self.task_indices.device != self.features.device:
            raise ValueError("task_indices and features must share a device.")
        if not torch.all((self.labels == -1) | (self.labels == 1)):
            raise ValueError("labels must take values only in {-1, +1}.")
        if self.l2_regularization <= 0:
            raise ValueError("l2_regularization must be positive.")

    @property
    def batch_size(self) -> int:
        return self.labels.shape[0]

    @property
    def sample_count(self) -> int:
        return self.features.shape[0]

    @property
    def dimension(self) -> int:
        return self.features.shape[1]

    def initial_parameters(self) -> torch.Tensor:
        return self.features.new_zeros(self.batch_size, self.dimension, 1)

    def _validate_parameters(self, parameters: torch.Tensor) -> None:
        expected = (self.batch_size, self.dimension, 1)
        if parameters.shape != expected:
            raise ValueError(
                f"parameters must have shape {expected}, got {tuple(parameters.shape)}."
            )
        if parameters.device != self.features.device:
            raise ValueError("parameters and task must share a device.")
        if parameters.dtype != self.features.dtype:
            raise ValueError("parameters and task must share a dtype.")
        if not torch.isfinite(parameters).all():
            raise ValueError("parameters must be finite.")

    def _margins(self, parameters: torch.Tensor) -> torch.Tensor:
        self._validate_parameters(parameters)
        predictions = (self.features @ parameters.squeeze(-1).mT).mT
        return self.labels * predictions

    def objective_and_gradient(
        self, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        margins = self._margins(parameters)
        data_loss = torch.nn.functional.softplus(-margins).mean(dim=1)
        flat_parameters = parameters.squeeze(-1)
        regularizer = 0.5 * self.l2_regularization * flat_parameters.square().sum(
            dim=1
        )
        weights = -self.labels * torch.sigmoid(-margins)
        gradient = (
            weights @ self.features / self.sample_count
            + self.l2_regularization * flat_parameters
        )
        return data_loss + regularizer, gradient.unsqueeze(-1)

    def objective(self, parameters: torch.Tensor) -> torch.Tensor:
        margins = self._margins(parameters)
        data_loss = torch.nn.functional.softplus(-margins).mean(dim=1)
        regularizer = 0.5 * self.l2_regularization * parameters.square().sum(
            dim=(1, 2)
        )
        return data_loss + regularizer

    def gradient(self, parameters: torch.Tensor) -> torch.Tensor:
        return self.objective_and_gradient(parameters)[1]


@dataclass(frozen=True)
class MNISTBalancedPartitionFamily:
    """Memory-efficient family sharing features across digit partitions."""

    features: torch.Tensor
    digits: torch.Tensor
    l2_regularization: float
    partitions: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[0] <= 0:
            raise ValueError("features must have shape [samples, dimension].")
        if self.digits.shape != (self.features.shape[0],):
            raise ValueError("digits must contain one value per feature row.")
        if self.digits.device != self.features.device:
            raise ValueError("features and digits must share a device.")
        if self.digits.dtype != torch.uint8:
            raise ValueError("digits must use uint8 storage.")
        if torch.any(self.digits > 9):
            raise ValueError("digits must lie in {0, ..., 9}.")
        if self.l2_regularization <= 0:
            raise ValueError("l2_regularization must be positive.")
        if not self.partitions:
            raise ValueError("At least one digit partition is required.")
        if len(set(self.partitions)) != len(self.partitions):
            raise ValueError("Digit partitions must be unique.")
        for partition in self.partitions:
            if len(partition) != 5 or tuple(sorted(set(partition))) != partition:
                raise ValueError("Each positive partition must contain five unique digits.")
            if partition[0] != 0 or partition[-1] > 9:
                raise ValueError(
                    "Canonical partitions must contain 0 and digits in {0, ..., 9}."
                )

    def __len__(self) -> int:
        return len(self.partitions)

    def task(self, index: int) -> BinaryLogisticRegressionTask:
        positive_digits = self.partitions[index]
        lookup = self.features.new_full((10,), -1.0)
        lookup[list(positive_digits)] = 1.0
        labels = lookup[self.digits.to(torch.long)]
        return BinaryLogisticRegressionTask(
            features=self.features,
            labels=labels,
            l2_regularization=self.l2_regularization,
        )

    def batch(self, indices: list[int] | tuple[int, ...]) -> BatchedLogisticTask:
        if not indices:
            raise ValueError("Cannot build an empty task batch.")
        if any(index < 0 or index >= len(self) for index in indices):
            raise IndexError("A task index lies outside the partition family.")
        lookups = self.features.new_full((len(indices), 10), -1.0)
        for row, index in enumerate(indices):
            lookups[row, list(self.partitions[index])] = 1.0
        labels = lookups[:, self.digits.to(torch.long)]
        return BatchedLogisticTask(
            features=self.features,
            labels=labels,
            l2_regularization=self.l2_regularization,
            task_indices=torch.tensor(
                indices, device=self.features.device, dtype=torch.long
            ),
        )

    def identifier(self, index: int) -> str:
        positive = "".join(str(digit) for digit in self.partitions[index])
        negative = "".join(
            str(digit)
            for digit in range(10)
            if digit not in self.partitions[index]
        )
        return f"{positive}_vs_{negative}"


def balanced_digit_partitions() -> tuple[tuple[int, ...], ...]:
    """Enumerate the 126 five-versus-five partitions modulo label reversal."""

    return tuple((0, *remaining) for remaining in combinations(range(1, 10), 4))


def make_balanced_partition_splits(
    *,
    seed: int,
    train_size: int = 88,
    validation_size: int = 19,
    test_size: int = 19,
    forced_test_partition: tuple[int, ...] = EVEN_DIGITS,
) -> SplitIndices:
    """Split partition indices while forcing a named task into the test set."""

    partitions = balanced_digit_partitions()
    if min(train_size, validation_size, test_size) <= 0:
        raise ValueError("All task split sizes must be positive.")
    if train_size + validation_size + test_size != len(partitions):
        raise ValueError("Task split sizes must exhaust all balanced partitions.")
    forced = tuple(sorted(forced_test_partition))
    if forced not in partitions:
        raise ValueError("forced_test_partition must be a canonical five-digit set.")
    forced_index = partitions.index(forced)
    remaining = [index for index in range(len(partitions)) if index != forced_index]
    order = torch.randperm(
        len(remaining), generator=make_generator(seed)
    ).tolist()
    shuffled = [remaining[position] for position in order]
    validation_end = train_size + validation_size
    return SplitIndices(
        train=tuple(shuffled[:train_size]),
        validation=tuple(shuffled[train_size:validation_end]),
        test=(forced_index, *shuffled[validation_end:]),
    )


def exact_logistic_spectral_constants(
    features: torch.Tensor,
    *,
    l2_regularization: float,
) -> LogisticSpectralConstants:
    r"""Compute ``mu=lambda`` and the tight global bound ``L``.

    The logistic Hessian satisfies
    ``H(w) <= X.T X / (4 N) + lambda I``. The largest eigenvalue of the
    feature Gram matrix is computed directly, avoiding a loose trace bound.
    """

    if features.ndim != 2 or features.shape[0] <= 0:
        raise ValueError("features must have shape [samples, dimension].")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("features must be finite and floating point.")
    if l2_regularization <= 0:
        raise ValueError("l2_regularization must be positive.")
    normalized_gram = features.mT @ features / features.shape[0]
    largest = torch.linalg.eigvalsh(normalized_gram)[-1]
    smoothness = 0.25 * largest + l2_regularization
    return LogisticSpectralConstants(
        strong_convexity=float(l2_regularization),
        smoothness=float(smoothness),
        gram_largest_eigenvalue=float(largest),
    )


def read_mnist_images(path: Path) -> torch.Tensor:
    """Read one gzip-compressed MNIST IDX image file as uint8."""

    with gzip.open(path, "rb") as stream:
        magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
        if magic != 2051 or min(count, rows, columns) <= 0:
            raise ValueError("Invalid MNIST image IDX header.")
        payload = stream.read()
    expected = count * rows * columns
    if len(payload) != expected:
        raise ValueError("MNIST image payload has an unexpected size.")
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(
        count, rows, columns
    )


def read_mnist_labels(path: Path) -> torch.Tensor:
    """Read one gzip-compressed MNIST IDX label file as uint8."""

    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        if magic != 2049 or count <= 0:
            raise ValueError("Invalid MNIST label IDX header.")
        payload = stream.read()
    if len(payload) != count:
        raise ValueError("MNIST label payload has an unexpected size.")
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()


def build_mnist_even_odd_task(
    *,
    image_path: Path,
    label_path: Path,
    sample_count: int | None = None,
    l2_regularization: float = 1e-2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> BinaryLogisticRegressionTask:
    """Build a deterministic even-versus-odd MNIST classification task."""

    images = read_mnist_images(image_path)
    digits = read_mnist_labels(label_path)
    return build_mnist_even_odd_task_from_tensors(
        images=images,
        digits=digits,
        sample_count=sample_count,
        l2_regularization=l2_regularization,
        dtype=dtype,
        device=device,
    )


def build_mnist_even_odd_task_from_tensors(
    *,
    images: torch.Tensor,
    digits: torch.Tensor,
    sample_count: int | None = None,
    l2_regularization: float = 1e-2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> BinaryLogisticRegressionTask:
    """Build the task from already-loaded MNIST tensors.

    Samples are selected at evenly spaced indices so every requested size is
    deterministic and spans the complete, canonically ordered training file.
    """

    family = build_mnist_balanced_partition_family(
        images=images,
        digits=digits,
        sample_count=sample_count,
        l2_regularization=l2_regularization,
        dtype=dtype,
        device=device,
    )
    return family.task(family.partitions.index(EVEN_DIGITS))


def build_mnist_balanced_partition_family(
    *,
    images: torch.Tensor,
    digits: torch.Tensor,
    sample_count: int | None = None,
    l2_regularization: float = 1e-2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> MNISTBalancedPartitionFamily:
    """Construct all balanced label tasks while storing the features once."""

    if images.ndim != 3 or images.dtype != torch.uint8:
        raise ValueError("images must be a uint8 tensor [samples, rows, columns].")
    if digits.ndim != 1 or digits.dtype != torch.uint8:
        raise ValueError("digits must be a uint8 tensor [samples].")
    if images.shape[0] != digits.shape[0]:
        raise ValueError("MNIST image and label counts do not match.")
    total = images.shape[0]
    if sample_count is None:
        sample_count = total
    if sample_count <= 0 or sample_count > total:
        raise ValueError("sample_count must lie within the MNIST file.")
    indices = torch.linspace(
        0, total - 1, steps=sample_count, dtype=torch.float64
    ).round().to(torch.long)
    features = images[indices].reshape(sample_count, -1).to(
        device=device, dtype=dtype
    ) / 255.0
    intercept = torch.ones(sample_count, 1, device=device, dtype=dtype)
    features = torch.cat((features, intercept), dim=1).contiguous()
    selected_digits = digits[indices].to(device=device)
    return MNISTBalancedPartitionFamily(
        features=features,
        digits=selected_digits,
        l2_regularization=l2_regularization,
        partitions=balanced_digit_partitions(),
    )


class FixedLogisticPartitionDataset(Dataset[int]):
    """A fixed list of task indices with a shared-feature collate operation."""

    def __init__(
        self,
        family: MNISTBalancedPartitionFamily,
        indices: tuple[int, ...] | list[int],
    ) -> None:
        if not indices:
            raise ValueError("indices cannot be empty.")
        if len(set(indices)) != len(indices):
            raise ValueError("indices must be unique.")
        if any(index < 0 or index >= len(family) for index in indices):
            raise IndexError("A dataset index lies outside the task family.")
        self.family = family
        self.indices = tuple(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> int:
        return self.indices[position]

    def collate(self, indices: list[int]) -> BatchedLogisticTask:
        return self.family.batch(indices)
