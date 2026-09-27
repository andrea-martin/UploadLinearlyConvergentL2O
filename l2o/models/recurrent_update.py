"""Correctly batched recurrent directions for learned optimizer augmentations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from .envelopes import ConstantPositiveEnvelope, PolynomialExponentialEnvelope


@dataclass(frozen=True)
class BatchedLSTMState:
    """Explicit recurrent state; no trajectory state is stored in the module."""

    hidden_1: torch.Tensor
    cell_1: torch.Tensor
    hidden_2: torch.Tensor
    cell_2: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.hidden_1.shape[0]

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.hidden_1, self.cell_1, self.hidden_2, self.cell_2


@dataclass(frozen=True)
class OptimizerFeatureScales:
    """Fixed positive group scales that preserve between-task magnitudes."""

    iterate: float
    objective: float
    gradient: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} scale must be finite and positive.")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> "OptimizerFeatureScales":
        required = {"iterate", "objective", "gradient"}
        if set(payload) != required:
            raise ValueError(f"Feature scales must have keys {sorted(required)}.")
        return cls(**{name: float(payload[name]) for name in required})


def build_optimizer_features(
    iterate: torch.Tensor,
    objective: torch.Tensor,
    gradient: torch.Tensor,
    *,
    normalize: bool = True,
    feature_scales: OptimizerFeatureScales | None = None,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """Build ``[x_t, f(x_t), grad f(x_t)]`` features for a batch.

    Inputs may have trailing singleton dimensions. When ``feature_scales`` are
    supplied, every task uses the same fixed group scales so relative
    magnitudes are retained. Otherwise ``normalize=True`` applies the legacy
    per-task infinity normalization. Both paths remain in the computational
    graph so meta-gradients can flow through the optimizer trajectory.
    """

    if iterate.ndim < 2 or gradient.ndim < 2:
        raise ValueError("iterate and gradient must include a batch dimension.")
    if iterate.shape[0] != gradient.shape[0] or iterate.shape[0] != objective.shape[0]:
        raise ValueError("iterate, objective, and gradient batch sizes must match.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    batch_size = iterate.shape[0]
    flat_iterate = iterate.reshape(batch_size, -1)
    flat_objective = objective.reshape(batch_size, -1)
    flat_gradient = gradient.reshape(batch_size, -1)
    if flat_objective.shape[1] != 1:
        raise ValueError(
            "objective must contain exactly one scalar per task; "
            f"got shape {tuple(objective.shape)}."
        )
    if flat_iterate.shape[1] != flat_gradient.shape[1]:
        raise ValueError(
            "iterate and gradient must have the same flattened dimension."
        )

    if feature_scales is not None:
        flat_iterate = flat_iterate / flat_iterate.new_tensor(
            feature_scales.iterate
        )
        flat_objective = flat_objective / flat_objective.new_tensor(
            feature_scales.objective
        )
        flat_gradient = flat_gradient / flat_gradient.new_tensor(
            feature_scales.gradient
        )
    elif normalize:
        groups = (flat_iterate, flat_objective, flat_gradient)
        normalized = []
        for group in groups:
            scale = group.abs().amax(dim=1, keepdim=True).clamp_min(epsilon)
            normalized.append(group / scale)
        flat_iterate, flat_objective, flat_gradient = normalized

    return torch.cat((flat_iterate, flat_objective, flat_gradient), dim=1)


class StatelessBatchedLSTM(nn.Module):
    """Two-layer LSTM direction network with explicit batched state."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        learn_initial_state: bool = True,
    ) -> None:
        super().__init__()
        if min(input_size, hidden_size, output_size) <= 0:
            raise ValueError("input_size, hidden_size, and output_size must be positive.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.layer_1 = nn.LSTMCell(input_size, hidden_size)
        self.layer_2 = nn.LSTMCell(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)

        initial = torch.zeros(1, hidden_size)
        if learn_initial_state:
            self.initial_hidden_1 = nn.Parameter(initial.clone())
            self.initial_cell_1 = nn.Parameter(initial.clone())
            self.initial_hidden_2 = nn.Parameter(initial.clone())
            self.initial_cell_2 = nn.Parameter(initial.clone())
        else:
            self.register_buffer("initial_hidden_1", initial.clone())
            self.register_buffer("initial_cell_1", initial.clone())
            self.register_buffer("initial_hidden_2", initial.clone())
            self.register_buffer("initial_cell_2", initial.clone())

    def initial_state(
        self,
        batch_size: int,
        *,
        reference: torch.Tensor | None = None,
    ) -> BatchedLSTMState:
        """Create independent initial state rows for a batch of trajectories."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        def expanded(value: torch.Tensor) -> torch.Tensor:
            if reference is not None:
                value = value.to(device=reference.device, dtype=reference.dtype)
            return value.expand(batch_size, -1).clone()

        return BatchedLSTMState(
            hidden_1=expanded(self.initial_hidden_1),
            cell_1=expanded(self.initial_cell_1),
            hidden_2=expanded(self.initial_hidden_2),
            cell_2=expanded(self.initial_cell_2),
        )

    def _validate(
        self,
        features: torch.Tensor,
        state: BatchedLSTMState,
    ) -> None:
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                f"features must have shape [batch, {self.input_size}], "
                f"got {tuple(features.shape)}."
            )
        expected = (features.shape[0], self.hidden_size)
        for name, tensor in zip(
            ("hidden_1", "cell_1", "hidden_2", "cell_2"),
            state.tensors(),
            strict=True,
        ):
            if tensor.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {tensor.shape}.")
            if tensor.device != features.device or tensor.dtype != features.dtype:
                raise ValueError(f"{name} must match feature device and dtype.")

    def forward(
        self,
        features: torch.Tensor,
        state: BatchedLSTMState,
    ) -> tuple[torch.Tensor, BatchedLSTMState]:
        self._validate(features, state)
        hidden_1, cell_1 = self.layer_1(
            features, (state.hidden_1, state.cell_1)
        )
        hidden_2, cell_2 = self.layer_2(
            hidden_1, (state.hidden_2, state.cell_2)
        )
        direction_logits = self.output_layer(hidden_2)
        next_state = BatchedLSTMState(hidden_1, cell_1, hidden_2, cell_2)
        return direction_logits, next_state


class RecurrentAugmentation(nn.Module):
    """Batched LSTM direction multiplied by a certified decay envelope."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        polynomial_degree: int,
        gamma: float,
        learn_initial_state: bool = True,
        initial_coefficients: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.direction_network = StatelessBatchedLSTM(
            input_size,
            hidden_size,
            output_size,
            learn_initial_state=learn_initial_state,
        )
        self.envelope = PolynomialExponentialEnvelope(
            polynomial_degree,
            gamma,
            initial_coefficients=initial_coefficients,
        )

    def initial_state(
        self,
        batch_size: int,
        *,
        reference: torch.Tensor | None = None,
    ) -> BatchedLSTMState:
        return self.direction_network.initial_state(
            batch_size, reference=reference
        )

    def forward(
        self,
        features: torch.Tensor,
        state: BatchedLSTMState,
        iteration: int | torch.Tensor,
    ) -> tuple[torch.Tensor, BatchedLSTMState]:
        direction_logits, next_state = self.direction_network(features, state)
        direction = torch.tanh(direction_logits)
        magnitude = self.envelope(iteration, reference=features)
        if magnitude.ndim == 0:
            augmentation = direction * magnitude
        elif magnitude.ndim == 1 and magnitude.shape[0] == features.shape[0]:
            augmentation = direction * magnitude.unsqueeze(1)
        else:
            raise ValueError(
                "iteration must be scalar or provide one value per batch element."
            )
        return augmentation, next_state


class ConstantRecurrentAugmentation(nn.Module):
    """The same recurrent direction with a learned, nonvanishing magnitude."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        learn_initial_state: bool = True,
        initial_magnitude: float = 0.1,
    ) -> None:
        super().__init__()
        self.direction_network = StatelessBatchedLSTM(
            input_size,
            hidden_size,
            output_size,
            learn_initial_state=learn_initial_state,
        )
        self.envelope = ConstantPositiveEnvelope(initial_value=initial_magnitude)

    def initial_state(
        self,
        batch_size: int,
        *,
        reference: torch.Tensor | None = None,
    ) -> BatchedLSTMState:
        return self.direction_network.initial_state(
            batch_size, reference=reference
        )

    def forward(
        self,
        features: torch.Tensor,
        state: BatchedLSTMState,
        iteration: int | torch.Tensor,
    ) -> tuple[torch.Tensor, BatchedLSTMState]:
        direction_logits, next_state = self.direction_network(features, state)
        direction = torch.tanh(direction_logits)
        magnitude = self.envelope(iteration, reference=features)
        if magnitude.ndim == 0:
            augmentation = direction * magnitude
        elif magnitude.ndim == 1 and magnitude.shape[0] == features.shape[0]:
            augmentation = direction * magnitude.unsqueeze(1)
        else:
            raise ValueError(
                "iteration must be scalar or provide one value per batch element."
            )
        return augmentation, next_state
