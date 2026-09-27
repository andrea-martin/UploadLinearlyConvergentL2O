"""Coordinatewise learned optimizer used as the black-box L2O in LGL2O."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class CoordinatewiseLSTMState:
    """Independent recurrent state for every task and optimizee coordinate."""

    hidden_1: torch.Tensor
    cell_1: torch.Tensor
    hidden_2: torch.Tensor
    cell_2: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.hidden_1, self.cell_1, self.hidden_2, self.cell_2


def preprocess_log_sign_gradient(
    gradient: torch.Tensor, *, scale: float = 10.0
) -> torch.Tensor:
    r"""Apply the two-channel preprocessing of Andrychowicz et al. (2016).

    For a scalar gradient ``g`` and preprocessing scale ``p``, the channels are
    ``(log(|g|) / p, sign(g))`` when ``|g| >= exp(-p)`` and
    ``(-1, exp(p) * g)`` otherwise.
    """

    if gradient.ndim != 3 or gradient.shape[-1] != 1:
        raise ValueError("gradient must have shape [batch, dimension, 1].")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive.")
    if not torch.isfinite(gradient).all():
        raise ValueError("gradient must be finite.")
    absolute = gradient.abs()
    threshold = gradient.new_tensor(math.exp(-scale))
    large = absolute >= threshold
    log_channel = torch.log(absolute.clamp_min(threshold)) / scale
    first = torch.where(large, log_channel, gradient.new_full((), -1.0))
    second = torch.where(large, gradient.sign(), math.exp(scale) * gradient)
    return torch.cat((first, second), dim=-1)


class CoordinatewiseLSTMOptimizer(nn.Module):
    """Two-layer, shared-coordinate LSTM that directly proposes updates.

    This matches the learned-optimizer structure described in the LGL2O
    experiments: two recurrent layers, gradient preprocessing, and a linear
    scalar output shared across all optimizee coordinates.  It contains no
    convergence envelope and no hand-designed optimizer step.
    """

    def __init__(self, *, hidden_size: int = 20, preprocessing_scale: float = 10.0):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if not math.isfinite(preprocessing_scale) or preprocessing_scale <= 0:
            raise ValueError("preprocessing_scale must be finite and positive.")
        self.hidden_size = hidden_size
        self.preprocessing_scale = float(preprocessing_scale)
        self.layer_1 = nn.LSTMCell(2, hidden_size)
        self.layer_2 = nn.LSTMCell(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def initial_state(
        self,
        batch_size: int,
        dimension: int,
        *,
        reference: torch.Tensor,
    ) -> CoordinatewiseLSTMState:
        if min(batch_size, dimension) <= 0:
            raise ValueError("batch_size and dimension must be positive.")
        shape = (batch_size, dimension, self.hidden_size)
        zero = reference.new_zeros(shape)
        return CoordinatewiseLSTMState(
            hidden_1=zero.clone(),
            cell_1=zero.clone(),
            hidden_2=zero.clone(),
            cell_2=zero.clone(),
        )

    def _validate(
        self, gradient: torch.Tensor, state: CoordinatewiseLSTMState
    ) -> None:
        if gradient.ndim != 3 or gradient.shape[-1] != 1:
            raise ValueError("gradient must have shape [batch, dimension, 1].")
        expected = (*gradient.shape[:2], self.hidden_size)
        for name, value in zip(
            ("hidden_1", "cell_1", "hidden_2", "cell_2"),
            state.tensors(),
            strict=True,
        ):
            if value.shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {tuple(value.shape)}."
                )
            if value.device != gradient.device or value.dtype != gradient.dtype:
                raise ValueError(f"{name} must match gradient device and dtype.")

    def forward(
        self,
        gradient: torch.Tensor,
        state: CoordinatewiseLSTMState,
    ) -> tuple[torch.Tensor, CoordinatewiseLSTMState]:
        self._validate(gradient, state)
        batch_size, dimension, _ = gradient.shape
        features = preprocess_log_sign_gradient(
            gradient, scale=self.preprocessing_scale
        ).reshape(batch_size * dimension, 2)

        def flattened(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(batch_size * dimension, self.hidden_size)

        hidden_1, cell_1 = self.layer_1(
            features, (flattened(state.hidden_1), flattened(state.cell_1))
        )
        hidden_2, cell_2 = self.layer_2(
            hidden_1, (flattened(state.hidden_2), flattened(state.cell_2))
        )
        update = self.output_layer(hidden_2).reshape(batch_size, dimension, 1)

        def restored(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(batch_size, dimension, self.hidden_size)

        return update, CoordinatewiseLSTMState(
            hidden_1=restored(hidden_1),
            cell_1=restored(cell_1),
            hidden_2=restored(hidden_2),
            cell_2=restored(cell_2),
        )
