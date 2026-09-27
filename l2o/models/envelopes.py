"""Convergence-compatible magnitude envelopes for learned augmentations."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("Softplus-initialized values must be positive.")
    return value + math.log(-math.expm1(-value))


class PolynomialExponentialEnvelope(nn.Module):
    r"""Learn ``p(t) gamma^t`` with nonnegative polynomial coefficients.

    The coefficients are transformed with softplus, so for nonnegative integer
    iterations the polynomial is positive and nondecreasing. Combined with a
    componentwise ``tanh`` direction, this bounds every augmentation component
    by the returned envelope.
    """

    def __init__(
        self,
        degree: int,
        gamma: float,
        *,
        initial_coefficients: tuple[float, ...] | None = None,
        minimum_coefficient: float = 1e-8,
    ) -> None:
        super().__init__()
        if degree < 0:
            raise ValueError(f"degree must be nonnegative, got {degree}.")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must lie strictly between 0 and 1, got {gamma}.")
        if minimum_coefficient <= 0:
            raise ValueError("minimum_coefficient must be positive.")

        if initial_coefficients is None:
            initial_coefficients = (0.1,) + (0.01,) * degree
        if len(initial_coefficients) != degree + 1:
            raise ValueError(
                f"Expected {degree + 1} initial coefficients, "
                f"got {len(initial_coefficients)}."
            )
        if any(value <= minimum_coefficient for value in initial_coefficients):
            raise ValueError(
                "Every initial coefficient must exceed minimum_coefficient."
            )

        raw = [
            _inverse_softplus(value - minimum_coefficient)
            for value in initial_coefficients
        ]
        self.raw_coefficients = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        self.degree = degree
        self.gamma = gamma
        self.minimum_coefficient = minimum_coefficient

    @property
    def coefficients(self) -> torch.Tensor:
        return F.softplus(self.raw_coefficients) + self.minimum_coefficient

    def forward(
        self,
        iteration: int | torch.Tensor,
        *,
        reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the envelope at nonnegative iteration(s)."""

        if isinstance(iteration, int):
            if iteration < 0:
                raise ValueError("iteration must be nonnegative.")
            if reference is None:
                t = self.raw_coefficients.new_tensor(float(iteration))
            else:
                t = reference.new_tensor(float(iteration))
        else:
            if iteration.numel() == 0:
                raise ValueError("iteration tensor cannot be empty.")
            if torch.any(iteration < 0):
                raise ValueError("iteration must be nonnegative.")
            t = iteration if reference is None else iteration.to(reference)

        coefficients = self.coefficients.to(device=t.device, dtype=t.dtype)
        polynomial = torch.zeros_like(t)
        for coefficient in reversed(coefficients):
            polynomial = polynomial * t + coefficient

        gamma = t.new_tensor(self.gamma)
        return polynomial * torch.pow(gamma, t)


class ConstantPositiveEnvelope(nn.Module):
    """Learn one positive magnitude without any iteration-dependent decay."""

    def __init__(
        self,
        *,
        initial_value: float = 0.1,
        minimum_value: float = 1e-8,
    ) -> None:
        super().__init__()
        if initial_value <= minimum_value:
            raise ValueError("initial_value must exceed minimum_value.")
        if minimum_value <= 0:
            raise ValueError("minimum_value must be positive.")
        self.raw_coefficients = nn.Parameter(
            torch.tensor(
                [_inverse_softplus(initial_value - minimum_value)],
                dtype=torch.float32,
            )
        )
        self.minimum_value = minimum_value

    @property
    def coefficients(self) -> torch.Tensor:
        return F.softplus(self.raw_coefficients) + self.minimum_value

    def forward(
        self,
        iteration: int | torch.Tensor,
        *,
        reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(iteration, int):
            if iteration < 0:
                raise ValueError("iteration must be nonnegative.")
        else:
            if iteration.numel() == 0:
                raise ValueError("iteration tensor cannot be empty.")
            if torch.any(iteration < 0):
                raise ValueError("iteration must be nonnegative.")
        value = self.coefficients[0]
        if reference is not None:
            value = value.to(device=reference.device, dtype=reference.dtype)
        return value
