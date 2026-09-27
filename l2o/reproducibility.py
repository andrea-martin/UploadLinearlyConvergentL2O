"""Randomness utilities with explicit ownership of independent streams."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping

import numpy as np
import torch


def seed_everything(
    seed: int,
    *,
    deterministic_algorithms: bool = True,
    warn_only: bool = False,
) -> None:
    """Seed Python, NumPy, and PyTorch global generators.

    Experiment code should still prefer dedicated ``torch.Generator`` objects
    for task generation and data loading. This function controls libraries that
    rely on global random state.
    """

    if seed < 0:
        raise ValueError(f"seed must be nonnegative, got {seed}.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic_algorithms, warn_only=warn_only)
    if deterministic_algorithms:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def make_generator(seed: int, *, device: str | torch.device = "cpu") -> torch.Generator:
    """Construct an independently seeded PyTorch generator."""

    if seed < 0:
        raise ValueError(f"seed must be nonnegative, got {seed}.")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def make_generators(
    seeds: Mapping[str, int],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Generator]:
    """Construct named independent generators from an explicit seed mapping."""

    if not seeds:
        raise ValueError("At least one named seed is required.")
    return {name: make_generator(seed, device=device) for name, seed in seeds.items()}
