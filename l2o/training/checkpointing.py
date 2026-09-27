"""Versioned, atomic checkpoints with optional exact RNG restoration."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

CHECKPOINT_FORMAT_VERSION = 1
_REQUIRED_KEYS = {
    "format_version",
    "experiment_config",
    "model_state",
    "optimizer_state",
    "epoch",
    "global_step",
    "best_validation_metric",
    "rng_state",
}


def capture_rng_state(
    generators: Mapping[str, torch.Generator] | None = None,
) -> dict[str, Any]:
    """Capture global RNG states and any explicitly owned generators."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "generators": {
            name: generator.get_state()
            for name, generator in (generators or {}).items()
        },
    }


def restore_rng_state(
    state: Mapping[str, Any],
    generators: Mapping[str, torch.Generator] | None = None,
) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""

    required = {"python", "numpy", "torch_cpu", "torch_cuda", "generators"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"RNG state is missing keys: {sorted(missing)}.")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable.")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    supplied_generators = dict(generators or {})
    saved_generators = state["generators"]
    if set(supplied_generators) != set(saved_generators):
        raise ValueError(
            "Named generators do not match checkpoint generators: "
            f"supplied={sorted(supplied_generators)}, "
            f"saved={sorted(saved_generators)}."
        )
    for name, generator in supplied_generators.items():
        generator.set_state(saved_generators[name])


def _validate_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    missing = _REQUIRED_KEYS - set(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing keys: {sorted(missing)}.")
    if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported checkpoint format version "
            f"{checkpoint['format_version']}; expected {CHECKPOINT_FORMAT_VERSION}."
        )
    if checkpoint["epoch"] < 0 or checkpoint["global_step"] < 0:
        raise ValueError("Checkpoint epoch and global_step must be nonnegative.")


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    experiment_config: Mapping[str, Any],
    epoch: int,
    global_step: int,
    best_validation_metric: float | None,
    generators: Mapping[str, torch.Generator] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save a complete resume checkpoint."""

    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "experiment_config": dict(experiment_config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_metric": best_validation_metric,
        "rng_state": capture_rng_state(generators),
        "extra": dict(extra or {}),
    }
    _validate_checkpoint(checkpoint)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module | None = None,
    optimizer: Optimizer | None = None,
    restore_rng: bool = False,
    generators: Mapping[str, torch.Generator] | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load and validate a checkpoint, optionally restoring training state."""

    checkpoint = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint payload must be a dictionary.")
    _validate_checkpoint(checkpoint)
    if model is not None:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if restore_rng:
        restore_rng_state(checkpoint["rng_state"], generators)
    return checkpoint
