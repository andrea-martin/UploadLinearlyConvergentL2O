"""Training-calibrated coverage metrics for closed-loop MPC QPs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


PHASES = ("initial", "transient", "regulation")


def phase_masks(control_horizon: int) -> dict[str, torch.Tensor]:
    """Return the phase partition used by the rollout MPC experiments."""

    if control_horizon <= 0:
        raise ValueError("control_horizon must be positive.")
    time = torch.arange(control_horizon)
    transient_end = min(8, control_horizon)
    return {
        "initial": time == 0,
        "transient": (time >= 1) & (time < transient_end),
        "regulation": time >= transient_end,
    }


@dataclass(frozen=True)
class CoverageReference:
    """A feature reference fitted exclusively on training samples."""

    mean: torch.Tensor
    scale: torch.Tensor
    standardized_samples: torch.Tensor
    lower_quantile: torch.Tensor
    upper_quantile: torch.Tensor
    lower_quantile_level: float
    upper_quantile_level: float

    def standardize(self, values: torch.Tensor) -> torch.Tensor:
        _validate_feature_matrix(values, name="values")
        if values.shape[1] != self.mean.shape[0]:
            raise ValueError("Feature dimensions do not match the reference.")
        return (values - self.mean) / self.scale


def _validate_feature_matrix(values: torch.Tensor, *, name: str) -> None:
    if values.ndim != 2 or values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError(f"{name} must have shape [samples, features].")
    if not values.is_floating_point():
        raise ValueError(f"{name} must use a floating-point dtype.")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")


def fit_coverage_reference(
    training_values: torch.Tensor,
    *,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    minimum_scale: float | None = None,
) -> CoverageReference:
    """Fit standardization and an empirical envelope using training data only."""

    _validate_feature_matrix(training_values, name="training_values")
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("Quantile levels must satisfy 0 <= lower < upper <= 1.")
    if minimum_scale is not None and minimum_scale <= 0:
        raise ValueError("minimum_scale must be positive when supplied.")

    mean = training_values.mean(dim=0)
    raw_scale = training_values.std(dim=0, unbiased=False)
    default_floor = 100.0 * torch.finfo(training_values.dtype).eps
    scale_floor = default_floor if minimum_scale is None else minimum_scale
    scale = raw_scale.clamp_min(scale_floor)
    standardized = (training_values - mean) / scale
    levels = torch.tensor(
        [lower_quantile, upper_quantile],
        dtype=training_values.dtype,
        device=training_values.device,
    )
    envelope = torch.quantile(standardized, levels, dim=0)
    return CoverageReference(
        mean=mean,
        scale=scale,
        standardized_samples=standardized,
        lower_quantile=envelope[0],
        upper_quantile=envelope[1],
        lower_quantile_level=lower_quantile,
        upper_quantile_level=upper_quantile,
    )


def evaluate_coverage(
    values: torch.Tensor,
    reference: CoverageReference,
    *,
    neighbors: int = 5,
    chunk_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Measure nearest-neighbor distance and empirical-envelope exceedance."""

    _validate_feature_matrix(values, name="values")
    if neighbors <= 0:
        raise ValueError("neighbors must be positive.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    standardized = reference.standardize(values)
    training = reference.standardized_samples
    effective_neighbors = min(neighbors, training.shape[0])

    nearest_chunks: list[torch.Tensor] = []
    neighbor_mean_chunks: list[torch.Tensor] = []
    for start in range(0, standardized.shape[0], chunk_size):
        query = standardized[start : start + chunk_size]
        distances = torch.cdist(query, training)
        nearest = torch.topk(
            distances,
            k=effective_neighbors,
            dim=1,
            largest=False,
            sorted=True,
        ).values
        nearest_chunks.append(nearest[:, 0])
        neighbor_mean_chunks.append(nearest.mean(dim=1))

    below = reference.lower_quantile - standardized
    above = standardized - reference.upper_quantile
    exceedance = torch.maximum(below, above).clamp_min(0)
    outside = exceedance > 0
    return {
        "nearest_distance": torch.cat(nearest_chunks),
        "mean_k_nearest_distance": torch.cat(neighbor_mean_chunks),
        "outside_envelope": outside.any(dim=1),
        "outside_coordinate_count": outside.sum(dim=1),
        "maximum_envelope_excess": exceedance.amax(dim=1),
    }


def flatten_episode_time(values: torch.Tensor) -> torch.Tensor:
    """Flatten episode-first tensors while preserving episode/time ordering."""

    if values.ndim < 2 or values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError("values must have nonempty episode and time dimensions.")
    return values.reshape(values.shape[0] * values.shape[1], *values.shape[2:])


def phase_flat_mask(
    *,
    episode_count: int,
    control_horizon: int,
    phase: str,
) -> torch.Tensor:
    """Expand one time-phase mask to episode-first flattened QPs."""

    if episode_count <= 0:
        raise ValueError("episode_count must be positive.")
    masks = phase_masks(control_horizon)
    if phase not in masks:
        raise ValueError(f"Unknown phase '{phase}'.")
    return masks[phase].repeat(episode_count)
