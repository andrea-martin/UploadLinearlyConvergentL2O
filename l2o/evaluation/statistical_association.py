"""Episode-aware rank associations for repeated closed-loop observations."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _validate_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    if x.ndim not in {1, 2} or x.size == 0:
        raise ValueError("x and y must be nonempty vectors or matrices.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values.")
    return x, y


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman's rho with explicit constant-input handling."""

    x, y = _validate_pair(x, y)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("x and y must be vectors with at least two entries.")
    x_rank = rankdata(x)
    y_rank = rankdata(y)
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denominator = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def time_stratified_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Average cross-episode Spearman correlations at matched control times.

    Inputs have shape ``[episodes, time]``. Ranking episodes independently at
    each time prevents a common temporal trend from creating the association.
    Constant time columns are omitted from the average.
    """

    x, y = _validate_pair(x, y)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("x and y must have shape [at least 2 episodes, time].")
    x_rank = rankdata(x, axis=0)
    y_rank = rankdata(y, axis=0)
    x_centered = x_rank - x_rank.mean(axis=0, keepdims=True)
    y_centered = y_rank - y_rank.mean(axis=0, keepdims=True)
    numerator = np.sum(x_centered * y_centered, axis=0)
    denominator = np.sqrt(
        np.sum(x_centered**2, axis=0) * np.sum(y_centered**2, axis=0)
    )
    valid = denominator > 0.0
    if not np.any(valid):
        return float("nan")
    return float(np.mean(numerator[valid] / denominator[valid]))


def episode_bootstrap_interval(
    x: np.ndarray,
    y: np.ndarray,
    *,
    statistic: str,
    replicates: int,
    seed: int,
) -> tuple[float, float, int]:
    """Bootstrap complete episodes and return a percentile interval."""

    x, y = _validate_pair(x, y)
    if x.shape[0] < 2:
        raise ValueError("At least two episodes are required.")
    if replicates <= 0:
        raise ValueError("replicates must be positive.")
    if statistic not in {"spearman", "time_stratified_spearman"}:
        raise ValueError("Unknown statistic.")
    function = (
        spearman_correlation
        if statistic == "spearman"
        else time_stratified_spearman
    )
    generator = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(replicates):
        indices = generator.integers(0, x.shape[0], size=x.shape[0])
        value = function(x[indices], y[indices])
        if np.isfinite(value):
            estimates.append(value)
    if not estimates:
        return float("nan"), float("nan"), 0
    lower, upper = np.quantile(estimates, (0.025, 0.975))
    return float(lower), float(upper), len(estimates)
