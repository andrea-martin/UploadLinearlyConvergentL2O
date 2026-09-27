"""Serializable metric records kept separate from differentiable losses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal, Mapping


MetricSplit = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class MetricRecord:
    """One aggregate observation from training, validation, or evaluation."""

    epoch: int
    global_step: int
    split: MetricSplit
    metrics: Mapping[str, float]
    duration_seconds: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.epoch < 0:
            raise ValueError("epoch must be nonnegative.")
        if self.global_step < 0:
            raise ValueError("global_step must be nonnegative.")
        if not self.metrics:
            raise ValueError("metrics cannot be empty.")
        for name, value in self.metrics.items():
            if not name:
                raise ValueError("Metric names cannot be empty.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Metric '{name}' must be a real scalar.")
            if not isfinite(float(value)):
                raise ValueError(f"Metric '{name}' must be finite, got {value}.")
        if self.duration_seconds is not None:
            if not isfinite(self.duration_seconds) or self.duration_seconds < 0:
                raise ValueError("duration_seconds must be finite and nonnegative.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["metrics"] = {
            name: float(value) for name, value in self.metrics.items()
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MetricRecord":
        return cls(
            epoch=int(payload["epoch"]),
            global_step=int(payload["global_step"]),
            split=payload["split"],
            metrics=dict(payload["metrics"]),
            duration_seconds=payload.get("duration_seconds"),
            metadata=dict(payload.get("metadata", {})),
        )
