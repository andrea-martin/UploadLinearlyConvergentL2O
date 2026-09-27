"""Shared controls for retaining rollout diagnostics."""

from __future__ import annotations

from enum import Enum


class RecordingMode(str, Enum):
    """Amount of diagnostic state retained by a rollout."""

    NONE = "none"
    SUMMARY = "summary"
    FULL = "full"

    @classmethod
    def parse(cls, value: "RecordingMode | str") -> "RecordingMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in cls)
            raise ValueError(
                f"Unknown recording mode '{value}'; expected one of {choices}."
            ) from error
