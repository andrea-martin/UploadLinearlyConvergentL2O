"""Append-only JSON Lines logging for experiment metrics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

from .records import MetricRecord


class JSONLMetricLogger:
    """Persist one validated metric record per line and flush immediately."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: MetricRecord) -> None:
        serialized = json.dumps(
            record.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())


def read_metric_records(path: str | Path) -> Iterator[MetricRecord]:
    """Yield validated records from an existing JSONL metric file."""

    metric_path = Path(path)
    with metric_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                yield MetricRecord.from_dict(payload)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Invalid metric record at {metric_path}:{line_number}."
                ) from error
