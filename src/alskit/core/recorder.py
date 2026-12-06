"""Streaming blackbox telemetry recorder (JSONL / CSV) with zero unbounded RAM growth."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Optional


class TelemetryRecorder:
    """Writes flight and vision telemetry events directly to disk in JSONL or CSV format."""

    def __init__(
        self,
        path: str | Path,
        fmt: Optional[str] = None,
        flush_every: int = 10,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fmt is None:
            fmt = "csv" if self.path.suffix.lower() == ".csv" else "jsonl"
        self.fmt = fmt.lower()
        if self.fmt not in ("jsonl", "csv"):
            raise ValueError(f"Unsupported TelemetryRecorder format '{fmt}'. Use 'jsonl' or 'csv'.")

        self.flush_every = max(1, int(flush_every))
        self._count = 0
        self._lock = threading.Lock()
        self._fp = self.path.open("w", encoding="utf-8", newline="")
        self._csv_writer: Optional[csv.DictWriter] = None
        self._csv_fields: Optional[list[str]] = None

    def log(self, event: str, data: Optional[Mapping[str, Any]] = None, timestamp: Optional[float] = None) -> None:
        record: dict[str, Any] = {
            "timestamp": round(float(timestamp if timestamp is not None else time.time()), 4),
            "event": str(event),
        }
        if data:
            for k, v in data.items():
                record[k] = v

        with self._lock:
            if self._fp.closed:
                return
            if self.fmt == "jsonl":
                self._fp.write(json.dumps(record, default=str) + "\n")
            else:
                if self._csv_writer is None:
                    self._csv_fields = list(record.keys())
                    self._csv_writer = csv.DictWriter(
                        self._fp, fieldnames=self._csv_fields, extrasaction="ignore"
                    )
                    self._csv_writer.writeheader()
                self._csv_writer.writerow(record)

            self._count += 1
            if self._count % self.flush_every == 0:
                self._fp.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fp.closed:
                try:
                    self._fp.flush()
                finally:
                    self._fp.close()

    def __enter__(self) -> "TelemetryRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
