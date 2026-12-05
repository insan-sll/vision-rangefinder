"""CSV telemetry. One row per track per processed frame (track_id -1 = frame row with no tracks)."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

SESSION_COLUMNS = [
    "timestamp_s", "timebase", "frame_id", "track_id", "class_name", "conf",
    "measured", "raw_depth_m", "smooth_depth_m", "velocity_mps", "nis", "depth_source",
    "range_m", "range_valid", "range_source", "range_source_ts_s", "range_host_rx_ts_s",
]
BENCH_COLUMNS = ["timestamp_s", "timebase", "frame_id", "true_m", "raw_range_m", "depth_imgsz"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


class CsvLogger:
    """Streams rows to logs/<prefix>_YYYYMMDD_HHMMSS.csv while enabled. Unknown columns raise."""

    def __init__(self, log_dir: str | Path, columns: list[str], prefix: str = "session"):
        self.log_dir, self.columns, self.prefix = Path(log_dir), columns, prefix
        self._f = self._w = None
        self.path: Path | None = None

    @property
    def enabled(self) -> bool:
        return self._f is not None

    def start(self) -> Path:
        if not self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.path = self.log_dir / f"{self.prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._f = open(self.path, "w", newline="")
            self._w = csv.DictWriter(self._f, fieldnames=self.columns, extrasaction="raise")
            self._w.writeheader()
        return self.path

    def stop(self) -> None:
        if self._f:
            self._f.close()
        self._f = self._w = None

    def toggle(self) -> bool:
        self.stop() if self.enabled else self.start()
        return self.enabled

    def write(self, **row) -> None:
        if self._w:
            self._w.writerow({k: _fmt(v) for k, v in row.items()})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
