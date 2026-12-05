"""Sensor interfaces. Two separate seams so Phase 2 can run mono depth and TF-Luna side by side.

- DepthMapSource: dense per-pixel depth (monocular AI today).
- RangeSensor: a single boresight range reading (mono centre patch today, TF-Luna in Phase 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .ranging import center_patch_box, sample_box_depth


@dataclass
class DepthReading:
    depth_map: np.ndarray       # float32 HxW, metres (Z-depth, aligned to frame orig_shape)
    timestamp_s: float          # timebase of the frame it was computed on
    source: str
    inference_ms: float


@dataclass
class RangeReading:
    range_m: float | None
    source_ts_s: float          # sensor clock (Pico/TF-Luna in Phase 2; frame time for mono)
    host_rx_ts_s: float         # host clock when the reading arrived
    valid: bool                 # False on dropped/garbled packets or no estimate
    source: str


class DepthMapSource(Protocol):
    def estimate(self, frame_bgr: np.ndarray, t: float) -> DepthReading: ...


class RangeSensor(Protocol):
    def read(self, t: float) -> RangeReading: ...


class MonocularDepth:
    """Wraps yolo26n-depth. `scale` divides raw output: d = z / s, with s from bench.py."""

    def __init__(self, weights: str, device: str, imgsz: int = 384, scale: float = 1.0,
                 source: str = "yolo26-depth-raw"):
        from ultralytics import YOLO  # local import keeps the module testable without weights

        self.model = YOLO(weights)
        self.device, self.imgsz, self.scale, self.source = device, imgsz, scale, source

    def estimate(self, frame_bgr: np.ndarray, t: float) -> DepthReading:
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        d = r.depth.data
        d = d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
        d = np.squeeze(d).astype(np.float32) / self.scale
        if d.shape[:2] != frame_bgr.shape[:2]:  # smoke test: aligned in 8.4.227; fail loud if that changes
            raise RuntimeError(f"depth map {d.shape} not aligned to frame {frame_bgr.shape[:2]}")
        return DepthReading(d, t, self.source, sum(r.speed.values()))


class MonoCenterRange:
    """Simulated laser rangefinder: median mono depth in a centre patch the size of TF-Luna's ~2° beam.

    It only changes when fed a fresh depth map; between depth frames read() returns the last
    reading with its original source_ts_s, so staleness is visible downstream.
    """

    def __init__(self, hfov_deg: float, beam_deg: float = 2.0):
        self.hfov_deg, self.beam_deg = hfov_deg, beam_deg
        self._last = RangeReading(None, 0.0, 0.0, False, "mono-center")

    def feed(self, depth: DepthReading, host_rx_ts_s: float) -> None:
        box = center_patch_box(depth.depth_map.shape[:2], self.hfov_deg, self.beam_deg)
        r = sample_box_depth(depth.depth_map, box, inner_ratio=1.0)
        self._last = RangeReading(r, depth.timestamp_s, host_rx_ts_s, r is not None, "mono-center")

    def read(self, t: float) -> RangeReading:
        return self._last


class TFLunaSerialRange:
    """Phase 2 stub: Pico H forwards TF-Luna UART frames over USB serial.

    Plan: background thread parses 9-byte frames (0x59 0x59 header, checksum), stamps
    host_rx_ts_s = time.monotonic() on arrival, keeps the Pico's own tick as source_ts_s
    (clock offset estimated later), and marks valid=False on bad checksum or signal < 100.
    """

    def __init__(self, port: str, baud: int = 115200):
        self.port, self.baud = port, baud

    def read(self, t: float) -> RangeReading:
        raise NotImplementedError("Phase 2: TF-Luna over Pico USB serial")
