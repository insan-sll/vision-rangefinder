"""Pure-NumPy ranging math: box depth sampling and per-track 1D Kalman smoothing.

No OpenCV / Ultralytics imports, so tests run instantly without a GPU or weights.
Timestamps are passed in by the caller (media time for video, monotonic for live).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_VALID_PIXELS = 25


def sample_box_depth(depth_map: np.ndarray, bbox_xyxy, inner_ratio: float = 0.4) -> float | None:
    """Median depth (m) of the inner `inner_ratio` of a box; None if too few valid pixels.

    bbox is in depth-map pixel coordinates (the smoke test showed the map matches orig_shape).
    """
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * inner_ratio / 2, (y2 - y1) * inner_ratio / 2
    xa, xb = int(max(0, np.floor(cx - hw))), int(min(w, np.ceil(cx + hw)))
    ya, yb = int(max(0, np.floor(cy - hh))), int(min(h, np.ceil(cy + hh)))
    if xb <= xa or yb <= ya:
        return None
    patch = depth_map[ya:yb, xa:xb]
    vals = patch[np.isfinite(patch) & (patch > 0)]
    if vals.size < MIN_VALID_PIXELS:
        return None
    return float(np.median(vals))


def center_patch_box(shape_hw, hfov_deg: float, beam_deg: float = 2.0):
    """Square centre box whose width spans `beam_deg` of a camera with horizontal FOV `hfov_deg`."""
    h, w = shape_hw
    half = max(3.0, w * beam_deg / hfov_deg / 2)
    return (w / 2 - half, h / 2 - half, w / 2 + half, h / 2 + half)


@dataclass
class KalmanConfig:
    accel_sigma: float = 1.5        # m/s^2, white-acceleration process noise
    rel_sigma: float = 0.10         # measurement sigma as a fraction of range (mono abs_rel ~0.1)
    r_min: float = 0.02 ** 2        # m^2, floor on measurement variance
    v0_var: float = 4.0             # (m/s)^2, initial velocity variance: v unknown at birth
    nis_gate: float = 9.0           # chi-square(1 dof) ~99.7%
    max_rejects: int = 3            # consecutive gate rejections before re-init
    dt_reset: float = 1.0           # s, a stall longer than this resets the filter
    v_show_age: float = 1.0         # s, hide velocity until the track is this old


class RangeKalman1D:
    """Constant-velocity filter on [range_m, velocity_mps]. Negative velocity = closing."""

    def __init__(self, cfg: KalmanConfig | None = None):
        self.cfg = cfg or KalmanConfig()
        self.x: np.ndarray | None = None
        self.P = np.zeros((2, 2))
        self.t: float | None = None
        self.t_init: float | None = None
        self.rejects = 0
        self.last_nis: float | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def meas_var(self, z: float) -> float:
        return max((self.cfg.rel_sigma * z) ** 2, self.cfg.r_min)

    def init(self, z: float, t: float) -> None:
        self.x = np.array([z, 0.0])
        self.P = np.diag([self.meas_var(z), self.cfg.v0_var])
        self.t = self.t_init = t
        self.rejects = 0
        self.last_nis = None

    def predict(self, t: float) -> None:
        """Advance to time t. A long stall drops the state; the next measurement re-inits."""
        if not self.initialized:
            return
        dt = t - self.t
        if dt <= 0:
            return
        if dt > self.cfg.dt_reset:
            self.x = None
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.cfg.accel_sigma ** 2
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, z: float, t: float) -> bool:
        """Predict to t, then fuse z. Returns True if z was used (fused or re-init)."""
        self.predict(t)
        if not self.initialized:
            self.init(z, t)
            return True
        R = self.meas_var(z)
        y = z - self.x[0]
        S = self.P[0, 0] + R
        self.last_nis = y * y / S
        if self.last_nis > self.cfg.nis_gate:
            self.rejects += 1
            if self.rejects >= self.cfg.max_rejects:
                self.init(z, t)  # the world really moved; stop trusting the old state
                return True
            return False
        self.rejects = 0
        K = self.P[:, 0] / S
        self.x = self.x + K * y
        I_KH = np.eye(2) - np.outer(K, [1.0, 0.0])
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R  # Joseph form keeps P symmetric PSD
        return True

    def velocity_visible(self) -> bool:
        return self.initialized and (self.t - self.t_init) >= self.cfg.v_show_age


@dataclass
class TrackEstimate:
    range_m: float | None
    velocity_mps: float | None  # None until the track is old enough
    measured: bool
    nis: float | None


@dataclass
class TrackRangeManager:
    """One filter per ByteTrack ID. Eviction is in processed frames to match ByteTrack's track_buffer."""

    cfg: KalmanConfig = field(default_factory=KalmanConfig)
    ttl_frames: int = 30
    _filters: dict = field(default_factory=dict)
    _last_seen: dict = field(default_factory=dict)

    def step(self, track_id: int, t: float, frame_id: int, z: float | None) -> TrackEstimate:
        f = self._filters.setdefault(track_id, RangeKalman1D(self.cfg))
        self._last_seen[track_id] = frame_id
        if z is None:
            f.predict(t)  # skipped depth frame: no stale measurement, prediction only
            measured = False
        else:
            measured = f.update(z, t)
        if not f.initialized:
            return TrackEstimate(None, None, False, None)
        v = float(f.x[1]) if f.velocity_visible() else None
        return TrackEstimate(float(f.x[0]), v, measured, f.last_nis if measured else None)

    def evict(self, frame_id: int) -> None:
        for tid in [k for k, s in self._last_seen.items() if frame_id - s > self.ttl_frames]:
            del self._filters[tid], self._last_seen[tid]

    def __len__(self) -> int:
        return len(self._filters)
