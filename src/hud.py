"""HUD rendering: pure draw functions on a BGR frame. No model or capture state lives here."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (120, 255, 120)
AMBER = (0, 190, 255)
WHITE = (235, 235, 235)
DIM = (150, 150, 150)


def _text(img, s, org, color=WHITE, scale=0.5, thick=1):
    """Text on a solid dark chip: readable on any background, no outline smear."""
    (tw, th), base = cv2.getTextSize(s, FONT, scale, thick)
    x, y = org
    x = max(3, min(x, img.shape[1] - tw - 8))  # chip spans x-3..x+tw+3; AA glyphs spill ~1 px
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base), (20, 20, 20), -1)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def corner_box(img, xyxy, color, frac=0.22, thick=2):
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
    for (x, y, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * lx, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * ly), color, thick, cv2.LINE_AA)


def track_label(track_id, cls, z, v) -> str:
    parts = [f"#{track_id} {cls}", f"Z {z:.2f}m" if z is not None else "Z --"]
    if v is not None:
        parts.append(f"{v:+.2f}m/s")
    return " | ".join(parts)


def _overlaps(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def place_label(x, y, w, h, occupied, frame_h, max_tries=12):
    """First free (x, y) for a w x h chip at or near (x, y): try y, then rows above/below alternately.

    `occupied` holds (x1, y1, x2, y2) of chips already drawn this frame; the chosen rect is appended.
    Returns the original position if no free slot is found (overlap beats dropping the label).
    """
    step = h + 2
    for k in range(max_tries):
        dy = 0 if k == 0 else (-(k + 1) // 2 * step if k % 2 else k // 2 * step)
        yy = y + dy
        rect = (x - 3, yy - h, x + w + 3, yy + 2)
        if rect[1] < 30 or rect[3] > frame_h:      # keep clear of the status bar and frame bottom
            continue
        if not any(_overlaps(rect, o) for o in occupied):
            occupied.append(rect)
            return x, yy
    occupied.append((x - 3, y - h, x + w + 3, y + 2))
    return x, y


def draw_track(img, xyxy, label, color=GREEN, occupied=None):
    corner_box(img, xyxy, color)
    x1, y1 = int(xyxy[0]), int(xyxy[1])
    # Near the top edge, put the label inside the box, below the status rows.
    y = y1 - 8 if y1 > 90 else max(y1 + 22, 90)
    (tw, th), base = cv2.getTextSize(label, FONT, 0.5, 1)
    x = max(3, min(x1 + 4, img.shape[1] - tw - 8))
    if occupied is not None:
        x, y = place_label(x, y, tw, th + base + 4, occupied, img.shape[0])
    _text(img, label, (x, y), color)


def reticle_label(reading, mode: str = "RAW") -> str:
    rng = f"{reading.range_m:.2f}m" if reading.valid else "--"
    return f"RNG {mode} ({reading.source}): {rng}"


def reticle_label_org(img, text) -> tuple[int, int, tuple[int, int, int, int]]:
    """Anchor of the reticle label and its chip rect, so track labels can be placed around it."""
    h, w = img.shape[:2]
    (tw, th), base = cv2.getTextSize(text, FONT, 0.5, 1)
    x, y = min(w // 2 + 48, w - tw - 8), h // 2 - 6
    return x, y, (x - 3, y - th - 4, x + tw + 3, y + base)


def draw_reticle(img, patch_xyxy, reading, on_target: bool, mode: str = "RAW"):
    h, w = img.shape[:2]
    cx, cy, g = w // 2, h // 2, 14
    color = AMBER if on_target else WHITE
    for a, b in (((cx - 3 * g, cy), (cx - g, cy)), ((cx + g, cy), (cx + 3 * g, cy)),
                 ((cx, cy - 3 * g), (cx, cy - g)), ((cx, cy + g), (cx, cy + 3 * g))):
        cv2.line(img, a, b, color, 1, cv2.LINE_AA)
    x1, y1, x2, y2 = (int(v) for v in patch_xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    text = reticle_label(reading, mode)
    x, y, _ = reticle_label_org(img, text)
    _text(img, text, (x, y), color)


def draw_status(img, fps, det_ms, depth_ms, device, recording, extra="", mode=""):
    s = f"FPS {fps:4.1f} | Det {det_ms:5.1f}ms | Depth {depth_ms:5.1f}ms | {device.upper()}"
    if mode:
        s += f" | RANGE {mode}"
    _text(img, s, (10, 22), WHITE)
    if recording:
        _text(img, "[REC]", (10, 44), (60, 60, 255), thick=2)
    if extra:
        _text(img, extra, (10, 66), AMBER)


# Sanity bounds for the display range (the head saturates near 148 m). Percentile clipping does the
# outlier rejection; the clamp only stops degenerate maps from producing an absurd legend.
DEPTH_CLAMP_M = (0.2, 150.0)


def depth_display_range(depth_map, pct=(2.0, 98.0), clamp=DEPTH_CLAMP_M) -> tuple[float, float]:
    """Robust (near, far) for display: percentiles of finite positive pixels, bounded by a metric clamp."""
    vals = depth_map[np.isfinite(depth_map) & (depth_map > 0)]
    if vals.size == 0:
        return clamp
    lo, hi = np.percentile(vals, pct)
    lo, hi = float(np.clip(lo, *clamp)), float(np.clip(hi, *clamp))
    if hi - lo < 0.1:  # flat scene: keep a usable span instead of amplifying noise
        lo, hi = max(clamp[0], lo - 0.05), min(clamp[1], hi + 0.05)
    return lo, hi


def depth_to_u8(depth_map, lo: float, hi: float) -> np.ndarray:
    """Map metres to 0..255 with near = 255 (warm in TURBO). Non-finite pixels map to 0 (far)."""
    d = np.nan_to_num(depth_map.astype(np.float32), nan=hi, posinf=hi, neginf=hi)
    norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (255 * (1.0 - norm)).astype(np.uint8)


def draw_depth_pip(img, depth_map, frac=0.28, cmap=cv2.COLORMAP_TURBO):
    h, w = img.shape[:2]
    pw = int(w * frac)
    ph = int(pw * depth_map.shape[0] / depth_map.shape[1])
    lo, hi = depth_display_range(depth_map)
    pip = cv2.applyColorMap(depth_to_u8(depth_map, lo, hi), cmap)
    pip = cv2.resize(pip, (pw, ph), interpolation=cv2.INTER_AREA)
    x0, y0 = w - pw - 10, h - ph - 10
    img[y0:y0 + ph, x0:x0 + pw] = pip
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), DIM, 1)
    _text(img, f"depth {lo:.1f}-{hi:.1f} m  (near=red)", (x0 + 4, y0 - 6), DIM, 0.45)


def draw_banner(img, text, color=AMBER):
    """Large centred text readable from a few metres away (hands-free bench prompts)."""
    scale, thick = 1.4, 3
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    x, y = (img.shape[1] - tw) // 2, int(img.shape[0] * 0.18)
    cv2.rectangle(img, (x - 14, y - th - 14), (x + tw + 14, y + 14), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def boxes_overlap(a, b) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
