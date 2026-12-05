"""Ruler benchmark: calibration-model comparison with leave-one-out evaluation.

Shipped calibration: 1-parameter median scale, raw z = s * d  =>  d_est = z / s,  s = median(z_i / d_i).
For transparency the same leave-one-out protocol also scores affine, inverse-depth and log-affine
(power-law) fits; on 5 points the 2-parameter models extrapolate badly, so scale is the default.
Each point is scored with parameters fitted on the *other* points only, so no point grades itself.

The yolo26 depth head's metric scale depends on inference resolution, so a calibration is only valid
at the --depth-imgsz it was recorded with. The JSON stores that size and the app refuses a mismatch.

Usage: .venv/bin/python -m src.bench logs/bench_YYYYMMDD_HHMMSS.csv [--imgsz 384] [--out calib.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIB_MODEL = "scale"
MODELS = ("scale", "affine", "inverse", "log-affine")


@dataclass
class BenchRow:
    true_m: float
    raw_m: float
    scaled_m: float
    error_m: float
    n_frames: int


def load_points(path: str) -> tuple[dict[float, list[float]], int | None]:
    """Returns ({true_m: [raw samples]}, depth_imgsz recorded in the CSV or None for older files)."""
    pts: dict[float, list[float]] = defaultdict(list)
    imgsz = None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["raw_range_m"]:
                pts[float(row["true_m"])].append(float(row["raw_range_m"]))
            if row.get("depth_imgsz"):
                imgsz = int(row["depth_imgsz"])
    return dict(pts), imgsz


def fit_scale(raw: np.ndarray, true: np.ndarray) -> float:
    return float(np.median(raw / true))


def _fit(model: str, true: np.ndarray, raw: np.ndarray):
    """Fit on (true, raw) pairs; return a function mapping raw z -> estimated true distance."""
    if model == "scale":
        s = fit_scale(raw, true)
        return lambda z: z / s
    if model == "affine":            # z = a*d + b
        a, b = np.polyfit(true, raw, 1)
        return lambda z: (z - b) / a
    if model == "inverse":           # 1/z = a/d + b
        a, b = np.polyfit(1 / true, 1 / raw, 1)
        return lambda z: a / (1 / z - b)
    if model == "log-affine":        # log z = a*log d + b  (Ultralytics' calibrate() form)
        a, b = np.polyfit(np.log(true), np.log(raw), 1)
        return lambda z: np.exp((np.log(z) - b) / a)
    raise ValueError(model)


def _medians(points: dict[float, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    if len(points) < 3:
        raise ValueError(f"need >= 3 distances for leave-one-out, got {len(points)}")
    true = np.array(sorted(points))
    return true, np.array([np.median(points[d]) for d in true])


def loo_errors(points: dict[float, list[float]], model: str) -> np.ndarray:
    true, raw = _medians(points)
    errs = []
    for i in range(len(true)):
        keep = np.arange(len(true)) != i
        errs.append(float(_fit(model, true[keep], raw[keep])(raw[i]) - true[i]))
    return np.array(errs)


def compare_models(points: dict[float, list[float]]) -> dict[str, float]:
    """Leave-one-out MAE per calibration model (inf if a fit produces a non-finite estimate)."""
    out = {}
    for m in MODELS:
        e = loo_errors(points, m)
        out[m] = float(np.mean(np.abs(e))) if np.all(np.isfinite(e)) else float("inf")
    return out


def loo_evaluate(points: dict[float, list[float]]) -> tuple[float, list[BenchRow]]:
    true, raw = _medians(points)
    errs = loo_errors(points, CALIB_MODEL)
    rows = [BenchRow(float(t), float(z), float(t + e), float(e), len(points[t])) for t, z, e in zip(true, raw, errs)]
    return fit_scale(raw, true), rows


def save_calibration(path, s: float, depth_imgsz: int, n_points: int, loo_mae: float) -> None:
    Path(path).write_text(json.dumps({
        "model": CALIB_MODEL, "scale": round(s, 6), "depth_imgsz": depth_imgsz,
        "n_points": n_points, "loo_mae_m": round(loo_mae, 4),
    }, indent=2) + "\n")


def load_calibration(path) -> dict:
    cal = json.loads(Path(path).read_text())
    if cal.get("model") != CALIB_MODEL or not cal.get("scale", 0) > 0 or not int(cal.get("depth_imgsz", 0)) > 0:
        raise ValueError(f"invalid calibration file {path}: {cal}")
    return cal


def to_markdown(s_all: float, rows: list[BenchRow], comparison: dict[str, float] | None = None) -> str:
    raw_mae = np.mean([abs(r.raw_m - r.true_m) for r in rows])
    loo_mae = np.mean([abs(r.error_m) for r in rows])
    lines = [
        f"Scale s = median(z/d) over all points = **{s_all:.3f}**. "
        "Scaled column uses the leave-one-out s (fitted without that row).",
        "",
        "| Ground truth (m) | Raw mono (m) | Scaled, LOO (m) | Signed error (m) | Error % | Frames |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.true_m:.2f} | {r.raw_m:.3f} | {r.scaled_m:.3f} | {r.error_m:+.3f} "
            f"| {100 * r.error_m / r.true_m:+.1f}% | {r.n_frames} |"
        )
    lines += ["", f"MAE raw: {raw_mae:.3f} m · MAE scaled (LOO): {loo_mae:.3f} m · n = {len(rows)} points"]
    if comparison:
        lines += ["", "| Calibration model | LOO MAE (m) |", "|---|---:|"]
        lines += [f"| {m} | {v:.3f} |" if np.isfinite(v) else f"| {m} | diverged |" for m, v in comparison.items()]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--imgsz", type=int, help="depth inference size the CSV was recorded at (if not in the CSV)")
    p.add_argument("--out", help="write calibration JSON for `src.app --calib`")
    a = p.parse_args(argv)
    points, csv_imgsz = load_points(a.csv)
    s_all, rows = loo_evaluate(points)
    print(to_markdown(s_all, rows, compare_models(points)))
    if a.out:
        imgsz = csv_imgsz or a.imgsz
        if not imgsz:
            p.error("this CSV has no depth_imgsz column; pass --imgsz")
        save_calibration(a.out, s_all, imgsz, len(rows), float(np.mean([abs(r.error_m) for r in rows])))
        print(f"\nwrote {a.out} (scale {s_all:.4f} @ depth imgsz {imgsz})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
