"""Vision Rangefinder Phase 1: YOLO26 detection + ByteTrack + monocular depth + per-track Kalman.

Live:     .venv/bin/python -m src.app --camera 1
Replay:   .venv/bin/python -m src.app --source clip.mp4
Headless: .venv/bin/python -m src.app --source clip.mp4 --headless --log
Hotkeys:  Q/Esc quit · L log · D depth PiP · S screenshot · 1-5 bench at 0.5/1/1.5/2/3 m · 0 cancel
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2

from .bench import load_calibration
from .depth_provider import MonoCenterRange, MonocularDepth
from .hud import (boxes_overlap, draw_banner, draw_depth_pip, draw_reticle, draw_status, draw_track,
                  reticle_label, reticle_label_org, track_label)
from .ranging import TrackRangeManager, center_patch_box, sample_box_depth
from .telemetry import BENCH_COLUMNS, SESSION_COLUMNS, CsvLogger

LOG_DIR = Path("logs")
BENCH_PRESETS = {ord(str(i + 1)): d for i, d in enumerate((0.5, 1.0, 1.5, 2.0, 3.0))}
BENCH_SAMPLES = 30
MAX_REOPENS = 10
WARMUP_FRAMES = 20  # first MPS calls include shader compile; keep them out of latency stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="AVFoundation index (0 is often the iPhone)")
    src.add_argument("--source", type=str, help="video file; uses media time instead of wall clock")
    p.add_argument("--list-cameras", action="store_true")
    p.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--det-weights", default="yolo26n.pt")
    p.add_argument("--depth-weights", default="yolo26n-depth.pt")
    p.add_argument("--det-imgsz", type=int, default=480)
    p.add_argument("--depth-imgsz", type=int, default=384)
    p.add_argument("--depth-stride", type=int, default=2)
    p.add_argument("--depth-scale", type=float, default=1.0, help="manual scale s: d = z / s (1.0 = RAW)")
    p.add_argument("--calib", help="calibration JSON from `src.bench --out`; must match --depth-imgsz")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--hfov", type=float, default=70.0, help="camera horizontal FOV in degrees")
    p.add_argument("--track-buffer", type=int, default=30, help="match bytetrack.yaml track_buffer")
    p.add_argument("--headless", action="store_true", help="no window; for replay tests")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--log", action="store_true", help="start with CSV logging on")
    p.add_argument("--bench-auto", action="store_true",
                   help="hands-free bench: countdown, record, screenshot at each preset distance, then exit")
    p.add_argument("--bench-wait", type=float, default=12.0, help="seconds to move the target between distances")
    a = p.parse_args(argv)
    if a.depth_stride < 1:
        p.error("--depth-stride must be >= 1")
    if a.calib:
        cal = load_calibration(a.calib)
        if int(cal["depth_imgsz"]) != a.depth_imgsz:  # head scale shifts with input size
            p.error(f"{a.calib} was fitted at --depth-imgsz {cal['depth_imgsz']}, not {a.depth_imgsz}")
        a.depth_scale = float(cal["scale"])
    if a.depth_scale <= 0:
        p.error("--depth-scale must be > 0")
    a.range_mode = "RAW" if a.depth_scale == 1.0 else "CAL"
    return a


def pick_device(arg: str) -> str:
    import torch

    if arg == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return arg


def list_cameras(n: int = 6) -> None:
    for i in range(n):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"camera {i}: {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
        cap.release()


def open_source(args):
    """Returns (cap, timebase, nominal_fps). Live cameras get MJPG forced: YUY2 1080p over USB 2 is ~5 fps."""
    if args.source:
        cap = cv2.VideoCapture(args.source)
        timebase = "video"
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        timebase = "live"
    if not cap.isOpened():
        raise SystemExit(f"cannot open {'source ' + args.source if args.source else f'camera {args.camera}'}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # AVFoundation reports FOURCC as a signed value; mask to 32 bits before decoding.
    cc = (int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little").decode("ascii", "replace")
    print(f"source: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {fps:.0f} fps, fourcc {cc!r}, timebase {timebase}")
    return cap, timebase, fps


def frame_time(cap, timebase: str, frame_id: int, fps: float, last_t: float | None) -> float:
    """Media time for video (POS_MSEC, fallback frame_id/fps); monotonic for live capture."""
    if timebase == "live":
        return time.monotonic()
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if (t <= 0 and frame_id > 0) or (last_t is not None and t <= last_t):
        t = frame_id / fps
    return t


class Ema:
    def __init__(self, a: float = 0.1):
        self.a, self.v = a, None

    def add(self, x: float) -> float:
        self.v = x if self.v is None else (1 - self.a) * self.v + self.a * x
        return self.v

    def get(self) -> float:
        return self.v or 0.0


def run(args) -> int:
    from ultralytics import YOLO

    device = pick_device(args.device)
    det = YOLO(args.det_weights)
    depth = MonocularDepth(args.depth_weights, device, args.depth_imgsz, args.depth_scale,
                           source=f"yolo26-depth-{args.range_mode.lower()}")
    reticle = MonoCenterRange(args.hfov)
    tracks = TrackRangeManager(ttl_frames=args.track_buffer)
    log = CsvLogger(LOG_DIR, SESSION_COLUMNS)
    bench_log = CsvLogger(LOG_DIR, BENCH_COLUMNS, prefix="bench")
    if args.log:
        print("logging to", log.start())
    cap, timebase, fps = open_source(args)

    show_pip, depth_reading, frame_id, t = True, None, -1, None
    bench_target, bench_n = None, 0
    auto_queue = sorted(BENCH_PRESETS.values()) if args.bench_auto else []
    move_deadline, shot_name = None, None
    fps_ema, det_ema, dep_ema = Ema(), Ema(), Ema()
    loop_prev, annotated, reopens = None, None, 0
    try:
        while not (args.max_frames and frame_id + 1 >= args.max_frames):
            ok, frame = cap.read()
            if not ok and timebase == "live" and reopens < MAX_REOPENS:
                # Some UVC cams (seen on EMEET C960) intermittently fail to start or drop the stream.
                reopens += 1
                print(f"camera read failed after frame {frame_id}; reopening ({reopens}/{MAX_REOPENS})")
                cap.release()
                time.sleep(2.0)  # USB re-enumeration takes a few seconds
                cap, _, _ = open_source(args)
                continue
            if not ok:
                print(f"exit: cap.read() failed after frame {frame_id} (end of video or camera dropped)")
                break
            reopens = 0
            frame_id += 1
            t = frame_time(cap, timebase, frame_id, fps, t)
            now = time.monotonic()
            warm = frame_id >= WARMUP_FRAMES

            res = det.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=args.det_imgsz,
                            conf=args.conf, device=device, verbose=False)[0]
            fresh = frame_id % args.depth_stride == 0
            if fresh:
                depth_reading = depth.estimate(frame, t)
                reticle.feed(depth_reading, host_rx_ts_s=time.monotonic() if timebase == "live" else t)
                if warm:
                    dep_ema.add(depth_reading.inference_ms)
            if warm:
                det_ema.add(sum(res.speed.values()))
            rng = reticle.read(t)
            patch = center_patch_box(frame.shape[:2], args.hfov)

            rows, on_target = [], False
            label_rects = [reticle_label_org(frame, reticle_label(rng, args.range_mode))[2]]  # reserve
            b = res.boxes
            if b.id is not None:  # None until ByteTrack confirms a track
                for xyxy, tid, cls, conf in zip(b.xyxy.cpu().numpy(), b.id.int().tolist(),
                                                b.cls.int().tolist(), b.conf.tolist()):
                    # Only sample depth computed on THIS frame; skipped frames are predict-only.
                    raw = sample_box_depth(depth_reading.depth_map, xyxy) if fresh else None
                    est = tracks.step(tid, t, frame_id, raw)
                    name = res.names[cls]
                    draw_track(frame, xyxy, track_label(tid, name, est.range_m, est.velocity_mps),
                               occupied=label_rects)
                    on_target |= boxes_overlap(xyxy, patch)
                    rows.append(dict(track_id=tid, class_name=name, conf=float(conf), measured=int(est.measured),
                                     raw_depth_m=raw, smooth_depth_m=est.range_m,
                                     velocity_mps=est.velocity_mps, nis=est.nis))
            tracks.evict(frame_id)

            base = dict(timestamp_s=t, timebase=timebase, frame_id=frame_id,
                        depth_source=depth_reading.source if fresh else "none",
                        range_m=rng.range_m, range_valid=int(rng.valid), range_source=rng.source,
                        range_source_ts_s=rng.source_ts_s, range_host_rx_ts_s=rng.host_rx_ts_s)
            for row in rows or [dict(track_id=-1)]:
                log.write(**base, **row)

            # Hands-free bench: countdown -> record -> next distance.
            if auto_queue and bench_target is None and move_deadline is None:
                move_deadline = now + args.bench_wait
            if move_deadline is not None and now >= move_deadline:
                bench_target, bench_n, move_deadline = auto_queue.pop(0), 0, None
                bench_log.start()

            if bench_target is not None and fresh and rng.valid:
                bench_log.write(timestamp_s=t, timebase=timebase, frame_id=frame_id, true_m=bench_target,
                                raw_range_m=rng.range_m * args.depth_scale,  # log unscaled z
                                depth_imgsz=args.depth_imgsz)
                bench_n += 1
                if bench_n >= BENCH_SAMPLES:
                    print(f"bench {bench_target} m done ({bench_n} samples) -> {bench_log.path}")
                    if args.bench_auto:
                        shot_name = f"bench_{bench_target:.1f}m.png"
                    bench_target = None

            if loop_prev is not None and warm:
                fps_ema.add(1.0 / max(now - loop_prev, 1e-6))
            loop_prev = now
            draw_reticle(frame, patch, rng, on_target, args.range_mode)
            if show_pip:
                draw_depth_pip(frame, depth_reading.depth_map)
            bench_txt = f"BENCH {bench_target} m: {bench_n}/{BENCH_SAMPLES}" if bench_target is not None else ""
            mode_txt = "RAW" if args.range_mode == "RAW" else f"CAL s={args.depth_scale:.3f}@{args.depth_imgsz}"
            draw_status(frame, fps_ema.get(), det_ema.get(), dep_ema.get(), device, log.enabled, bench_txt,
                        mode_txt)
            if shot_name:  # screenshot of the frame that finished a bench point, before any banner
                LOG_DIR.mkdir(exist_ok=True)
                cv2.imwrite(str(LOG_DIR / shot_name), frame)
                print("saved", LOG_DIR / shot_name)
                shot_name = None
            if move_deadline is not None:
                draw_banner(frame, f"MOVE TARGET TO {auto_queue[0]} m  ({move_deadline - now:.0f}s)")
            elif bench_target is not None:
                draw_banner(frame, f"HOLD STILL  {bench_target} m  {bench_n}/{BENCH_SAMPLES}", (120, 255, 120))
            annotated = frame
            if args.bench_auto and not auto_queue and bench_target is None and move_deadline is None:
                print("auto bench complete ->", bench_log.path)
                break

            if args.headless:
                continue
            cv2.imshow("vision-rangefinder", frame)  # main thread only on macOS
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print(f"exit: quit key {key} at frame {frame_id}")
                break
            if key == ord("l"):
                print("logging", "on ->" if log.toggle() else "off", log.path or "")
            elif key == ord("d"):
                show_pip = not show_pip
            elif key == ord("s"):
                LOG_DIR.mkdir(exist_ok=True)
                p = LOG_DIR / f"shot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(p), frame)
                print("saved", p)
            elif key in BENCH_PRESETS:
                bench_target, bench_n = BENCH_PRESETS[key], 0
                bench_log.start()
                print(f"bench: hold target at {bench_target} m in the centre patch")
            elif key == ord("0"):
                bench_target = None
    finally:
        cap.release()
        log.stop()
        bench_log.stop()
        if not args.headless:
            cv2.destroyAllWindows()

    if annotated is not None:
        LOG_DIR.mkdir(exist_ok=True)
        cv2.imwrite(str(LOG_DIR / "last_frame.png"), annotated)
    print(f"frames={frame_id + 1} timebase={timebase} fps={fps_ema.get():.1f} "
          f"det_ms={det_ema.get():.1f} depth_ms={dep_ema.get():.1f} device={device} "
          f"log={log.path or '-'}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        list_cameras()
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
