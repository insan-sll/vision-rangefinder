# vision-rangefinder

Phase 1 of an EO / LiDAR / thermal sensor-fusion rig: a real-time electro-optical (EO) detection, tracking and monocular-depth ranging baseline on a single USB webcam.

Phase 1 exists to do two things:

1. **Build the pipeline that later sensors plug into.** Real-time detection and multi-object tracking (`yolo26` + ByteTrack), a per-track 1D constant-velocity Kalman filter with NIS gating, a telemetry schema that already carries sensor clock fields, and hardware-agnostic sensor protocols (`DepthMapSource`, `RangeSensor`).
2. **Measure where monocular depth fails.** These measurements set the requirements for Phase 2: a TF-Luna 1D LiDAR (boresight ground-truth range) and an MLX90640 32×24 thermal array, bridged over USB serial by a Raspberry Pi Pico.

## Demo gallery

Offline pipeline runs on public sample imagery (two public-domain photos, one Ultralytics sample image): headless replay on Apple Silicon (MPS), `yolo26s` @ 640 + ByteTrack, `yolo26n-depth` @ 384, **RAW** mode. They show multi-target tracking, Kalman state readout and relative depth ordering. Absolute `Z` values on stock photos are uncalibrated (unknown camera intrinsics); calibrated ranging (`CAL`) is benchmarked separately on the EMEET C960 webcam [below](#monocular-depth-benchmark).

![Urban multi-target scene](docs/demo_urban.png)
*Urban, static frame: seven vehicles tracked at distinct depths (≈ 9 m near-right to ≈ 26 m far); the inset spans 7–45 m.*

![Aircraft on runway](docs/demo_aerial.png)
*Aircraft, static frame: airframe and crew tracked; depth separates the near nose from the far engine and background. Residual ±0.1 m/s on a still frame is depth noise passing the filter.*

![Simulated approach](docs/demo_zoom.png)
*Simulated approach: 1.0→1.5× digital zoom over 3 s; all three tracks report closing range-rate (−0.42 to −0.58 m/s). A digital zoom is not real motion; this exercises the filter, not depth accuracy.*

Sources: urban, [FHWA photo #51357 "Woodward Avenue"](https://fhwaapps.fhwa.dot.gov/bywaysp/photos/51357), Dennis Adams / U.S. Federal Highway Administration, public domain. Aircraft, ["WB-57 on runway"](https://commons.wikimedia.org/wiki/File:WB-57_on_runway.jpg), NASA/MSFC/JSC via Wikimedia Commons, public domain. Simulated approach, `bus.jpg` sample image bundled with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Regenerate with `scripts/make_sample.py --image <photo> --zoom-end 1.0` and `src.app --source <clip> --headless`.

## Pipeline

| Stage | Implementation |
|---|---|
| Detection + tracking | `yolo26n` / `yolo26s` + ByteTrack, stable track IDs |
| Dense depth | `yolo26n-depth`, per-pixel metric depth; box range = median of the inner 40% of the box |
| Per-track filter | constant-velocity Kalman on `[range, range-rate]`, discrete white-acceleration `Q(dt)`, range-proportional `R` with a floor, NIS gate (χ²₁ > 9), re-init after 3 consecutive rejections, reset on `dt > 1 s` |
| Boresight range | median depth in a centre patch sized to TF-Luna's ~2° beam (`RangeSensor`); Phase 2 swaps in the LiDAR behind the same interface |
| Calibration | 1-parameter scale, fitted by `src.bench`, stored as JSON with the depth inference size; HUD shows `RAW` or `CAL` |
| Telemetry | CSV per track per frame, including `range_source_ts_s` / `range_host_rx_ts_s` / `range_valid` for sensor clock offset and dropped packets |

On frames where depth inference is skipped (`--depth-stride`), the filter **predicts only**; a stale depth map is never sampled with current boxes. Video replay uses media time and live capture uses `time.monotonic()`; the CSV records which (`timebase`).

## Setup

macOS, Apple Silicon, Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q          # 46 tests, offline: no camera, GPU or weights
```

## Run

Launch from Terminal.app so the camera permission attaches to the terminal.

```bash
.venv/bin/python -m src.app --list-cameras
.venv/bin/python -m src.app --camera 0 --hfov 70                              # RAW mono range
.venv/bin/python -m src.app --camera 0 --calib calib/emeet_c960_384.json      # CAL mode
.venv/bin/python -m src.app --camera 0 --det-weights yolo26s.pt --det-imgsz 640
.venv/bin/python -m src.app --source clip.mp4 --headless --log                # replay
```

Hotkeys: `Q`/`Esc` quit · `L` CSV on/off · `D` depth inset · `S` screenshot · `1`–`5` bench · `0` cancel bench.

Camera indices on macOS are unstable while an iPhone is offered as a Continuity Camera; disable it for a fixed index. The app reopens the camera up to 10 times if a UVC webcam fails to start or drops the stream.

## Monocular depth benchmark

`--bench-auto` runs hands-free: an on-screen prompt gives 20 s to move the target to each mark (0.5 / 1.0 / 1.5 / 2.0 / 3.0 m), then 30 fresh boresight depth samples are recorded per mark. `src.bench` reduces each mark to its median and scores calibration models by leave-one-out: every point is predicted by parameters fitted on the other points only.

```bash
.venv/bin/python -m src.app --camera 0 --bench-auto --bench-wait 20
.venv/bin/python -m src.bench logs/bench_<stamp>.csv --out calib/<camera>_<imgsz>.json
```

**Setup:** EMEET SmartCam C960 at 1280×720, depth `yolo26n-depth` at 384 px, a white pillow as target in a light-walled hallway. Ground truth from the iPhone Measure app (AR), not a tape, so it carries its own error of a few centimetres (not quantified). Single scene, n = 5.

| Ground truth (m) | Raw mono (m) | Scaled, LOO (m) | Signed error (m) | Error % | Frames |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 1.052 | 0.707 | +0.207 | +41.4% | 30 |
| 1.00 | 1.631 | 1.053 | +0.053 | +5.3% | 30 |
| 1.50 | 2.018 | 1.193 | -0.307 | -20.5% | 30 |
| 2.00 | 2.237 | 1.322 | -0.678 | -33.9% | 30 |
| 3.00 | 5.257 | 3.532 | +0.532 | +17.7% | 30 |

MAE raw 0.839 m · MAE scaled (LOO) 0.355 m · scale s = 1.631 (`calib/emeet_c960_384.json`)

| Calibration model | LOO MAE (m) |
|---|---:|
| scale, `d = z / s` | **0.355** |
| affine, `z = a·d + b` | 0.826 |
| log-affine (power law), `log z = a·log d + b` | 1.396 |
| inverse depth, `1/z = a/d + b` | 1.634 |

With five points, every 2-parameter model is fitted on four and extrapolates badly at 3 m (+2.7 m to −7.0 m). The 1-parameter scale is the only model this data supports, so it is the shipped calibration.

### Phase 1 limitations

- **Scale ambiguity.** A single image does not determine absolute scale; the network infers it from learned priors. Raw depth is monotonic over 0.5–2 m but compresses that range and overshoots at 3 m, so no single scale factor fits all distances.
- **Resolution-dependent metric scale.** The depth head's output scale shifts with inference size: on the same frame, centre depth reads 10.9 m at 384 px, 7.4 m at 512, 5.3 m at 640 and 4.4 m at 768 (the training size is 768). A calibration is therefore only valid at the `--depth-imgsz` it was fitted at; the app refuses a mismatched calibration file. Accuracy at 768 px on this camera is not yet benchmarked.
- **Intrinsics bias.** The network never sees this webcam's focal length or field of view. A wider-than-training FOV makes objects look smaller and pushes estimates long.
- **Texture dependence.** Low-texture and dark surfaces fail. A first benchmark run with a black tablet held in front of a black door was discarded: at 0.5 m the tablet read 4.8 m (placed behind the adjacent walls), and at 2–3 m the patch measured the door instead of the target.
- **Statistics.** Five points from one scene with AR ground truth. This characterises failure modes; it is not an accuracy specification.
- **Detection vocabulary.** The detector knows the 80 COCO classes only. Objects outside them get no box; the boresight range still measures them.

Phase 2 addresses the first four directly: TF-Luna supplies physical range at the boresight to calibrate and validate mono depth online, and the thermal array adds a modality that does not depend on visible texture.

## Latency

MacBook Air M1 (8 GB), MPS, ultralytics 8.4.227, torch 2.15, 1280×720 live capture, depth every 2nd frame. The first 20 frames (warm-up) are excluded; model times come from `results.speed`.

| Detector | Detection + ByteTrack | Depth @ 384 | Loop rate |
|---|---:|---:|---:|
| `yolo26n` @ 480 (headless) | 20.5 ms | 8.1 ms | 12.9 Hz |
| `yolo26s` @ 640 (with HUD) | 32.4 ms | 9.3 ms | 10.7 Hz |

## Depth model contract

Checked against the installed package with `scripts/smoke_depth.py` and the head source:

- `yolo26n-depth` predicts log-depth, clamped to [−4, 5], and outputs `exp(·)` in metres (0.02–148 m). It is metric, not relative depth or disparity.
- The checkpoint ships a built-in scale-only calibration (`cal_b = −0.194`, ≈ ×0.82).
- `results.depth.data` is float32 and aligned to the frame's `orig_shape`; the app fails loudly if that ever changes.
- The heatmap inset clips to the 2nd–98th percentile of valid pixels (sanity-bounded to 0.2–150 m), so outlier pixels cannot stretch the colormap, indoors or outdoors.

## Code layout

```text
src/ranging.py         box depth sampler, RangeKalman1D, TrackRangeManager (pure NumPy)
src/depth_provider.py  DepthMapSource / RangeSensor protocols, MonocularDepth, MonoCenterRange, TFLunaSerialRange stub
src/bench.py           calibration-model comparison, leave-one-out evaluation, calibration JSON
src/telemetry.py       CSV logger (session and bench schemas)
src/hud.py             draw functions, robust depth normalisation
src/app.py             CLI, capture loop, timebase, calibration loading, hands-free bench
calib/                 calibration files (scale + depth inference size)
scripts/               smoke_depth.py (model contract), make_sample.py (image -> replay clip, optional zoom)
docs/                  demo gallery frames
tests/                 46 unit tests, offline
```

## Telemetry schema

`timestamp_s, timebase, frame_id, track_id, class_name, conf, measured, raw_depth_m, smooth_depth_m, velocity_mps, nis, depth_source, range_m, range_valid, range_source, range_source_ts_s, range_host_rx_ts_s`

`track_id = -1` marks a frame without confirmed tracks; `measured = 0` marks a predict-only step; `depth_source` ends in `-raw` or `-cal`.

## Phase 2

- `TFLunaSerialRange`: Pico H forwards TF-Luna UART frames (9-byte, `0x59 0x59` header, checksum) over USB serial. The host stamps arrival time, keeps the Pico tick for clock-offset estimation, and flags bad checksums or low signal as `valid = False`.
- Mono depth and LiDAR run side by side, not as replacements, so every frame yields a paired mono/laser range for online scale estimation.
- MLX90640 thermal (I²C, 32×24) for per-track temperature and rejection of cold decoys.
