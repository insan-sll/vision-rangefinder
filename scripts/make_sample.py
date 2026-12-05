"""Turn a still image into a replay clip for headless pipeline runs.

A centre crop at 16:9 is written for --frames frames; --zoom-end > 1 adds a slow digital zoom
(a simulated approach). A digital zoom is not real motion: use it to exercise the tracker and the
velocity readout, never to benchmark depth.

Run: .venv/bin/python scripts/make_sample.py --image photo.jpg --out samples/clip.mp4 --zoom-end 1.0
"""
import argparse
from pathlib import Path

import cv2
from ultralytics.utils import ASSETS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--image", default=str(ASSETS / "bus.jpg"))
p.add_argument("--out", default="samples/synthetic_approach.mp4")
p.add_argument("--frames", type=int, default=90)
p.add_argument("--zoom-end", type=float, default=1.5, help="1.0 = static clip")
a = p.parse_args()

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
img = cv2.imread(a.image)
if img is None:
    raise SystemExit(f"cannot read {a.image}")
h, w = img.shape[:2]
W, H = 1280, 720
vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
for i in range(a.frames):
    z = 1.0 + (a.zoom_end - 1.0) * i / max(a.frames - 1, 1)
    cw = min(w, int(h * W / H)) / z                     # widest 16:9 crop that fits, then zoom
    ch = cw * H / W
    x0, y0 = int((w - cw) / 2), int((h - ch) / 2)
    vw.write(cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (W, H), interpolation=cv2.INTER_AREA))
vw.release()
print("wrote", out, f"{a.frames} frames, zoom 1.0 -> {a.zoom_end}")
