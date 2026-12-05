"""Step 2 smoke test: verify the depth/detection output contract before trusting it in app code.

Run: .venv/bin/python scripts/smoke_depth.py
"""
import inspect
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ASSETS

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print("ultralytics:", ultralytics.__version__, "| torch:", torch.__version__, "| device:", dev)

# Non-square frame so letterbox/shape bugs are visible.
img = cv2.imread(str(ASSETS / "bus.jpg"))
frame = cv2.resize(img, (1280, 720))

dep = YOLO("yolo26n-depth.pt")
print("depth task:", dep.task)
for _ in range(3):  # first call includes MPS warm-up
    t0 = time.monotonic()
    r = dep.predict(frame, imgsz=384, device=dev, verbose=False)[0]
    print(f"wall {1000 * (time.monotonic() - t0):.1f} ms | speed {r.speed}")

print("result attrs with 'depth':", [a for a in dir(r) if "depth" in a.lower()])
d_obj = r.depth
print("type(r.depth):", type(d_obj))
print("public attrs:", [a for a in dir(d_obj) if not a.startswith("_")])
data = d_obj.data if hasattr(d_obj, "data") else d_obj
d = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
print("raw shape:", d.shape, "dtype:", d.dtype, "| orig_shape:", r.orig_shape)
d2 = np.squeeze(d)
fin = np.isfinite(d2)
print("squeezed:", d2.shape, "finite frac:", float(fin.mean()))
print("min/max/median m:", float(d2[fin].min()), float(d2[fin].max()), float(np.median(d2[fin])))
mx = float(d2[fin].max())
print("frac within 1% of max (saturation check):", float((d2[fin] >= 0.99 * mx).mean()))
print("aligned to orig_shape:", d2.shape[:2] == tuple(r.orig_shape[:2]))
h = d2.shape[0]
print("median top 20% / bottom 20%:", float(np.nanmedian(d2[: h // 5])), float(np.nanmedian(d2[-h // 5 :])))

# Saturation probe: flat featureless frame.
sky = np.full((720, 1280, 3), (235, 206, 135), np.uint8)
rs = dep.predict(sky, imgsz=384, device=dev, verbose=False)[0]
ds = np.squeeze(rs.depth.data.cpu().numpy() if hasattr(rs.depth, "data") else rs.depth)
print("flat frame max/median:", float(np.nanmax(ds)), float(np.nanmedian(ds)))

print("calibrate:", hasattr(dep, "calibrate"))
if hasattr(dep, "calibrate"):
    print("calibrate signature:", inspect.signature(dep.calibrate))

det = YOLO("yolo26n.pt")
rt = det.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=480, device=dev, verbose=False)[0]
print("track: n boxes", len(rt.boxes), "| ids", None if rt.boxes.id is None else rt.boxes.id.tolist())
print("track orig_shape:", rt.orig_shape, "| speed", rt.speed)
