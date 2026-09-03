#!/usr/bin/env python3
"""Timestamped continuous capture for membrane-rotation datasets."""
import cv2, time, os, json, sys
from camera_config import DEVICE_IDX, WIDTH, HEIGHT, CONTROLS, apply_controls

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 400
TARGET_FPS = 1.0
SESSION = time.strftime("rot_%Y%m%d_%H%M%S")

os.makedirs(SESSION, exist_ok=True)
apply_controls()
cap = cv2.VideoCapture(DEVICE_IDX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
for _ in range(8): cap.read()

meta = {"controls": CONTROLS, "target_fps": TARGET_FPS,
        "deg_per_s_nominal": 2.0, "start_unix": time.time(),
        "geometry_note": "FILL: cam->membrane, source->membrane, source->cam (mm)"}
frames, t0, period = [], time.time(), 1.0 / TARGET_FPS
n = 0
while time.time() - t0 < DURATION_S:
    tick = time.time()
    ok, frame = cap.read()
    if not ok: continue
    ts = time.time()
    cv2.imwrite(f"{SESSION}/f_{n:04d}.png", frame)
    frames.append({"i": n, "t": ts - t0})
    n += 1
    if n % 10 == 0: print(f"{n} frames, t={ts-t0:5.1f}s")
    sleep = period - (time.time() - tick)
    if sleep > 0: time.sleep(sleep)
cap.release()
meta["frames"] = frames
with open(f"{SESSION}/meta.json", "w") as f: json.dump(meta, f, indent=2)
print(f"\n{n} frames -> {SESSION}/  ({n/(time.time()-t0):.2f} fps actual)")
