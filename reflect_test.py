#!/usr/bin/env python3
"""Capture a reflection scene, detect spots, report count/size/peaks + undistorted coords."""
import cv2, numpy as np, sys
from camera_config import DEVICE_IDX, WIDTH, HEIGHT, apply_controls
from centroid import find_spots
from undistort import undistort_points

apply_controls()
cap = cv2.VideoCapture(DEVICE_IDX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
for _ in range(8):
    cap.read()
ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit("capture failed")

mono = frame.max(axis=2).astype(np.uint8)     # color-agnostic brightness
print(f"frame: mean={mono.mean():.1f} max={mono.max()} "
      f"sat={(mono>=254).mean()*100:.3f}%")

spots = find_spots(mono, thresh_rel=0.4, min_area=5)
print(f"\ndetected {len(spots)} spots")
print(f"{'x':>9} {'y':>9} {'area':>6} {'peak':>6} {'~sigma':>7}")
for s in sorted(spots, key=lambda s: -s["area"])[:25]:
    sigma_est = np.sqrt(s["area"] / np.pi) / 1.5   # rough: radius/1.5
    print(f"{s['x']:9.2f} {s['y']:9.2f} {s['area']:6d} "
          f"{s['peak']:6.0f} {sigma_est:7.2f}")

if spots:
    iso = [s for s in spots if s["area"] < 400]    # skip merged arcs
    if iso:
        sig = np.array([np.sqrt(s["area"]/np.pi)/1.5 for s in iso])
        print(f"\nisolated spots (area<400): {len(iso)}")
        print(f"sigma: median={np.median(sig):.2f}px  "
              f"p10={np.percentile(sig,10):.2f}  p90={np.percentile(sig,90):.2f}")
    u = undistort_points([(s["x"], s["y"]) for s in spots[:5]])
    print("\nundistorted coords (first 5):")
    for (x, y) in u:
        print(f"  ({x:8.2f},{y:8.2f})")

vis = frame.copy()
for s in spots:
    cv2.circle(vis, (int(s["x"]), int(s["y"])), 18, (0, 0, 255), 2)
cv2.imwrite("reflect_annotated.png", vis)
cv2.imwrite("reflect_raw.png", frame)
print("\nwrote reflect_annotated.png + reflect_raw.png")
