#!/usr/bin/env python3
"""Capture a frame and save it undistorted -> latest_undistorted.png
Quick visual check of what the camera sees, lens distortion removed."""
import cv2, numpy as np, sys
from camera_config import DEVICE_IDX, WIDTH, HEIGHT, apply_controls

BALANCE = 0.0        # 0 = crop to valid pixels (clean edges); 1 = keep full FoV

d = np.load("camera_intrinsics_fisheye.npz")
K, D = d["K"], d["D"]
print(f"using calibration: RMS={float(d['rms']):.4f} px, fx={K[0,0]:.1f}")

apply_controls()
cap = cv2.VideoCapture(DEVICE_IDX, cv2.CAP_V4L2)
if not cap.isOpened():
    sys.exit("ERROR: could not open camera")
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
for _ in range(8):
    cap.read()
ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit("ERROR: failed to grab frame")

g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
print(f"mean={g.mean():.1f} max={g.max()} sat={(g>=254).mean()*100:.2f}%")

h, w = frame.shape[:2]
newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
    K, D, (w, h), np.eye(3), balance=BALANCE)
m1, m2 = cv2.fisheye.initUndistortRectifyMap(
    K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
undist = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)

cv2.imwrite("latest_raw.png", frame)
cv2.imwrite("latest_undistorted.png", undist)
print("wrote latest_raw.png + latest_undistorted.png")
