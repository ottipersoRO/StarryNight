#!/usr/bin/env python3
"""Undistort an image using saved intrinsics."""
import cv2, numpy as np, sys

d = np.load("camera_intrinsics.npz")
K, dist = d["K"], d["dist"]
src = sys.argv[1] if len(sys.argv) > 1 else "calib_images/calib_00.png"
img = cv2.imread(src)
if img is None: raise SystemExit(f"Couldn't read {src}")

h, w = img.shape[:2]
newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
undist = cv2.undistort(img, K, dist, None, newK)
cv2.imwrite("undistort_before.png", img)
cv2.imwrite("undistort_after.png", undist)
print("Wrote undistort_before.png / undistort_after.png")
