#!/usr/bin/env python3
import cv2, numpy as np, sys
d = np.load("camera_intrinsics_fisheye.npz")
K, D = d["K"], d["D"]
src = sys.argv[1] if len(sys.argv) > 1 else "calib_images/calib_00.png"
img = cv2.imread(src)
h, w = img.shape[:2]
newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
    K, D, (w, h), np.eye(3), balance=0.0)
map1, map2 = cv2.fisheye.initUndistortRectifyMap(
    K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
undist = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
cv2.imwrite("undistort_after_fisheye.png", undist)
print("Wrote undistort_after_fisheye.png")
