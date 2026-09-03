#!/usr/bin/env python3
"""Undistort using the saved fisheye calibration."""
import cv2, numpy as np

_d = np.load("camera_intrinsics_fisheye.npz")
K, D = _d["K"], _d["D"]
_maps = {}

def undistort(img, balance=0.0):
    """Undistort a full image (for viewing, not measurement)."""
    h, w = img.shape[:2]
    key = (w, h, balance)
    if key not in _maps:
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=balance)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
        _maps[key] = (m1, m2, newK)
    m1, m2, newK = _maps[key]
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR), newK

def undistort_points(pts):
    """Undistort (x,y) centroids directly — the measurement path.
    More accurate than centroiding a remapped image."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(p, K, D, P=K).reshape(-1, 2)
