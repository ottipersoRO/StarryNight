#!/usr/bin/env python3
"""Fisheye calibration with per-image error reporting + auto-reject of bad frames."""
import cv2, glob, numpy as np

SQUARES_X, SQUARES_Y = 15, 11
SQUARE_LENGTH_MM, MARKER_LENGTH_MM = 17.0, 12.5
DICT = cv2.aruco.DICT_4X4_250
REJECT_ABOVE = 1.0     # drop frames whose per-image RMS exceeds this (px), then re-solve

aruco_dict = cv2.aruco.getPredefinedDictionary(DICT)
board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_MM, MARKER_LENGTH_MM, aruco_dict)
detector = cv2.aruco.CharucoDetector(board)
obj_all = board.getChessboardCorners()

def detect_all():
    objp, imgp, names = [], [], []
    size = None
    for f in sorted(glob.glob("calib_images/*.png")):
        gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ch, ids, _, _ = detector.detectBoard(gray)
        if ids is not None and len(ids) >= 8:
            i = ids.flatten()
            objp.append(obj_all[i].astype(np.float64).reshape(1, -1, 3))
            imgp.append(ch.reshape(1, -1, 2).astype(np.float64))
            names.append(f)
    return objp, imgp, names, size

def solve(objp, imgp, size):
    n = len(objp)
    K = np.zeros((3, 3)); D = np.zeros((4, 1))
    rv = [np.zeros((1, 1, 3)) for _ in range(n)]
    tv = [np.zeros((1, 1, 3)) for _ in range(n)]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms, K, D, rv, tv = cv2.fisheye.calibrate(objp, imgp, size, K, D, rv, tv, flags, crit)
    # per-image error
    per = []
    for i in range(n):
        proj, _ = cv2.fisheye.projectPoints(objp[i], rv[i], tv[i], K, D)
        e = np.sqrt(((proj.reshape(-1, 2) - imgp[i].reshape(-1, 2))**2).sum(1).mean())
        per.append(e)
    return rms, K, D, np.array(per)

objp, imgp, names, size = detect_all()
print(f"Detected in {len(objp)} images.\n")

rms, K, D, per = solve(objp, imgp, size)
print(f"Round 1 RMS: {rms:.3f} px")
order = np.argsort(per)[::-1]
print("Worst frames:")
for i in order[:5]:
    print(f"  {names[i]}: {per[i]:.2f} px")

keep = [i for i in range(len(objp)) if per[i] <= REJECT_ABOVE]
if len(keep) >= 10 and len(keep) < len(objp):
    print(f"\nDropping {len(objp)-len(keep)} frames over {REJECT_ABOVE}px, re-solving with {len(keep)}...")
    rms, K, D, per = solve([objp[i] for i in keep], [imgp[i] for i in keep], size)
    print(f"Round 2 RMS: {rms:.3f} px")

print(f"\n=== FINAL ===\nRMS: {rms:.4f} px   (want < ~0.5)")
print(f"fx,fy: {K[0,0]:.1f}, {K[1,1]:.1f}   cx,cy: {K[0,2]:.1f}, {K[1,2]:.1f}")
print(f"D: {D.ravel()}")
np.savez("camera_intrinsics_fisheye.npz", K=K, D=D, img_size=size, rms=rms, model="fisheye")
print("Saved -> camera_intrinsics_fisheye.npz")
