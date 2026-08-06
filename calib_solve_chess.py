#!/usr/bin/env python3
"""Fisheye calibration from a plain checkerboard, with per-image error rejection."""
import cv2, glob, numpy as np

COLS, ROWS = 17, 17          # INNER corners (18x18 squares)
SQUARE_MM = 15.0
REJECT_ABOVE = 1.0

PATTERN = (COLS, ROWS)
objp = np.zeros((COLS*ROWS, 3), np.float64)
objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_MM

flags_find = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
              cv2.CALIB_CB_FAST_CHECK)
crit_sub = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)

def detect_all():
    op, ip, names, size = [], [], [], None
    for f in sorted(glob.glob("calib_images/*.png")):
        gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, PATTERN, flags_find)
        if not ok:
            print(f"{f}: NOT FOUND"); continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit_sub)
        op.append(objp.reshape(1, -1, 3).copy())
        ip.append(corners.reshape(1, -1, 2).astype(np.float64))
        names.append(f)
        print(f"{f}: {len(corners)} corners")
    return op, ip, names, size

def solve(op, ip, size):
    n = len(op)
    K = np.zeros((3, 3)); D = np.zeros((4, 1))
    rv = [np.zeros((1,1,3)) for _ in range(n)]
    tv = [np.zeros((1,1,3)) for _ in range(n)]
    fl = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms, K, D, rv, tv = cv2.fisheye.calibrate(op, ip, size, K, D, rv, tv, fl, crit)
    per = []
    for i in range(n):
        proj, _ = cv2.fisheye.projectPoints(op[i], rv[i], tv[i], K, D)
        e = np.sqrt(((proj.reshape(-1,2) - ip[i].reshape(-1,2))**2).sum(1).mean())
        per.append(e)
    return rms, K, D, np.array(per)

op, ip, names, size = detect_all()
print(f"\nDetected in {len(op)} images.")
if len(op) < 8: raise SystemExit("Need >=8 good images.")

rms, K, D, per = solve(op, ip, size)
print(f"\nRound 1 RMS: {rms:.3f} px")
print("Worst frames:")
for i in np.argsort(per)[::-1][:5]:
    print(f"  {names[i]}: {per[i]:.2f} px")

keep = [i for i in range(len(op)) if per[i] <= REJECT_ABOVE]
if 10 <= len(keep) < len(op):
    print(f"\nDropping {len(op)-len(keep)} frames >{REJECT_ABOVE}px, re-solving with {len(keep)}...")
    rms, K, D, per = solve([op[i] for i in keep], [ip[i] for i in keep], size)
    print(f"Round 2 RMS: {rms:.3f} px")

print(f"\n=== FINAL ===\nRMS: {rms:.4f} px   (want < ~0.5)")
print(f"fx,fy: {K[0,0]:.1f}, {K[1,1]:.1f}   cx,cy: {K[0,2]:.1f}, {K[1,2]:.1f}")
print(f"D: {D.ravel()}")
np.savez("camera_intrinsics_fisheye.npz", K=K, D=D, img_size=size, rms=rms, model="fisheye")
print("Saved -> camera_intrinsics_fisheye.npz")
