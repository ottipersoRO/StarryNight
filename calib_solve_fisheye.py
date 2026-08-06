#!/usr/bin/env python3
"""ChArUco calibration using the FISHEYE model (for wide/barrel lenses)."""
import cv2, glob, numpy as np

SQUARES_X, SQUARES_Y = 15, 11
SQUARE_LENGTH_MM = 17.0
MARKER_LENGTH_MM = 12.5
DICT = cv2.aruco.DICT_4X4_250

aruco_dict = cv2.aruco.getPredefinedDictionary(DICT)
board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y),
                               SQUARE_LENGTH_MM, MARKER_LENGTH_MM, aruco_dict)
detector = cv2.aruco.CharucoDetector(board)
obj_all = board.getChessboardCorners()

objpoints, imgpoints, img_size = [], [], None
files = sorted(glob.glob("calib_images/*.png"))
if not files:
    raise SystemExit("No images in calib_images/")

for f in files:
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
    img_size = gray.shape[::-1]
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_ids is not None and len(ch_ids) >= 8:
        ids = ch_ids.flatten()
        # fisheye wants object pts shaped (1, N, 3) and image pts (1, N, 2)
        objpoints.append(obj_all[ids].astype(np.float64).reshape(1, -1, 3))
        imgpoints.append(ch_corners.reshape(1, -1, 2).astype(np.float64))
        print(f"{f}: {len(ids):3d} corners")
    else:
        print(f"{f}: SKIPPED")

n = len(objpoints)
print(f"\nUsing {n} images.")
if n < 8:
    raise SystemExit("Need >=8 good images.")

K = np.zeros((3, 3)); D = np.zeros((4, 1))
rvecs = [np.zeros((1,1,3), np.float64) for _ in range(n)]
tvecs = [np.zeros((1,1,3), np.float64) for _ in range(n)]
flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
         cv2.fisheye.CALIB_FIX_SKEW |
         cv2.fisheye.CALIB_CHECK_COND)

try:
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints, imgpoints, img_size, K, D, rvecs, tvecs, flags,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
except cv2.error as e:
    # CHECK_COND throws on a bad frame; retry without it and report
    print("\nCHECK_COND tripped (a bad frame). Retrying without it...")
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints, imgpoints, img_size, K, D, rvecs, tvecs, flags,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))

print("\n=== FISHEYE RESULTS ===")
print(f"Reprojection error (RMS): {rms:.4f} px   (want < ~0.5)")
print(f"fx, fy: {K[0,0]:.1f}, {K[1,1]:.1f}")
print(f"cx, cy: {K[0,2]:.1f}, {K[1,2]:.1f}")
print(f"D (fisheye): {D.ravel()}")

np.savez("camera_intrinsics_fisheye.npz", K=K, D=D, img_size=img_size, rms=rms, model="fisheye")
print("\nSaved -> camera_intrinsics_fisheye.npz")
