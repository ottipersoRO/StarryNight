#!/usr/bin/env python3
"""Detect ChArUco corners and solve intrinsics (rational model for wide lens)."""
import cv2, glob, numpy as np

# ---- YOUR MEASURED BOARD ----
SQUARES_X, SQUARES_Y = 15, 11
SQUARE_LENGTH_MM = 17.0
MARKER_LENGTH_MM = 12.5
DICT = cv2.aruco.DICT_4X4_250
# -----------------------------

aruco_dict = cv2.aruco.getPredefinedDictionary(DICT)
board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y),
                               SQUARE_LENGTH_MM, MARKER_LENGTH_MM, aruco_dict)
detector = cv2.aruco.CharucoDetector(board)
obj_all = board.getChessboardCorners()          # (Ncorners, 3) in mm

objpoints, imgpoints, img_size = [], [], None
files = sorted(glob.glob("calib_images/*.png"))
if not files:
    raise SystemExit("No images in calib_images/ — run calib_capture.py first")

saved_overlay = False
for f in files:
    img = cv2.imread(f)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_size = gray.shape[::-1]
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_ids is not None and len(ch_ids) >= 8:
        ids = ch_ids.flatten()
        objpoints.append(obj_all[ids].astype(np.float32))
        imgpoints.append(ch_corners.reshape(-1, 2).astype(np.float32))
        print(f"{f}: {len(ids):3d} corners")
        if not saved_overlay:                    # save one detection overlay to verify
            vis = img.copy()
            cv2.aruco.drawDetectedCornersCharuco(vis, ch_corners, ch_ids)
            cv2.imwrite("detect_check.png", vis); saved_overlay = True
    else:
        print(f"{f}: SKIPPED (too few corners)")

print(f"\nUsing {len(objpoints)} images.")
if len(objpoints) < 8:
    raise SystemExit("Need >=8 good images — recapture with the board more visible/varied.")

flags = cv2.CALIB_RATIONAL_MODEL                 # 8-coeff radial for the wide lens
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_size, None, None, flags=flags)

print("\n=== RESULTS ===")
print(f"Reprojection error (RMS): {rms:.4f} px   (want < ~0.5)")
print(f"fx, fy: {K[0,0]:.1f}, {K[1,1]:.1f}")
print(f"cx, cy: {K[0,2]:.1f}, {K[1,2]:.1f}   (image center ~{img_size[0]/2:.0f}, {img_size[1]/2:.0f})")
print(f"dist: {dist.ravel()}")

np.savez("camera_intrinsics.npz", K=K, dist=dist, img_size=img_size, rms=rms, flags=flags)
print("\nSaved -> camera_intrinsics.npz  (and detect_check.png to verify detection)")
