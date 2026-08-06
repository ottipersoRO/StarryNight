#!/usr/bin/env python3
"""Grab one frame with locked settings -> latest.png (overwrites each run)."""
import cv2, sys
from camera_config import DEVICE_IDX, WIDTH, HEIGHT, apply_controls

def main():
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
    print(f"shape={frame.shape} mean={g.mean():.1f} max={g.max()} "
          f"sat={(g>=254).mean()*100:.1f}%")
    cv2.imwrite("latest.png", frame)
    print("Saved latest.png")

if __name__ == "__main__":
    main()
