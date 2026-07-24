#!/usr/bin/env python3
"""Grab a frame from the ELP camera with locked manual settings."""
import cv2
import sys
import subprocess
from datetime import datetime

DEVICE_STR = "/dev/video0"
DEVICE_IDX = 0
WIDTH, HEIGHT = 2592, 1944

# Deterministic camera state — re-applied every run (UVC resets on unplug/reboot).
CONTROLS = {
    "auto_exposure": 1,                  # 1 = Manual
    "exposure_time_absolute": 78,        # tune in the dark; LEDs bright but not clipping
    "gain": 1,                           # keep low: gain amplifies noise -> worse centroids
    "white_balance_automatic": 0,
    "white_balance_temperature": 4600,
    "focus_automatic_continuous": 0,
    "focus_absolute": 750,               # fixed; do not let it hunt
    "zoom_absolute": 0,                  # no digital zoom (crops/upscales = lost resolution)
    "power_line_frequency": 2,           # 60 Hz (US)
}

def apply_controls():
    for name, val in CONTROLS.items():
        subprocess.run(
            ["v4l2-ctl", "-d", DEVICE_STR, f"--set-ctrl={name}={val}"],
            check=False,
        )

def main():
    apply_controls()

    cap = cv2.VideoCapture(DEVICE_IDX, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit("ERROR: could not open camera")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    for _ in range(10):        # let the pipeline flush stale frames
        cap.read()

    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("ERROR: failed to grab frame")

    print(f"Got frame: shape={frame.shape}, dtype={frame.dtype}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"cv_{stamp}.png"
    cv2.imwrite(fname, frame)
    print(f"Saved {fname}")

if __name__ == "__main__":
    main()
