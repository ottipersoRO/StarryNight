#!/usr/bin/env python3
"""Single source of truth for camera device + locked manual settings.
Edit exposure_time_absolute here to change brightness everywhere."""
import subprocess

DEVICE_STR = "/dev/video0"
DEVICE_IDX = 0
WIDTH, HEIGHT = 2592, 1944

CONTROLS = {
    "auto_exposure": 1,                 # 1 = manual
    "exposure_time_absolute": 650,      # <-- BASELINE BRIGHTNESS: change here only
    "gain": 1,                          # keep low (gain amplifies noise)
    "white_balance_automatic": 0,
    "white_balance_temperature": 4600,
    "focus_automatic_continuous": 0,
    "focus_absolute": 750,
    "zoom_absolute": 0,                 # no digital zoom
    "power_line_frequency": 2,          # 60 Hz (US)
}

def apply_controls():
    """Push all CONTROLS to the camera via v4l2-ctl."""
    for k, v in CONTROLS.items():
        subprocess.run(["v4l2-ctl", "-d", DEVICE_STR, f"--set-ctrl={k}={v}"],
                       check=False)
