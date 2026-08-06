#!/usr/bin/env python3
"""Capture ChArUco calibration images. ENTER = grab, Ctrl-C = done.
Continues numbering from existing files so you can add across sessions."""
import cv2, os, glob, re
from camera_config import DEVICE_IDX, WIDTH, HEIGHT, apply_controls

OUTDIR = "calib_images"

def next_index():
    os.makedirs(OUTDIR, exist_ok=True)
    nums = [int(m.group(1)) for f in glob.glob(f"{OUTDIR}/calib_*.png")
            if (m := re.search(r"calib_(\d+)\.png", f))]
    return max(nums) + 1 if nums else 0

def main():
    apply_controls()
    cap = cv2.VideoCapture(DEVICE_IDX, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit("ERROR: could not open camera")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    n = next_index()
    print(f"Starting at calib_{n:02d}. ENTER = capture, Ctrl-C = done")
    try:
        while True:
            input(f"[next: calib_{n:02d}] ready> ")
            for _ in range(8):
                cap.read()
            ok, frame = cap.read()
            if not ok:
                print("  grab failed, retry"); continue
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fn = os.path.join(OUTDIR, f"calib_{n:02d}.png")
            cv2.imwrite(fn, frame); n += 1
            print(f"  saved {fn} | mean={g.mean():5.1f} "
                  f"max={g.max():3d} sat={(g>=254).mean()*100:4.1f}%")
    except KeyboardInterrupt:
        cap.release()
        print(f"\nDone. {len(glob.glob(OUTDIR+'/calib_*.png'))} images total in {OUTDIR}/")

if __name__ == "__main__":
    main()
