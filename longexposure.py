#!/usr/bin/env python3
"""Max-project a rotation session into a synthetic long-exposure image."""
import cv2, glob, sys
import numpy as np

session = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("rot_*"))[-1]
files = sorted(glob.glob(f"{session}/f_*.png"))
print(f"{len(files)} frames from {session}")

acc = None
for i, f in enumerate(files):
    img = cv2.imread(f)
    acc = img if acc is None else np.maximum(acc, img)
    if i % 50 == 0: print(f"  {i}/{len(files)}")

out = f"{session}_longexposure.png"
cv2.imwrite(out, acc)
print(f"wrote {out}")
