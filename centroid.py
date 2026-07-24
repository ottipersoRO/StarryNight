#!/usr/bin/env python3
"""Spot detection + subpixel centroiding, validated on synthetic data."""
import numpy as np
import cv2


def find_spots(gray, thresh_rel=0.5, min_area=5):
    """Find bright blobs in a grayscale image and return subpixel centroids.

    gray       : 2D uint8 array (single channel).
    thresh_rel : threshold as a fraction of the image max (0-1).
    min_area   : ignore blobs smaller than this many pixels (noise).

    Returns a list of dicts: {x, y, area, peak} with x,y as subpixel coords.
    """
    # 1. Threshold to isolate bright regions from background.
    thresh_val = int(gray.max() * thresh_rel)
    _, mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    # 2. Label connected bright regions (each = one candidate spot).
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    spots = []
    for lbl in range(1, n_labels):          # 0 is background
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        # 3. Work in the blob's bounding box for speed.
        x0, y0 = stats[lbl, cv2.CC_STAT_LEFT], stats[lbl, cv2.CC_STAT_TOP]
        w, h = stats[lbl, cv2.CC_STAT_WIDTH], stats[lbl, cv2.CC_STAT_HEIGHT]
        roi = gray[y0:y0+h, x0:x0+w].astype(np.float64)
        roi_mask = (labels[y0:y0+h, x0:x0+w] == lbl)

        # 4. Background-subtract, then keep only this blob's pixels.
        bg = thresh_val
        weights = np.clip(roi - bg, 0, None) * roi_mask

        total = weights.sum()
        if total <= 0:
            continue

        # 5. Intensity-weighted centroid (center of mass).
        ys, xs = np.mgrid[0:h, 0:w]
        cx = (xs * weights).sum() / total
        cy = (ys * weights).sum() / total

        spots.append({
            "x": x0 + cx,          # back to full-image coords
            "y": y0 + cy,
            "area": int(area),
            "peak": float(roi.max()),
        })
    return spots


def make_synthetic_spot(shape, cx, cy, sigma=3.0, amp=200, bg=10, noise=2.0):
    """Render a Gaussian blob at a KNOWN center (cx, cy) for validation."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    img = amp * np.exp(-(((xs - cx)**2 + (ys - cy)**2) / (2 * sigma**2)))
    img += bg + np.random.normal(0, noise, shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    # Validate: place spots at known centers, measure, compare.
    np.random.seed(0)
    H, W = 200, 300
    truth = [(74.3, 51.7), (210.8, 130.2), (150.0, 100.0)]

    img = np.zeros((H, W), np.uint8)
    for (tx, ty) in truth:
        img = np.maximum(img, make_synthetic_spot((H, W), tx, ty))

    found = find_spots(img)

    print(f"{'truth':>18}  {'measured':>18}  {'error (px)':>12}")
    errors = []
    for (tx, ty) in truth:
        # pair each truth point to its NEAREST detected spot
        s = min(found, key=lambda s: np.hypot(s["x"] - tx, s["y"] - ty))
        err = np.hypot(s["x"] - tx, s["y"] - ty)
        errors.append(err)
        print(f"({tx:6.2f},{ty:6.2f})  ({s['x']:6.2f},{s['y']:6.2f})  {err:10.3f}")

    print(f"\nDetected {len(found)} spots. Max error: {max(errors):.3f} px")
    cv2.imwrite("synthetic_test.png", img)
