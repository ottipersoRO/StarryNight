#!/usr/bin/env python3
"""Stress-test centroid precision vs brightness, size, noise, separation.

Each trial places spot(s) at a KNOWN random subpixel center, measures, and
records error. Random positions sample the pixel-phase, so RMS is honest
(centroid error depends on where the true center sits within a pixel)."""
import numpy as np
from centroid import find_spots, make_synthetic_spot

np.random.seed(0)


def rms_single(sigma=3.0, amp=200, noise=2.0, bg=10, n=300):
    """RMS centroid error for a single spot with the given parameters."""
    size = max(41, int(12 * sigma) | 1)     # contain +-6 sigma; odd
    c = size / 2.0
    errs = []
    for _ in range(n):
        tx, ty = c + np.random.uniform(-3, 3), c + np.random.uniform(-3, 3)
        img = make_synthetic_spot((size, size), tx, ty,
                                  sigma=sigma, amp=amp, bg=bg, noise=noise)
        spots = find_spots(img, thresh_rel=0.4, min_area=4)
        if not spots:
            continue
        s = min(spots, key=lambda s: np.hypot(s["x"] - tx, s["y"] - ty))
        e = np.hypot(s["x"] - tx, s["y"] - ty)
        if e < 5:                            # found the right spot
            errs.append(e)
    if not errs:
        return float("nan"), float("nan"), 0.0
    errs = np.array(errs)
    return np.sqrt((errs**2).mean()), errs.max(), len(errs) / n


def sat_fraction(sigma, amp, bg):
    """Fraction of spot pixels that clip at 255 (noise-free)."""
    size = max(41, int(12 * sigma) | 1)
    clean = make_synthetic_spot((size, size), size/2, size/2,
                                sigma=sigma, amp=amp, bg=bg, noise=0)
    return (clean >= 255).mean()


def separation_test(d, sigma=3.0, amp=200, noise=2.0, bg=10, n=200):
    """Two spots d px apart: how often are both resolved, and error when so?
    Light ADDS, so overlapping halos are summed (physically correct)."""
    sy = max(41, int(12 * sigma) | 1)
    sx = int(sy + d + 20)
    cy = sy / 2.0
    resolved, errs = 0, []
    for _ in range(n):
        jx, jy = np.random.uniform(-2, 2), np.random.uniform(-2, 2)
        ax, bx = sx/2 - d/2 + jx, sx/2 + d/2 + jx
        ay = by = cy + jy
        g1 = make_synthetic_spot((sy, sx), ax, ay, sigma, amp, 0, 0).astype(float)
        g2 = make_synthetic_spot((sy, sx), bx, by, sigma, amp, 0, 0).astype(float)
        img = np.clip(g1 + g2 + bg + np.random.normal(0, noise, (sy, sx)),
                      0, 255).astype(np.uint8)
        spots = find_spots(img, thresh_rel=0.4, min_area=4)
        if len(spots) >= 2:
            resolved += 1
            for (tx, ty) in [(ax, ay), (bx, by)]:
                s = min(spots, key=lambda s: np.hypot(s["x"]-tx, s["y"]-ty))
                errs.append(np.hypot(s["x"]-tx, s["y"]-ty))
    rms = np.sqrt(np.mean(np.square(errs))) if errs else float("nan")
    return resolved / n, rms


def main():
    print("\n=== SWEEP 1: NOISE (fixed sigma=3, amp=200; peak SNR = 200/noise) ===")
    print(f"{'noise':>7} {'SNR':>7} {'RMS err':>10} {'max err':>10} {'detect':>8}")
    for noise in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        rms, mx, det = rms_single(noise=noise)
        print(f"{noise:7.1f} {200/noise:7.0f} {rms:10.4f} {mx:10.4f} {det:8.0%}")

    print("\n=== SWEEP 2: SPOT SIZE (fixed amp=200, noise=2) ===")
    print(f"{'sigma':>7} {'FWHM(px)':>9} {'RMS err':>10} {'max err':>10} {'detect':>8}")
    for sigma in [0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0]:
        rms, mx, det = rms_single(sigma=sigma)
        print(f"{sigma:7.1f} {2.355*sigma:9.1f} {rms:10.4f} {mx:10.4f} {det:8.0%}")

    print("\n=== SWEEP 3: BRIGHTNESS / SATURATION (fixed sigma=3, noise=2) ===")
    print(f"{'amp':>7} {'sat%':>7} {'RMS err':>10} {'max err':>10} {'detect':>8}")
    for amp in [20, 40, 80, 150, 200, 245, 300, 500, 1000]:
        rms, mx, det = rms_single(amp=amp)
        sat = sat_fraction(3.0, amp, 10)
        print(f"{amp:7d} {sat:6.1%} {rms:10.4f} {mx:10.4f} {det:8.0%}")

    print("\n=== SWEEP 4: SEPARATION (two spots, sigma=3, amp=200, noise=2) ===")
    print(f"{'gap(px)':>8} {'gap/sigma':>10} {'resolved':>10} {'RMS err':>10}")
    for d in [40, 30, 20, 15, 12, 10, 8, 6, 4]:
        res, rms = separation_test(d)
        print(f"{d:8d} {d/3.0:10.1f} {res:10.0%} {rms:10.4f}")


if __name__ == "__main__":
    main()
