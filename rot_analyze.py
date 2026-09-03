#!/usr/bin/env python3
"""Stage 2: turn trajectories into figure signal + tension recommendation.

Reads  <session>/trajectories.npz  (from rot_track.py)
Writes into the session folder:
  common_mode.png   defect_map.png   astig_phase.png
  per_dot.csv       analysis.json    summary.txt

Usage: python3 rot_analyze.py [session_folder]
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis_config as C


def undistort_pts(pos):
    """Undistort (F,N,2) positions in place where valid."""
    try:
        import cv2
        d = np.load("camera_intrinsics_fisheye.npz")
        K, D = d["K"], d["D"]
    except Exception as e:
        print(f"[warn] no intrinsics ({e}) -> skipping undistortion")
        return pos, C.FX_FALLBACK
    F, N, _ = pos.shape
    flat = pos.reshape(-1, 2)
    ok = ~np.isnan(flat).any(axis=1)
    if ok.any():
        pp = flat[ok].reshape(-1, 1, 2).astype(np.float64)
        u = cv2.fisheye.undistortPoints(pp, K, D, P=K).reshape(-1, 2)
        flat[ok] = u
    return flat.reshape(F, N, 2), float(K[0, 0])


def fit_circle(x, y):
    """Kasa algebraic circle fit -> cx, cy, r."""
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x**2 + y**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(sol[2] + cx**2 + cy**2)
    return cx, cy, r


def find_marker(pos):
    """Marker LED orbits the rotation axis -> largest circular path.
    Returns (idx, cx, cy, theta_per_frame, direction) or None."""
    F, N, _ = pos.shape
    best = None
    for n in range(N):
        pt = pos[:, n]
        ok = ~np.isnan(pt).any(axis=1)
        if ok.sum() < 0.5 * F:
            continue
        x, y = pt[ok, 0], pt[ok, 1]
        span = np.hypot(x.max() - x.min(), y.max() - y.min())
        if span < C.MARKER_MIN_R_PX:
            continue
        cx, cy, r = fit_circle(x, y)
        if r < C.MARKER_MIN_R_PX:
            continue
        ang = np.unwrap(np.arctan2(y - cy, x - cx))
        travel = np.degrees(abs(ang[-1] - ang[0]))
        if travel < C.MARKER_MIN_SPAN:
            continue
        if best is None or r > best[3]:
            best = (n, cx, cy, r)
    if best is None:
        return None
    n, cx, cy, r = best
    pt = pos[:, n]
    theta = np.full(F, np.nan)
    ok = ~np.isnan(pt).any(axis=1)
    ang = np.arctan2(pt[ok, 1] - cy, pt[ok, 0] - cx)
    theta[ok] = np.unwrap(ang)
    idx = np.arange(F)
    theta = np.interp(idx, idx[ok], theta[ok])
    direction = 1 if theta[-1] > theta[0] else -1
    return n, cx, cy, theta, direction


def similarity_removal(pos):
    """Per-frame robust similarity (rot+scale+trans) fit of the dot pattern.
    Returns residuals (F,N,2), per-frame params, per-dot reference positions."""
    F, N, _ = pos.shape
    ref = np.nanmean(pos, axis=0)
    res = np.full_like(pos, np.nan)
    params = np.zeros((F, 4))                          # a, b, tx, ty
    for f in range(F):
        ok = ~np.isnan(pos[f]).any(axis=1) & ~np.isnan(ref).any(axis=1)
        if ok.sum() < 4:
            continue
        X, Y = ref[ok, 0], ref[ok, 1]
        U, V = pos[f, ok, 0], pos[f, ok, 1]
        for _ in range(2):                             # 1 robust re-fit pass
            m = len(X)
            A = np.zeros((2 * m, 4))
            A[0::2, 0], A[0::2, 1], A[0::2, 2] = X, -Y, 1
            A[1::2, 0], A[1::2, 1], A[1::2, 3] = Y,  X, 1
            b = np.empty(2 * m); b[0::2], b[1::2] = U, V
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            a, bb, tx, ty = sol
            mu = a * X - bb * Y + tx
            mv = bb * X + a * Y + ty
            err = np.hypot(U - mu, V - mv)
            good = err < max(3 * np.median(err) + 1e-9, 2.0)
            if good.all():
                break
            X, Y, U, V = X[good], Y[good], U[good], V[good]
        params[f] = (a, bb, tx, ty)
        okf = ~np.isnan(pos[f]).any(axis=1)
        mx = a * ref[okf, 0] - bb * ref[okf, 1] + tx
        my = bb * ref[okf, 0] + a * ref[okf, 1] + ty
        res[f, okf, 0] = pos[f, okf, 0] - mx
        res[f, okf, 1] = pos[f, okf, 1] - my
    return res, params, ref


def circmean_mod180(psi):
    """Mean of axis angles defined mod 180 deg."""
    z = np.nanmean(np.exp(1j * np.deg2rad(2 * psi)))
    return np.rad2deg(np.angle(z)) / 2 % 180, abs(z)


def analyze(session):
    npz = np.load(os.path.join(session, "trajectories.npz"))
    pos, t = npz["pos"], npz["t"]
    meta = json.loads(str(npz["meta"]))
    F, N, _ = pos.shape
    print(f"{session}: {F} frames, {N} tracks")

    fx = C.FX_FALLBACK
    if C.USE_UNDISTORT:
        pos, fx = undistort_pts(pos)

    # ---- rotation angle ----
    mk = find_marker(pos)
    if mk:
        mk_idx, cx, cy, theta, direction = mk
        print(f"marker: track {mk_idx}, center=({cx:.0f},{cy:.0f}), "
              f"dir={'CCW' if direction>0 else 'CW'}, "
              f"travel={np.degrees(theta[-1]-theta[0]):.0f} deg")
        keep = np.arange(N) != mk_idx
        pos = pos[:, keep]
        N -= 1
    else:
        rate = meta.get("deg_per_s_nominal", 2.0)
        direction = C.ROT_DIR_FALLBACK
        means = np.nanmean(pos, axis=0)
        cx, cy = np.nanmean(means[:, 0]), np.nanmean(means[:, 1])
        theta = direction * np.deg2rad(rate) * t
        print(f"[warn] no marker found -> nominal {rate} deg/s, "
              f"dir fallback {direction}, center=pattern mean ({cx:.0f},{cy:.0f})")

    # ---- border mask ----
    ref0 = np.nanmean(pos, axis=0)
    rad = np.hypot(ref0[:, 0] - cx, ref0[:, 1] - cy)
    inner = rad <= C.BORDER_FRAC * np.nanmax(rad)
    pos, rad = pos[:, inner], rad[inner]
    N = pos.shape[1]
    print(f"{N} dots after border mask")

    # ---- common-mode removal ----
    res, cm, ref = similarity_removal(pos)

    ur = (ref - [cx, cy])
    ur /= np.linalg.norm(ur, axis=1, keepdims=True)
    s = res[:, :, 0] * ur[:, 0] + res[:, :, 1] * ur[:, 1]     # radial residual (F,N)

    # ---- harmonic fit per dot: s = c0 + a1 cos + b1 sin + a2 cos2 + b2 sin2 ----
    Adm = np.c_[np.ones_like(theta), np.cos(theta), np.sin(theta),
                np.cos(2 * theta), np.sin(2 * theta)]
    coef = np.full((N, 5), np.nan)
    resid = np.full_like(s, np.nan)
    for n in range(N):
        ok = ~np.isnan(s[:, n])
        if ok.sum() < 12:
            continue
        c, *_ = np.linalg.lstsq(Adm[ok], s[ok, n], rcond=None)
        coef[n] = c
        resid[ok, n] = s[ok, n] - Adm[ok] @ c

    a2, b2 = coef[:, 3], coef[:, 4]
    amp2 = np.hypot(a2, b2)
    phi = np.arctan2(ref[:, 1] - cy, ref[:, 0] - cx)
    psi_i = (np.degrees(phi) - 0.5 * np.degrees(np.arctan2(b2, a2))) % 180
    w = ~np.isnan(amp2) & (amp2 > 0)
    psi, coherence = circmean_mod180(psi_i[w])
    A_astig = float(np.nanmedian(amp2))
    slope_mrad = A_astig / (2 * fx) * 1000

    # ---- defect map in MATERIAL coordinates ----
    phimat = (phi[None, :] - theta[:, None])
    nb_r, nb_a = 24, 72
    r_edges = np.linspace(0, np.nanmax(rad), nb_r + 1)
    a_edges = np.linspace(-np.pi, np.pi, nb_a + 1)
    Hm = np.zeros((nb_r, nb_a)); Cnt = np.zeros_like(Hm)
    pm = (phimat + np.pi) % (2 * np.pi) - np.pi
    for n in range(N):
        ok = ~np.isnan(resid[:, n])
        ri = min(np.searchsorted(r_edges, rad[n]) - 1, nb_r - 1)
        ai = np.clip(np.searchsorted(a_edges, pm[ok, n]) - 1, 0, nb_a - 1)
        np.add.at(Hm[ri], ai, np.abs(resid[ok, n]))
        np.add.at(Cnt[ri], ai, 1)
    D = np.where(Cnt > 0, Hm / np.maximum(Cnt, 1), np.nan)

    flat = np.argsort(np.nan_to_num(D, nan=-1).ravel())[::-1][:5]
    wrinkles = []
    for k in flat:
        ri, ai = divmod(k, nb_a)
        if not np.isfinite(D[ri, ai]):
            continue
        wrinkles.append({"radius_px": float(0.5 * (r_edges[ri] + r_edges[ri+1])),
                         "material_deg": float(np.degrees(0.5 * (a_edges[ai] + a_edges[ai+1])) % 360),
                         "mean_resid_px": float(D[ri, ai])})

    # ---- rig mapping + recommendation ----
    # MATERIAL FRAME CONVENTION: 0 deg = the marker's direction on the rig.
    # (theta comes from the marker's absolute angle, so phi - theta is already
    #  azimuth relative to the marker; rig 1 sits MARKER_TO_RIG1_DEG from it.)
    step = 90 if C.RIGS_CCW else -90
    rig_az = {k + 1: (C.MARKER_TO_RIG1_DEG + k * step) % 360 for k in range(4)}
    d13 = rig_az[1] % 180
    d24 = rig_az[2] % 180
    def axdist(a, b):
        d = abs(a - b) % 180
        return min(d, 180 - d)
    pair = (1, 3) if axdist(psi, d13) <= axdist(psi, d24) else (2, 4)
    other = (2, 4) if pair == (1, 3) else (1, 3)
    dT = min(C.K_GAIN_N_PER_PX * A_astig,
             C.MAX_FRAC_OF_NOMINAL * C.NOMINAL_TENSION_N)
    rec = {f"rig_{pair[0]}": +round(dT, 3), f"rig_{pair[1]}": +round(dT, 3),
           f"rig_{other[0]}": -round(dT, 3), f"rig_{other[1]}": -round(dT, 3)}

    # ---- outputs ----
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(t, cm[:, 2], label="tx"); ax[0].plot(t, cm[:, 3], label="ty")
    ax[0].set_ylabel("translation (px)"); ax[0].legend()
    ax[1].plot(t, np.degrees(np.arctan2(cm[:, 1], cm[:, 0])))
    ax[1].set_ylabel("pattern rotation (deg)")
    ax[2].plot(t, np.hypot(cm[:, 0], cm[:, 1]))
    ax[2].set_ylabel("scale"); ax[2].set_xlabel("time (s)")
    fig.suptitle("Common-mode (mount/camera) — spikes = bumps, removed from analysis")
    fig.tight_layout(); fig.savefig(f"{session}/common_mode.png", dpi=130); plt.close(fig)

    fig = plt.figure(figsize=(7.5, 7))
    axp = fig.add_subplot(111, projection="polar")
    T, R = np.meshgrid(0.5 * (a_edges[:-1] + a_edges[1:]),
                       0.5 * (r_edges[:-1] + r_edges[1:]))
    pc = axp.pcolormesh(T, R, D, cmap="inferno")
    fig.colorbar(pc, label="mean |residual| (px)")
    axp.set_title("Defect map — membrane MATERIAL coordinates\n(bright = slope activity: wrinkles)")
    fig.savefig(f"{session}/defect_map.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(np.degrees(phi[w]) % 360, psi_i[w], s=12)
    ax.axhline(psi, color="r", label=f"global axis {psi:.1f} deg (coh {coherence:.2f})")
    ax.set_xlabel("dot lab azimuth (deg)"); ax.set_ylabel("per-dot astig axis (deg, mod 180)")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{session}/astig_phase.png", dpi=130); plt.close(fig)

    with open(f"{session}/per_dot.csv", "w") as f:
        f.write("dot,x,y,radius_px,amp2_px,psi_deg\n")
        for n in range(N):
            f.write(f"{n},{ref[n,0]:.1f},{ref[n,1]:.1f},{rad[n]:.1f},"
                    f"{amp2[n]:.3f},{psi_i[n]:.1f}\n")

    result = {
        "session": session, "n_dots": int(N), "n_frames": int(F),
        "marker_found": bool(mk), "rotation_dir": int(direction),
        "rotation_center_px": [float(cx), float(cy)],
        "astig_amplitude_px": A_astig,
        "astig_amplitude_mrad_approx": slope_mrad,
        "astig_axis_material_deg": float(psi),
        "astig_phase_coherence": float(coherence),
        "rig_azimuths_deg": rig_az,
        "tension_recommendation_N": rec,
        "calibration": {"k_N_per_px": C.K_GAIN_N_PER_PX,
                        "sign_calibrated": C.SIGN_CALIBRATED,
                        "note": "UNCALIBRATED until influence matrix (doc 3.4)"},
        "top_wrinkle_sites": wrinkles,
    }
    with open(f"{session}/analysis.json", "w") as f:
        json.dump(result, f, indent=2)

    with open(f"{session}/summary.txt", "w") as f:
        f.write(f"=== {session} ===\n"
                f"dots {N}, frames {F}, marker {'YES' if mk else 'NO (nominal rate used)'}, "
                f"dir {'CCW' if direction>0 else 'CW'}\n\n"
                f"ASTIGMATISM (uneven corner tension):\n"
                f"  amplitude {A_astig:.2f} px  (~{slope_mrad:.3f} mrad surface slope, approx)\n"
                f"  material axis {psi:.1f} deg  | phase coherence {coherence:.2f} "
                f"(1.0 = perfectly global)\n\n"
                f"TENSION RECOMMENDATION (Newtons, UNCALIBRATED gain & sign):\n")
        for k, v in rec.items():
            f.write(f"  {k}: {v:+.2f} N\n")
        f.write("\nTOP WRINKLE SITES (material frame):\n")
        for wsite in wrinkles:
            f.write(f"  r={wsite['radius_px']:.0f}px  az={wsite['material_deg']:.0f}deg  "
                    f"resid={wsite['mean_resid_px']:.2f}px\n")
    print(open(f"{session}/summary.txt").read())
    return result


if __name__ == "__main__":
    session = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("rot_*/"))[-1].rstrip("/")
    analyze(session)
