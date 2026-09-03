#!/usr/bin/env python3
"""Stage 1: detect + track reflected dots across a rotation session.

Input : a session folder (rot_YYYYmmdd_HHMMSS/) with f_NNNN.png + meta.json
Output: trajectories.npz inside the session folder:
          pos   (F, N, 2) float, NaN where a track is absent in a frame
          t     (F,)      seconds since session start
          meta  json string
Usage : python3 rot_track.py [session_folder]   (default: newest rot_*)
"""
import cv2, glob, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

from analysis_config import (THRESH_REL, MIN_AREA, MAX_AREA,
                             MAX_JUMP_PX, MAX_GAP_FRAMES, MIN_TRACK_FRAC)
from centroid import find_spots


def detect(frame):
    """Color-agnostic spot detection -> list of (x, y)."""
    mono = frame.max(axis=2) if frame.ndim == 3 else frame
    spots = find_spots(mono, thresh_rel=THRESH_REL, min_area=MIN_AREA)
    return [(s["x"], s["y"]) for s in spots if s["area"] <= MAX_AREA]


def track_session(session):
    files = sorted(glob.glob(os.path.join(session, "f_*.png")))
    if not files:
        raise SystemExit(f"no frames in {session}")
    with open(os.path.join(session, "meta.json")) as f:
        meta = json.load(f)
    times = np.array([fr["t"] for fr in meta["frames"]], float)[:len(files)]

    tracks = []          # each: {"last": (x,y), "miss": int, "pts": {f: (x,y)}}
    for fi, path in enumerate(files):
        frame = cv2.imread(path)
        dets = detect(frame)
        if fi % 25 == 0:
            print(f"frame {fi}/{len(files)}: {len(dets)} spots, "
                  f"{sum(t['miss'] <= MAX_GAP_FRAMES for t in tracks)} live tracks")

        live = [t for t in tracks if t["miss"] <= MAX_GAP_FRAMES]
        if live and dets:
            cost = np.full((len(live), len(dets)), 1e6)
            for i, tr in enumerate(live):
                lx, ly = tr["last"]
                for j, (x, y) in enumerate(dets):
                    d = np.hypot(x - lx, y - ly)
                    if d < MAX_JUMP_PX:
                        cost[i, j] = d
            ri, ci = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(ri, ci):
                if cost[i, j] < MAX_JUMP_PX:
                    live[i]["pts"][fi] = dets[j]
                    live[i]["last"] = dets[j]
                    live[i]["miss"] = 0
                    used.add(j)
            for t in live:
                if fi not in t["pts"]:
                    t["miss"] += 1
            for j, d in enumerate(dets):
                if j not in used:
                    tracks.append({"last": d, "miss": 0, "pts": {fi: d}})
        else:
            for t in live:
                t["miss"] += 1
            for d in dets:
                tracks.append({"last": d, "miss": 0, "pts": {fi: d}})

    F = len(files)
    keep = [t for t in tracks if len(t["pts"]) >= MIN_TRACK_FRAC * F]
    print(f"\n{len(tracks)} raw tracks -> {len(keep)} kept "
          f"(present in >= {int(MIN_TRACK_FRAC*100)}% of {F} frames)")

    pos = np.full((F, len(keep), 2), np.nan)
    for n, t in enumerate(keep):
        for fi, (x, y) in t["pts"].items():
            pos[fi, n] = (x, y)

    out = os.path.join(session, "trajectories.npz")
    np.savez_compressed(out, pos=pos, t=times, meta=json.dumps(meta))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    session = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("rot_*/"))[-1].rstrip("/")
    track_session(session)
