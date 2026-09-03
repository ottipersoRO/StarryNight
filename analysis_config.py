#!/usr/bin/env python3
"""Conventions & tunables for the rotation-session analysis pipeline.

Everything a future edit should touch lives HERE, not in the pipeline code.
Items marked TODO(ottavia) are placeholders to update when decided.
"""

# ---------- detection / tracking ----------
THRESH_REL      = 0.35   # spot threshold as fraction of frame max (keeps dim stars)
MIN_AREA        = 5      # px; ignore smaller blobs
MAX_AREA        = 2000   # px; ignore merged monsters (arcs)
MAX_JUMP_PX     = 40     # max per-frame dot motion accepted by the tracker
MAX_GAP_FRAMES  = 3      # a track may vanish this many frames before being closed
MIN_TRACK_FRAC  = 0.5    # keep tracks present in >= this fraction of frames

# ---------- geometry / masking ----------
BORDER_FRAC     = 0.95   # drop dots beyond this fraction of the max dot radius
                         # (crinkled border tape paints spurious arcs)
USE_UNDISTORT   = True   # apply fisheye undistortion to trajectory points
FX_FALLBACK     = 1683.4 # px; used for px->mrad note if intrinsics file absent

# ---------- marker / rotation ----------
MARKER_MIN_R_PX   = 120  # a track orbiting wider than this = the corner-marker LED
MARKER_MIN_SPAN   = 60.0 # deg of angular travel required to accept marker
ROT_DIR_FALLBACK  = +1   # +1 = CCW in image, -1 = CW; used only if no marker found

# ---------- rig convention  TODO(ottavia): update when marker is mounted ----------
RIGS_CCW           = True   # rig numbering direction when viewed by the camera
MARKER_TO_RIG1_DEG = 0.0    # material-frame angle from marker to rig-1 corner

# ---------- tension recommendation ----------
K_GAIN_N_PER_PX     = 1.0   # !! UNCALIBRATED: Newtons per px of 2x amplitude.
                            # To be fit from the influence-matrix experiment (doc 3.4).
SIGN_CALIBRATED     = False # sign of correction unverified until influence matrix
NOMINAL_TENSION_N   = 10.0  # TODO(ottavia): typical operating tension per rig
MAX_FRAC_OF_NOMINAL = 0.3   # never recommend |dT| beyond this fraction of nominal
