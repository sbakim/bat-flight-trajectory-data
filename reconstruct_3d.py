#!/usr/bin/env python3
"""
reconstruct_3d.py
------------------------------------------------------------------
Reconstructs the 3D trajectories of all 34 tracked bats from the
digitized camera coordinates and the DLT calibration, and verifies
the result against the 2D dataset used in the analyses.

Inputs
------
    9_23_allbats_xypts.csv
        DLTdv8 digitized image coordinates, columns
        pt<i>_cam<j>_X / pt<i>_cam<j>_Y for 34 tracks and 4 cameras,
        one row per video frame, NaN where a point was not digitized.

    calibrationcoefficients_9_23_dltCoefs.csv
        11 DLT parameters per camera (11 rows x 4 columns), no header.

Outputs
-------
    9_23_allbats_xyzpts.csv
        Reconstructed world coordinates, columns pt<i>_X/_Y/_Z,
        same row order as the input.

Method
------
For a camera with DLT parameters L1..L11, an object point (X, Y, Z)
projects to image coordinates

    u = (L1 X + L2 Y + L3  Z + L4) / (L9 X + L10 Y + L11 Z + 1)
    v = (L5 X + L6 Y + L7  Z + L8) / (L9 X + L10 Y + L11 Z + 1)

which rearranges into two linear equations in X, Y, Z. Stacking the
equations from every camera in which the point was digitized gives an
over-determined system solved by least squares. A point is
reconstructed when it was digitized in at least two cameras.

Verification
------------
Each reconstructed track is matched to a bat_id in the 2D analysis
dataset by median horizontal residual over shared frames. The mapping
is one-to-one across all 34 individuals and the residuals are at the
micrometre level, confirming that bat_tracking_data.csv is the
horizontal projection of this reconstruction.
------------------------------------------------------------------
"""

import sys

import numpy as np
import pandas as pd

XY_FILE = sys.argv[1] if len(sys.argv) > 1 else "9_23_allbats_xypts.csv"
DLT_FILE = (sys.argv[2] if len(sys.argv) > 2
            else "calibrationcoefficients_9_23_dltCoefs.csv")
OUT_FILE = sys.argv[3] if len(sys.argv) > 3 else "9_23_allbats_xyzpts.csv"
TWO_D_FILE = sys.argv[4] if len(sys.argv) > 4 else "bat_tracking_data.csv"
FRAME_OFFSET = 1          # row 0 of the digitizing files is frame 1 of the dataset


# ------------------------------------------------------------------ load
xy = pd.read_csv(XY_FILE)
L = pd.read_csv(DLT_FILE, header=None).to_numpy(dtype=float)
n_cam = L.shape[1]
n_pts = sum(c.endswith("_cam1_X") for c in xy.columns)
n_frm = len(xy)
print(f"{n_pts} tracks, {n_cam} cameras, {n_frm} frames")
if L.shape[0] != 11:
    raise SystemExit(f"expected 11 DLT parameters per camera, got {L.shape[0]}")


# -------------------------------------------------------- reconstruction
def reconstruct(views):
    """views: list of (camera index, u, v). Least-squares object point."""
    A = np.empty((2 * len(views), 3))
    b = np.empty(2 * len(views))
    for k, (ci, u, v) in enumerate(views):
        c = L[:, ci]
        A[2 * k] = [c[0] - u * c[8], c[1] - u * c[9], c[2] - u * c[10]]
        b[2 * k] = u - c[3]
        A[2 * k + 1] = [c[4] - v * c[8], c[5] - v * c[9], c[6] - v * c[10]]
        b[2 * k + 1] = v - c[7]
    return np.linalg.lstsq(A, b, rcond=None)[0]


U = np.stack([xy[[f"pt{i}_cam{c}_X" for c in range(1, n_cam + 1)]].to_numpy(float)
              for i in range(1, n_pts + 1)], axis=1)
V = np.stack([xy[[f"pt{i}_cam{c}_Y" for c in range(1, n_cam + 1)]].to_numpy(float)
              for i in range(1, n_pts + 1)], axis=1)
seen = np.isfinite(U) & np.isfinite(V)

XYZ = np.full((n_frm, n_pts, 3), np.nan)
for f in range(n_frm):
    for i in range(n_pts):
        cams = np.flatnonzero(seen[f, i])
        if len(cams) >= 2:
            XYZ[f, i] = reconstruct([(c, U[f, i, c], V[f, i, c]) for c in cams])

n_views = seen.sum(axis=2)
print("\ntrack-frames by number of cameras digitized:")
for k in range(1, n_cam + 1):
    print(f"  {k} camera(s): {int((n_views == k).sum())}")
print(f"reconstructed points: {int(np.isfinite(XYZ[:, :, 0]).sum())}")
print(f"not reconstructable (1 camera only): {int((n_views == 1).sum())}")


# -------------------------------------------------------------- duplicates
print("\nduplicate scan (median 3D separation over shared frames):")
dups = []
for a in range(n_pts):
    for b in range(a + 1, n_pts):
        ok = np.isfinite(XYZ[:, a, 0]) & np.isfinite(XYZ[:, b, 0])
        if ok.sum() < 5:
            continue
        d = np.median(np.linalg.norm(XYZ[ok, a] - XYZ[ok, b], axis=1))
        if d < 0.25:
            dups.append((a + 1, b + 1, int(ok.sum()), float(d)))
for a, b, n, d in dups:
    print(f"  tracks {a} and {b}: {n} shared frames, {d:.3f} m apart")
if not dups:
    print("  no track pair below 0.25 m")


# ------------------------------------------------------------- write out
cols, data = [], {}
for i in range(1, n_pts + 1):
    for k, ax in enumerate("XYZ"):
        name = f"pt{i}_{ax}"
        cols.append(name)
        data[name] = XYZ[:, i - 1, k]
pd.DataFrame(data)[cols].to_csv(OUT_FILE, index=False, na_rep="NaN",
                                float_format="%.6f")
print(f"\nwrote {OUT_FILE}")


# ---------------------------------------------------------- verification
try:
    two = pd.read_csv(TWO_D_FILE)
except FileNotFoundError:
    print(f"\n{TWO_D_FILE} not found, skipping verification")
    raise SystemExit

print(f"\nverification against {TWO_D_FILE}:")
mapping, resid = {}, []
for i in range(1, n_pts + 1):
    ok = np.isfinite(XYZ[:, i - 1, 0])
    t = pd.DataFrame({"frame": np.flatnonzero(ok) + FRAME_OFFSET,
                      "X": XYZ[ok, i - 1, 0], "Y": XYZ[ok, i - 1, 1]})
    best = (None, np.inf)
    for bat in sorted(two.bat_id.unique()):
        m = t.merge(two[two.bat_id == bat], on="frame")
        if len(m) < 5:
            continue
        e = float(np.median(np.hypot(m.X - m.x, m.Y - m.y)))
        if e < best[1]:
            best = (bat, e)
    mapping[i] = best[0]
    resid.append(best[1])
one_to_one = len(set(mapping.values())) == n_pts
print(f"  track to bat_id mapping one-to-one: {one_to_one}")
print(f"  largest median horizontal residual: {max(resid):.3e} m")
print(f"  individuals in the 2D dataset: {two.bat_id.nunique()}, "
      f"reconstructed: {n_pts}")
