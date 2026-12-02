#!/usr/bin/env python3
"""
projection_validation.py
------------------------------------------------------------------
Reproduces every number reported in Section 2.1 of
"Density-Dependent Behavioral State Dynamics in Collective Flight
of Gray Bats" concerning the 2D projection of the 3D trajectories.

Input
-----
    1778433575303_33bats_9_23xyzpts.csv
        DLTdv8 3D reconstruction, 33 tracks, columns pt<i>_X/_Y/_Z,
        one row per video frame, NaN where a track is absent.
        X, Y are horizontal, Z is vertical.

Outputs printed
---------------
    * per-track mean vertical velocity (sign, mean, range)
    * positional SD on each axis
    * Spearman correlation of 2D vs 3D inverse-distance density
    * agreement of 2D and 3D density-tertile assignments
    * mean ratio of 3D to 2D pairwise distance
    * pair-level tests of vertical separation against horizontal
      spacing and against local density
------------------------------------------------------------------
"""

import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

XYZ_FILE = (sys.argv[1] if len(sys.argv) > 1
            else "1778433575303_33bats_9_23xyzpts.csv")
FPS = 60.0       # frames per second
EPS = 1e-6       # numerical guard in the density formula, as in the main pipeline


# ---------------------------------------------------------------- load
raw = pd.read_csv(XYZ_FILE)
n_tracks = sum(c.endswith("_X") for c in raw.columns)
print(f"3D coordinate file: {n_tracks} tracks, {len(raw)} frames")

# The archived 3D export digitizes two individuals twice: tracks 13 and 26 are
# the same bat (median 3D separation 0.018 m over 33 shared frames), as are
# tracks 14 and 27 (0.033 m over 23 frames). Duplicates are detected rather
# than hard-coded, so this script also validates a corrected export: the
# shorter copy of each duplicate pair is dropped.
DUP_THRESHOLD = 0.25      # m, median 3D separation below which two tracks are one bat


def _track(i):
    return (raw[[f"pt{i}_X", f"pt{i}_Y", f"pt{i}_Z"]]
            .set_axis(["x", "y", "z"], axis=1)
            .assign(frame=np.arange(len(raw)))
            .dropna())


def duplicate_pairs(threshold=DUP_THRESHOLD):
    """Track pairs whose median 3D separation over shared frames is below threshold."""
    out = []
    for a, b in combinations(range(1, n_tracks + 1), 2):
        m = _track(a).merge(_track(b), on="frame", suffixes=("_a", "_b"))
        if len(m) < 5:
            continue
        d = np.sqrt((m.x_a - m.x_b) ** 2 + (m.y_a - m.y_b) ** 2 + (m.z_a - m.z_b) ** 2)
        if np.median(d) < threshold:
            out.append((a, b, len(m), float(np.median(d))))
    return out


dups = duplicate_pairs()
if dups:
    print(f"duplicate track pairs (median 3D separation < {DUP_THRESHOLD} m):")
    for a, b, n, med in dups:
        print(f"  tracks {a} and {b}: {n} shared frames, {med:.3f} m apart")
else:
    print(f"no duplicate track pairs below {DUP_THRESHOLD} m")

drop = set()
for a, b, _, _ in dups:                      # keep whichever copy has more frames
    drop.add(a if len(_track(a)) < len(_track(b)) else b)
keep = [i for i in range(1, n_tracks + 1) if i not in drop]
print(f"tracks dropped as duplicates: {sorted(drop) if drop else 'none'}")
print(f"individuals analysed: {len(keep)}")

span = pd.concat([_track(i).frame for i in keep])
print(f"frame coverage: {span.min()} to {span.max()}\n")

long = pd.concat(
    [
        raw[[f"pt{i}_X", f"pt{i}_Y", f"pt{i}_Z"]]
        .set_axis(["x", "y", "z"], axis=1)
        .assign(bat=i, frame=np.arange(len(raw)))
        .dropna()
        for i in keep
    ],
    ignore_index=True,
)
print(f"bat-frame observations with 3D coordinates: {len(long)}")


# ------------------------------------------------- vertical velocity
vz = []
for i in keep:
    z = raw[f"pt{i}_Z"].to_numpy(dtype=float)
    idx = np.flatnonzero(~np.isnan(z))
    step = np.diff(idx) == 1                     # consecutive frames only
    vz.append(np.mean(np.diff(z[idx])[step] * FPS))
vz = np.asarray(vz)
print(f"\nmean vertical velocity: +{vz.mean():.2f} m/s, "
      f"range {vz.min():.2f} to {vz.max():.2f} m/s, "
      f"positive for {int((vz > 0).sum())}/{len(vz)} tracks")

print(f"positional SD: z {long.z.std(ddof=1):.2f} m, "
      f"x {long.x.std(ddof=1):.2f} m, y {long.y.std(ddof=1):.2f} m")


# ------------------------------------------- density and pair tables
bat_rows, pair_rows = [], []
for _, g in long.groupby("frame"):
    if len(g) < 2:
        continue
    P = g[["x", "y", "z"]].to_numpy()
    rho2 = np.empty(len(g))
    rho3 = np.empty(len(g))
    for a in range(len(g)):
        d2 = d3 = 0.0
        for b in range(len(g)):
            if a == b:
                continue
            dx, dy, dz = P[a] - P[b]
            d2 += 1.0 / (np.hypot(dx, dy) + EPS)
            d3 += 1.0 / (np.sqrt(dx * dx + dy * dy + dz * dz) + EPS)
        rho2[a], rho3[a] = d2, d3
    bat_rows.extend(zip(rho2, rho3))
    for a, b in combinations(range(len(g)), 2):
        dx, dy, dz = P[a] - P[b]
        d2 = np.hypot(dx, dy)
        d3 = np.sqrt(dx * dx + dy * dy + dz * dz)
        pair_rows.append((d2, abs(dz), d3, 0.5 * (rho2[a] + rho2[b])))

bats = pd.DataFrame(bat_rows, columns=["rho2d", "rho3d"])
pairs = pd.DataFrame(pair_rows, columns=["d2d", "absdz", "d3d", "dens"])
print(f"bat-frame observations in frames with >=2 bats: {len(bats)}")
print(f"pairwise observations: {len(pairs)}")


# --------------------------------------- does 2D preserve the ordering
rs, _ = spearmanr(bats.rho2d, bats.rho3d)
t2 = np.digitize(bats.rho2d, np.quantile(bats.rho2d, [1 / 3, 2 / 3]))
t3 = np.digitize(bats.rho3d, np.quantile(bats.rho3d, [1 / 3, 2 / 3]))
print(f"\n2D vs 3D inverse-distance density: Spearman r = {rs:.3f}")
print(f"density-tertile assignments agree: {100 * (t2 == t3).mean():.1f}%")
print(f"mean ratio of 3D to 2D pairwise distance: {(pairs.d3d / pairs.d2d).mean():.2f}")


# ------------------- do bats separate vertically when horizontally close
rs_h, p_h = spearmanr(pairs.d2d, pairs.absdz)
print(f"\nSpearman(d_2D, |dz|) = {rs_h:.3f}, p = {p_h:.3g}, n = {len(pairs)} pairs")

cuts = np.quantile(pairs.d2d, [1 / 3, 2 / 3])
pairs["spacing_tertile"] = np.digitize(pairs.d2d, cuts)
for t, lab in [(0, "closest"), (1, "middle"), (2, "farthest")]:
    s = pairs[pairs.spacing_tertile == t]
    print(f"  {lab:9s} third: mean d_2D {s.d2d.mean():.2f} m, "
          f"mean |dz| {s.absdz.mean():.2f} m")
p = mannwhitneyu(pairs.absdz[pairs.spacing_tertile == 0],
                 pairs.absdz[pairs.spacing_tertile == 2],
                 alternative="greater").pvalue
print(f"  one-sided closest > farthest in |dz|: p = {p:.2f}")

cuts = np.quantile(pairs.dens, [1 / 3, 2 / 3])
pairs["density_tertile"] = np.digitize(pairs.dens, cuts)
lo = pairs.absdz[pairs.density_tertile == 0]
hi = pairs.absdz[pairs.density_tertile == 2]
p = mannwhitneyu(hi, lo, alternative="greater").pvalue
print(f"\nmean |dz|: low density {lo.mean():.2f} m, high density {hi.mean():.2f} m, "
      f"one-sided high > low p = {p:.2f}")
for t, lab in [(0, "low"), (1, "medium"), (2, "high")]:
    s = pairs[pairs.density_tertile == t]
    print(f"  {lab:6s} density: mean d_2D {s.d2d.mean():.2f} m, "
          f"mean d_3D/d_2D {(s.d3d / s.d2d).mean():.2f}")
