# =============================================================================
# Density-Dependent Behavioral State Dynamics in Collective Flight of Gray Bats
# =============================================================================
# Authors  : Sumeyye Bakim, Eighdi Aung, Megan Grey, Nicole Abaid
# Journal  : Ecology and Evolution
# Contact  : sumeyye.bakim@karatay.edu.tr
# Repository: https://github.com/sbakim/bat-flight-trajectory-data
#
# This script reproduces all figures and tables reported in the manuscript.
#
# Input  : bat_tracking_data.csv
#          Tidy long format with columns: frame | bat_id | x | y
#            frame   integer frame index (dt = 1/60 s; 60 fps)
#            bat_id  unique bat identifier (1-34)
#            x, y    2D horizontal-plane coordinates in metres
#
# Output : ./figures/   PNG figures at 300 dpi and CSV tables
#
# Usage
# -----
#   pip install hmmlearn imbalanced-learn xgboost catboost lightgbm \
#               shap statsmodels openpyxl
#   python BatCollectiveFlight_Analysis.py
#
# =============================================================================
# =============================================================================
# Install dependencies
# =============================================================================
import subprocess, sys
_pkgs = [
    "hmmlearn", "imbalanced-learn", "xgboost",
    "catboost", "lightgbm", "shap", "statsmodels",
]
for _p in _pkgs:
    try:
        __import__(_p.replace("-", "_"))
    except ImportError:
        print(f"Installing {_p} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", _p, "-q"])
print("All packages ready.\n")
# =============================================================================
# Imports and global configuration
# =============================================================================
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os, glob
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, precision_recall_fscore_support,
                             roc_curve, brier_score_loss)
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp
from statsmodels.stats.multitest import multipletests
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.proportion import proportion_confint
from itertools import combinations
import hmmlearn.hmm as hmm_lib
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
try:
    import shap as shap_lib
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("shap not available - SHAP figures will be skipped.")
# ---- output directory -------------------------------------------------------
OUT = "./figures"
os.makedirs(OUT, exist_ok=True)
# ---- consistent colour palette across all figures ---------------------------
STATE_PALETTE = {"Cruise": "#1f77b4", "Proximity": "#ff7f0e", "Accelerate": "#d62728"}
STATE_ORDER   = ["Cruise", "Proximity", "Accelerate"]
STATE_NAMES   = {0: "Cruise", 1: "Proximity", 2: "Accelerate"}
# ---- global parameters ------------------------------------------------------
DT            = 1 / 60.0        # seconds per frame (60 fps)
RADII         = [0.5, 1.0, 2.0] # neighbour-count radii (m)
HMM_K_RANGE   = range(2, 6)     # K = 2 to 5 latent states
HMM_N_INIT    = 8               # random initialisations per K
HMM_RARE_THR  = 0.02            # states < 2% of frames -> removed
N_SPLITS      = 5               # GroupKFold folds
N_SIMS        = 1000            # Monte Carlo Bernoulli draws per frame
SEED          = 42
EPS           = 1e-6            # numerical guard in density formula
rng = np.random.default_rng(SEED)
print(f"Outputs will be written to: {os.path.abspath(OUT)}\n")
# =============================================================================
# Load trajectory data (tidy long format -> wide frame x bat matrix)
# =============================================================================
print("Loading data ...")
df_long = pd.read_csv("bat_tracking_data.csv")
df_long = df_long[["frame", "bat_id", "x", "y"]].apply(pd.to_numeric, errors="coerce")
# Pivot the tidy table into a wide matrix: one row per frame, columns x/y per bat
frames = np.sort(df_long["frame"].unique())
bats   = np.sort(df_long["bat_id"].unique())
frame_index = {f: i for i, f in enumerate(frames)}
bat_index   = {b: i for i, b in enumerate(bats)}
NUM_FRAMES = len(frames)
NUM_BATS   = len(bats)
# DATA[t, 2*b]   = x of bat b at frame t
# DATA[t, 2*b+1] = y of bat b at frame t   (NaN where the bat is not present)
DATA = np.full((NUM_FRAMES, 2 * NUM_BATS), np.nan, dtype=float)
for _, row in df_long.iterrows():
    t = frame_index[row["frame"]]
    b = bat_index[row["bat_id"]]
    DATA[t, 2 * b]     = row["x"]
    DATA[t, 2 * b + 1] = row["y"]
print(f"  {NUM_FRAMES} frames  x  {NUM_BATS} bats  (2-D xy per bat)")
print(f"  Frame rate                 : 60 fps  -> dt = {DT:.4f} s")
print(f"  DLTdv8 positional accuracy : ~1-5 mm after camera calibration")
print(f"    (approximately 5% of mean inter-frame step length at 5.5 m/s;")
print(f"     comparable to Ballerini et al. 2008; Katz et al. 2011)")
# =============================================================================
# Feature extraction
# =============================================================================
print("\nExtracting features ...")
def extract_features(data, dt, radii):
    """
    Compute kinematic and social interaction features for every
    bat x frame observation where at least two bats are simultaneously
    visible in the calibrated field of view.
    """
    rows = []
    for t in range(1, NUM_FRAMES - 1):
        vis = [b for b in range(NUM_BATS)
               if not np.isnan(data[t, 2 * b]) and
                  not np.isnan(data[t, 2 * b + 1])]
        if len(vis) < 2:
            continue
        pos  = {b: np.array([data[t, 2 * b], data[t, 2 * b + 1]]) for b in vis}
        pos0 = {b: np.array([data[t - 1, 2 * b], data[t - 1, 2 * b + 1]])
                for b in vis if not np.isnan(data[t - 1, 2 * b])}
        for focal in vis:
            if focal not in pos0:
                continue
            vel   = (pos[focal] - pos0[focal]) / dt
            speed = np.linalg.norm(vel)
            head  = np.arctan2(vel[1], vel[0]) if speed > 1e-9 else np.nan
            if t >= 2 and not np.isnan(data[t - 2, 2 * focal]):
                pm2  = np.array([data[t - 2, 2 * focal], data[t - 2, 2 * focal + 1]])
                vel0 = (pos0[focal] - pm2) / dt
                acc  = np.linalg.norm((vel - vel0) / dt)
                h0   = (np.arctan2(vel0[1], vel0[0])
                        if np.linalg.norm(vel0) > 1e-9 else head)
                if head is not np.nan and h0 is not np.nan:
                    dh     = (head - h0 + np.pi) % (2 * np.pi) - np.pi
                    tr     = dh / dt
                    tr_abs = abs(tr)
                else:
                    tr = tr_abs = np.nan
            else:
                acc = tr = tr_abs = np.nan
            nbrs = [b for b in vis if b != focal]
            if not nbrs:
                continue
            dists = [np.linalg.norm(pos[focal] - pos[b]) for b in nbrs]
            dists = [d for d in dists if d > 0]
            if not dists:
                continue
            nn_dist      = min(dists)
            mean_nn_dist = np.mean(dists)
            density_sum  = sum(1.0 / (d + EPS) for d in dists)
            head_diffs, vel_diffs = [], []
            for b in nbrs:
                if b in pos0:
                    vb = (pos[b] - pos0[b]) / dt
                    sb = np.linalg.norm(vb)
                    if sb > 1e-9 and speed > 1e-9:
                        hb = np.arctan2(vb[1], vb[0])
                        head_diffs.append(
                            abs((head - hb + np.pi) % (2 * np.pi) - np.pi))
                    vel_diffs.append(abs(speed - sb))
            rows.append({
                "bat_id":                focal,
                "frame":                 t,
                "x":                     pos[focal][0],
                "y":                     pos[focal][1],
                "speed":                 speed,
                "acceleration":          acc,
                "turn_rate":             tr,
                "turn_rate_abs":         tr_abs,
                "nearest_neighbor_dist": nn_dist,
                "mean_neighbor_dist":    mean_nn_dist,
                "density_sum":           density_sum,
                "mean_heading_diff":     np.mean(head_diffs) if head_diffs else np.nan,
                "mean_vel_diff":         np.mean(vel_diffs)  if vel_diffs  else np.nan,
                **{f"neighbors_{r}m": sum(1 for d in dists if d <= r) for r in radii},
                "visible_bats":          len(vis),
            })
    return pd.DataFrame(rows)
feats = extract_features(DATA, DT, RADII)
print(f"  Total bat-frame observations : {len(feats)}")
print(f"  Unique bats                  : {feats['bat_id'].nunique()}")
SUM_COLS = ["speed", "acceleration", "turn_rate_abs",
            "nearest_neighbor_dist", "mean_neighbor_dist",
            "density_sum", "visible_bats"]
tbl_summary = feats[SUM_COLS].agg(["mean", "std"]).T.round(3)
tbl_summary.columns = ["Mean", "SD"]
tbl_summary.to_csv(f"{OUT}/Table_summary.csv")
print("\n  Summary statistics:")
print(tbl_summary.to_string())
# =============================================================================
# HMM behavioral state identification
# =============================================================================
print("\nFitting HMM ...")
HMM_COLS = [
    "speed", "acceleration", "turn_rate_abs",
    "nearest_neighbor_dist", "density_sum", "visible_bats",
]
hmm_df  = (feats.dropna(subset=HMM_COLS)
                .sort_values(["bat_id", "frame"])
                .reset_index(drop=True))
X_hmm   = RobustScaler().fit_transform(hmm_df[HMM_COLS])
lengths = hmm_df.groupby("bat_id").size().tolist()
best_model, best_bic, best_k = None, np.inf, None
for k in HMM_K_RANGE:
    for _ in range(HMM_N_INIT):
        try:
            m = hmm_lib.GaussianHMM(
                n_components    = k,
                covariance_type = "full",
                n_iter          = 1000,
                random_state    = int(rng.integers(0, 99999)),
            )
            m.fit(X_hmm, lengths)
            n_p = k * (len(HMM_COLS) + len(HMM_COLS) ** 2 + k - 1)
            bic = (-2 * m.score(X_hmm, lengths) * len(X_hmm)
                   + n_p * np.log(len(X_hmm)))
            if bic < best_bic:
                best_bic, best_model, best_k = bic, m, k
        except Exception:
            pass
print(f"  Optimal K = {best_k} states  (BIC = {best_bic:.1f})")
raw_states          = best_model.predict(X_hmm, lengths)
hmm_df["state_raw"] = raw_states
freq   = pd.Series(raw_states).value_counts(normalize=True)
keep   = freq[freq >= HMM_RARE_THR].index.tolist()
n_drop = (~hmm_df["state_raw"].isin(keep)).sum()
if n_drop:
    print(f"  Removing {n_drop} frames in rare states (< {HMM_RARE_THR*100:.0f}%)")
hmm_df = hmm_df[hmm_df["state_raw"].isin(keep)].copy()
acc_mean = hmm_df.groupby("state_raw")["acceleration"].mean().sort_values()
remap    = {old: new for new, old in enumerate(acc_mean.index)}
hmm_df["HMM_state"]   = hmm_df["state_raw"].map(remap)
hmm_df["state_label"] = hmm_df["HMM_state"].map(STATE_NAMES)
print(f"  Valid observations after rare-state removal : {len(hmm_df)}")
print("  State proportions:")
for s in STATE_ORDER:
    p = (hmm_df["state_label"] == s).mean() * 100
    print(f"    {s:12s} : {p:.1f}%")
PROFILE_COLS = ["speed", "acceleration", "turn_rate_abs",
                "nearest_neighbor_dist", "mean_heading_diff",
                "mean_vel_diff", "density_sum"]
profile = (hmm_df.groupby("state_label")[PROFILE_COLS]
                 .agg(["mean", "std"])
                 .reindex(STATE_ORDER))
profile.columns = [f"{c[0]}_{c[1]}" for c in profile.columns]
profile.to_csv(f"{OUT}/Table1_HMM_states.csv")
print("  Table 1 (HMM state profiles) saved.")
# =============================================================================
# Figure 3: Trajectory state segmentation
# =============================================================================
print("\nFigure 3 - trajectory state segmentation ...")
bat_rng = hmm_df.groupby("bat_id")["frame"].agg(["min", "max"])
groups, visited = [], set()
for bat in bat_rng.index:
    if bat in visited:
        continue
    bmin, bmax = bat_rng.loc[bat]
    co = bat_rng[(bat_rng["min"] <= bmax) &
                 (bat_rng["max"] >= bmin)].index.tolist()
    groups.append(co)
    visited.update(co)
groups = [g for g in groups if len(g) >= 3][:6]
ncols, nrows = 3, 2
fig3, axes3 = plt.subplots(nrows, ncols,
                           figsize=(5.0 * ncols, 4.5 * nrows),
                           constrained_layout=True)
axes3 = np.array(axes3).flatten()
LABEL_FS, TICK_FS, TITLE_FS = 12, 11, 12
for idx, (grp, ax) in enumerate(zip(groups, axes3)):
    sub = hmm_df[hmm_df["bat_id"].isin(grp)]
    for s in STATE_ORDER:
        seg = sub[sub["state_label"] == s]
        ax.scatter(seg["x"], seg["y"],
                   color=STATE_PALETTE[s], s=10, alpha=0.75, zorder=2)
    for bat in grp:
        bsub = sub[sub["bat_id"] == bat].sort_values("frame")
        t_idx = bsub.index[
            (bsub["HMM_state"] != bsub["HMM_state"].shift(1)) &
            bsub["HMM_state"].shift(1).notna()]
        ax.scatter(bsub.loc[t_idx, "x"], bsub.loc[t_idx, "y"],
                   s=70, facecolors="white", edgecolors="black",
                   linewidths=1.0, zorder=3)
    ax.set_xlabel("x (m)", fontsize=LABEL_FS)
    ax.set_ylabel("y (m)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_title(f"Group {idx+1}  (n = {len(grp)} bats)", fontsize=TITLE_FS)
    ax.figure.canvas.draw()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    sbx = xl[0] + 0.05 * (xl[1] - xl[0])
    sby = yl[0] + 0.05 * (yl[1] - yl[0])
    ax.plot([sbx, sbx + 0.5], [sby, sby], "k-", lw=2.5)
    ax.text(sbx + 0.25, sby + 0.03 * (yl[1] - yl[0]),
            "0.5 m", ha="center", fontsize=TICK_FS)
for ax in axes3[len(groups):]:
    ax.set_visible(False)
legend_h = ([mpatches.Patch(color=STATE_PALETTE[s], label=s)
             for s in STATE_ORDER] +
            [plt.Line2D([0], [0], marker="o", color="w",
                        markerfacecolor="white", markeredgecolor="black",
                        markersize=8, label="State transition")])
fig3.legend(handles=legend_h, loc="lower center",
            ncol=4, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig3.savefig(f"{OUT}/Fig3_trajectories.png", dpi=300, bbox_inches="tight")
plt.close(fig3)
print("  -> Fig3_trajectories.png")
# =============================================================================
# Figure 4: KDE distributions
# =============================================================================
print("Figure 4 - kinematic KDE distributions ...")
hmm_df["step_length"] = hmm_df["speed"] * DT
KDE_ITEMS = [
    ("speed",         "Speed (m s$^{-1}$)",                                None),
    ("turn_rate_abs", "Absolute turning rate |$\\omega$| (rad s$^{-1}$)",  (0, 40)),
    ("acceleration",  "Acceleration (m s$^{-2}$)",                         (0, 300)),
    ("step_length",   "Step length (m)",                                   None),
]
fig4, axes4 = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
for ax, (col, xlabel, xlim), lbl in zip(axes4.flatten(), KDE_ITEMS,
                                        ["(A)", "(B)", "(C)", "(D)"]):
    for s in STATE_ORDER:
        vals = hmm_df.loc[hmm_df["state_label"] == s, col].dropna()
        if xlim:
            vals = vals[vals.between(*xlim)]
        vals.plot.kde(ax=ax, color=STATE_PALETTE[s], lw=2.0, label=s)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.text(0.03, 0.97, lbl, transform=ax.transAxes,
            va="top", fontsize=13, fontweight="normal")
    if xlim:
        ax.set_xlim(*xlim)
    ax.legend(fontsize=11, frameon=False)
fig4.savefig(f"{OUT}/Fig4_kinematic_distributions.png",
             dpi=300, bbox_inches="tight")
plt.close(fig4)
print("  -> Fig4_kinematic_distributions.png")
# =============================================================================
# State transitions in social context
# =============================================================================
print("Computing state transitions ...")
ctx = hmm_df[hmm_df["neighbors_2.0m"] > 0].copy()
ctx = ctx.sort_values(["bat_id", "frame"])
ctx["prev_state"] = ctx.groupby("bat_id")["HMM_state"].shift(1)
ctx["transition"] = ((ctx["HMM_state"] != ctx["prev_state"]) &
                     ctx["prev_state"].notna()).astype(int)
n_trans = int(ctx["transition"].sum())
n_elig  = len(ctx)
print(f"  Socially eligible frames : {n_elig}")
print(f"  State transitions        : {n_trans}")
print(f"  Overall rate             : {n_trans / n_elig * 100:.2f}% per frame")
per_bat = (ctx.groupby("bat_id")
              .agg(n_frames=("transition", "count"),
                   n_trans =("transition", "sum"))
              .reset_index())
per_bat["rate_pct"] = per_bat["n_trans"] / per_bat["n_frames"] * 100

# =============================================================================
# Corridor position and local density  (manuscript Section 3.5)
# =============================================================================
# Append after the per_bat block. Uses the HMM switching rate computed above
# (per_bat.rate_pct), not a kinematic proxy.
print("Corridor position analysis ...")

from scipy import stats

# Per-bat mean position and mean density over the same socially eligible frames
# that per_bat was computed from.
_agg = (ctx.groupby("bat_id")
           .agg(mean_x=("x", "mean"),
                mean_y=("y", "mean"),
                mean_rho=("density_sum", "mean"))
           .reset_index())
pos_df = per_bat.merge(_agg, on="bat_id")
pos_df["rate"] = pos_df["rate_pct"] / 100.0

# Corridor midline. The calibration origin is not the channel centre, so the
# midline is taken as the centre of the lateral distribution of all eligible
# positions. Edge vs centre is distance from that midline, NOT a median split
# on the signed coordinate (which separates the two banks instead).
MIDLINE = ctx["x"].median()
pos_df["offset"] = (pos_df["mean_x"] - MIDLINE).abs()
print(f"  Corridor midline (median x) : {MIDLINE:.2f} m")
print(f"  Per-bat mean x range        : "
      f"{pos_df.mean_x.min():.2f} to {pos_df.mean_x.max():.2f} m")
print(f"  Bats                        : {len(pos_df)}")

def _sp(a, b, label):
    r, p = stats.spearmanr(pos_df[a], pos_df[b])
    print(f"  {label:<40s} rs = {r:+.3f}   p = {p:.3f}")
    return r, p

print("\n  Position vs switching rate:")
r_lat,  p_lat  = _sp("mean_x",  "rate", "lateral position (signed)")
r_edge, p_edge = _sp("offset",  "rate", "distance from midline (edge/centre)")
r_down, p_down = _sp("mean_y",  "rate", "downstream position")

print("\n  Density vs position:")
r_dl, p_dl = _sp("mean_x", "mean_rho", "density vs lateral position")
r_dd, p_dd = _sp("mean_y", "mean_rho", "density vs downstream position")

def _mw(mask, label, hi, lo):
    a, b = pos_df.rate[mask], pos_df.rate[~mask]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    print(f"  {label:<28s} {hi} n={mask.sum():2d} ({100*a.mean():.1f}%)  vs  "
          f"{lo} n={(~mask).sum():2d} ({100*b.mean():.1f}%)   p = {p:.3f}")
    return p

print("\n  Median splits:")
p_ec = _mw(pos_df.offset >= pos_df.offset.median(), "edge vs centre",
           "edge", "centre")
p_nf = _mw(pos_df.mean_y >= pos_df.mean_y.median(), "far vs near culvert",
           "far ", "near")

# Partial correlation of lateral position with switching, controlling density,
# via Spearman on ranks residualised against mean density.
_rk = pos_df[["mean_x", "rate", "mean_rho"]].rank()
_res_x = _rk.mean_x - np.polyval(np.polyfit(_rk.mean_rho, _rk.mean_x, 1), _rk.mean_rho)
_res_r = _rk.rate   - np.polyval(np.polyfit(_rk.mean_rho, _rk.rate,   1), _rk.mean_rho)
r_par, p_par = stats.pearsonr(_res_x, _res_r)
print(f"\n  lateral vs rate, density controlled      rs = {r_par:+.3f}   p = {p_par:.3f}")

pos_df.to_csv(f"{OUT}/table_corridor_position.csv", index=False)
print("\n  Saved: table_corridor_position.csv")

# =============================================================================
# Figure 5: Individual variation in transition rates
# =============================================================================
print("Figure 5 - individual transition rates ...")
r_corr = per_bat[["n_frames", "n_trans"]].corr().iloc[0, 1]
m5, b5 = np.polyfit(per_bat["n_frames"], per_bat["n_trans"], 1)
fig5, (ax5A, ax5B) = plt.subplots(1, 2, figsize=(13, 5),
                                  constrained_layout=True)
ax5A.bar(per_bat["bat_id"].astype(str), per_bat["rate_pct"],
         color="steelblue", edgecolor="white", lw=0.4)
ax5A.set_xlabel("Bat ID", fontsize=13)
ax5A.set_ylabel("Transition rate\n(% of socially eligible frames)", fontsize=13)
ax5A.tick_params(axis="x", rotation=90, labelsize=9)
ax5A.tick_params(axis="y", labelsize=12)
ax5A.text(0.02, 0.97, "(A)",
          transform=ax5A.transAxes, va="top", fontsize=13, fontweight="normal")
ax5B.scatter(per_bat["n_frames"], per_bat["n_trans"],
             color="steelblue", s=60, alpha=0.85, zorder=3)
xs5 = np.linspace(per_bat["n_frames"].min(), per_bat["n_frames"].max(), 200)
ax5B.plot(xs5, m5 * xs5 + b5, "--", color="steelblue", lw=1.5,
          label=f"r = {r_corr:.2f}")
ax5B.set_xlabel("Trajectory length (socially eligible frames)", fontsize=13)
ax5B.set_ylabel("Number of transitions", fontsize=13)
ax5B.tick_params(labelsize=12)
ax5B.text(0.02, 0.97, "(B)",
          transform=ax5B.transAxes, va="top", fontsize=13, fontweight="normal")
ax5B.legend(fontsize=11, frameon=False)
fig5.savefig(f"{OUT}/Fig5_transition_rates.png", dpi=300, bbox_inches="tight")
plt.close(fig5)
print("  -> Fig5_transition_rates.png")
# =============================================================================
# GMM social context clustering + Figure 6
# =============================================================================
print("GMM social context clustering ...")
CONTEXT_FEATURES = [
    "nearest_neighbor_dist", "mean_neighbor_dist",
    "mean_heading_diff",     "mean_vel_diff",
    "density_sum",
    "neighbors_0.5m", "neighbors_1.0m", "neighbors_2.0m",
    "visible_bats",
]
ctx = ctx.rename(columns={"HMM_state": "current_state"})
ctx_ml = (ctx[["bat_id", "frame", "current_state", "transition"]
              + CONTEXT_FEATURES]
          .dropna().copy())
print(f"  Context dataset : {len(ctx_ml)} rows x {len(CONTEXT_FEATURES)} features")
print(f"  Transitions     : {int(ctx_ml['transition'].sum())}")
X_ctx = StandardScaler().fit_transform(ctx_ml[CONTEXT_FEATURES])
bic_gmm = {k: GaussianMixture(k, covariance_type="full",
                              random_state=SEED).fit(X_ctx).bic(X_ctx)
           for k in range(2, 7)}
best_k_gmm = min(bic_gmm, key=bic_gmm.get)
print(f"  Optimal GMM k = {best_k_gmm}  (BIC = {bic_gmm[best_k_gmm]:.1f})")
gmm = GaussianMixture(best_k_gmm, covariance_type="full", random_state=SEED)
ctx_ml["cluster"] = gmm.fit_predict(X_ctx)
pca2 = PCA(n_components=2, random_state=SEED)
proj = pca2.fit_transform(X_ctx)
ctx_ml["pc1"], ctx_ml["pc2"] = proj[:, 0], proj[:, 1]
clust_dens   = ctx_ml.groupby("cluster")["density_sum"].mean().sort_values()
ord_clusters = clust_dens.index.tolist()
clust_trans  = ctx_ml.groupby("cluster")["transition"].mean()
pairs = list(combinations(ord_clusters, 2))
raw_p = []
for c1, c2 in pairs:
    r1 = ctx_ml[ctx_ml["cluster"] == c1].groupby("bat_id")["transition"].mean().values
    r2 = ctx_ml[ctx_ml["cluster"] == c2].groupby("bat_id")["transition"].mean().values
    diffs = [np.random.choice(r1, len(r1), replace=True).mean() -
             np.random.choice(r2, len(r2), replace=True).mean()
             for _ in range(1000)]
    raw_p.append(np.mean(np.abs(diffs) >= abs(r1.mean() - r2.mean())))
_, p_adj, _, _ = multipletests(raw_p, method="fdr_bh")
print(f"  All pairwise differences non-significant (FDR): "
      f"{all(p > 0.05 for p in p_adj)}")
rows_cs = []
for i, c in enumerate(ord_clusters):
    vals = ctx_ml[ctx_ml["cluster"] == c]["transition"].values
    boot = [np.random.choice(vals, len(vals), replace=True).mean()
            for _ in range(1000)]
    rows_cs.append({
        "Cluster":      c,
        "N":            len(vals),
        "Prob":         round(vals.mean(), 4),
        "CI_Low":       round(np.percentile(boot, 2.5), 4),
        "CI_High":      round(np.percentile(boot, 97.5), 4),
        "Mean_Density": round(float(clust_dens[c]), 3),
        "p_adj":        round(p_adj[i] if i < len(p_adj) else np.nan, 4),
    })
pd.DataFrame(rows_cs).to_csv(f"{OUT}/Table_cluster_stats.csv", index=False)
palette_gmm = sns.color_palette("viridis", best_k_gmm)
clust_color = {c: palette_gmm[i] for i, c in enumerate(ord_clusters)}
fig6, ax6 = plt.subplots(figsize=(8, 7), constrained_layout=True)
for c in ord_clusters:
    s = ctx_ml[ctx_ml["cluster"] == c]
    ax6.scatter(s["pc1"], s["pc2"],
                color=clust_color[c], s=20, alpha=0.60,
                label=f"Cluster {c}  ($\\bar{{\\rho}}$ = {clust_dens[c]:.2f} m$^{{-1}}$)",
                edgecolors="none")
ax6.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)", fontsize=13)
ax6.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)", fontsize=13)
ax6.tick_params(labelsize=12)
ax6.legend(title="Clusters ordered by mean density $\\rho$",
           fontsize=10, title_fontsize=11, frameon=True,
           framealpha=0.9, edgecolor="0.8",
           markerscale=2.5, loc="upper right")
fig6.savefig(f"{OUT}/Fig6_context_clustering.png",
             dpi=300, bbox_inches="tight")
plt.close(fig6)
print("  -> Fig6_context_clustering.png")
# =============================================================================
# Predictive modeling (Model A and Model B)
# =============================================================================
print("\nPredictive modeling ...")
ctx_ml = ctx_ml.sort_values(["bat_id", "frame"])
ctx_ml["prev_transition"] = (ctx_ml.groupby("bat_id")["transition"]
                                   .shift(1).fillna(0))
ctx_ml["prev_state"]      = (ctx_ml.groupby("bat_id")["current_state"]
                                   .shift(1).fillna(0))
MODEL_A = CONTEXT_FEATURES
MODEL_B = MODEL_A + ["current_state", "prev_transition", "prev_state"]
CLASSIFIERS = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=SEED, class_weight="balanced"),
    "Logistic Reg":  LogisticRegression(
        max_iter=1000, random_state=SEED, class_weight="balanced"),
    "SVM (RBF)":     SVC(
        kernel="rbf", probability=True, random_state=SEED,
        class_weight="balanced"),
    "XGBoost":       XGBClassifier(
        use_label_encoder=False, eval_metric="logloss",
        random_state=SEED, verbosity=0, scale_pos_weight=19),
    "CatBoost":      CatBoostClassifier(
        verbose=0, random_state=SEED, auto_class_weights="Balanced"),
    "LightGBM":      LGBMClassifier(
        random_state=SEED, class_weight="balanced", verbosity=-1),
}
HORIZONS = [1, 3, 5]
def run_model(feature_cols, tag):
    gkf    = GroupKFold(n_splits=N_SPLITS)
    groups = ctx_ml["bat_id"].values
    X_base = ctx_ml[feature_cols].fillna(0).values
    results = {}
    for h in HORIZONS:
        target = (ctx_ml.groupby("bat_id")["transition"]
                        .shift(-h).fillna(0).values)
        for name, clf in CLASSIFIERS.items():
            fold_scores = []
            yt_all, yp_all = [], []
            for tr_i, te_i in gkf.split(X_base, target, groups):
                X_tr, X_te = X_base[tr_i], X_base[te_i]
                y_tr, y_te = target[tr_i],  target[te_i]
                try:
                    X_r, y_r = SMOTE(random_state=SEED).fit_resample(X_tr, y_tr)
                except Exception:
                    X_r, y_r = X_tr, y_tr
                clf.fit(X_r, y_r)
                yp = clf.predict_proba(X_te)[:, 1]
                yd = (yp > 0.5).astype(int)
                auc = (roc_auc_score(y_te, yp)
                       if len(np.unique(y_te)) > 1 else np.nan)
                pr, rc, f1, _ = precision_recall_fscore_support(
                    y_te, yd, average="binary", zero_division=0)
                brier = brier_score_loss(y_te, yp)
                fold_scores.append([auc, pr, rc, f1, brier])
                yt_all.extend(y_te); yp_all.extend(yp)
            arr = np.array(fold_scores)
            results[(name, h)] = {
                "ROC AUC":   arr[:, 0],
                "Precision": arr[:, 1],
                "Recall":    arr[:, 2],
                "F1":        arr[:, 3],
                "Brier":     arr[:, 4],
                "y_true":    np.array(yt_all),
                "y_prob":    np.array(yp_all),
            }
        rows = [{
            "Model":          name,
            "Horizon_frames": h,
            "Horizon_ms":     round(h / 60 * 1000, 1),
            "ROC AUC":   f"{results[(name,h)]['ROC AUC'].mean():.3f} +/- "
                         f"{results[(name,h)]['ROC AUC'].std():.3f}",
            "Precision": f"{results[(name,h)]['Precision'].mean():.3f} +/- "
                         f"{results[(name,h)]['Precision'].std():.3f}",
            "Recall":    f"{results[(name,h)]['Recall'].mean():.3f} +/- "
                         f"{results[(name,h)]['Recall'].std():.3f}",
            "F1":        f"{results[(name,h)]['F1'].mean():.3f} +/- "
                         f"{results[(name,h)]['F1'].std():.3f}",
        } for name in CLASSIFIERS]
        pd.DataFrame(rows).to_csv(f"{OUT}/Table_{tag}_h{h}.csv", index=False)
    return results
print("  Model A (social features only) ...")
res_A = run_model(MODEL_A, "ModelA")
print("  Model B (social + state history) ...")
res_B = run_model(MODEL_B, "ModelB")
for fname, res in [("Table2A_social_only", res_A),
                   ("Table2B_social_state", res_B)]:
    rows = [{
        "Model":     nm,
        "ROC AUC":   f"{res[(nm,1)]['ROC AUC'].mean():.3f} +/- "
                     f"{res[(nm,1)]['ROC AUC'].std():.3f}",
        "Precision": f"{res[(nm,1)]['Precision'].mean():.3f} +/- "
                     f"{res[(nm,1)]['Precision'].std():.3f}",
        "Recall":    f"{res[(nm,1)]['Recall'].mean():.3f} +/- "
                     f"{res[(nm,1)]['Recall'].std():.3f}",
        "F1":        f"{res[(nm,1)]['F1'].mean():.3f} +/- "
                     f"{res[(nm,1)]['F1'].std():.3f}",
    } for nm in CLASSIFIERS]
    pd.DataFrame(rows).to_csv(f"{OUT}/{fname}.csv", index=False)
print("  -> performance tables saved")
# =============================================================================
# Figure 7: ROC curves
# =============================================================================
print("Figure 7 - ROC curves ...")
cmap7 = plt.get_cmap("tab10", len(CLASSIFIERS))
fig7, (ax7A, ax7B) = plt.subplots(1, 2, figsize=(13, 5.5),
                                  constrained_layout=True)
for i, nm in enumerate(CLASSIFIERS):
    r = res_B[(nm, 1)]
    fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
    ax7A.plot(fpr, tpr, color=cmap7(i), lw=1.5,
              label=f"{nm}  (AUC = {r['ROC AUC'].mean():.3f})")
best_A_nm = max(CLASSIFIERS, key=lambda nm: res_A[(nm, 1)]["ROC AUC"].mean())
rA = res_A[(best_A_nm, 1)]
fprA, tprA, _ = roc_curve(rA["y_true"], rA["y_prob"])
ax7A.plot(fprA, tprA, "k--", lw=1.5,
          label=(f"Social-only best ({best_A_nm})\n"
                 f"AUC = {rA['ROC AUC'].mean():.3f}"))
ax7A.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
ax7A.set_xlabel("False positive rate", fontsize=13)
ax7A.set_ylabel("True positive rate",  fontsize=13)
ax7A.tick_params(labelsize=12)
ax7A.text(0.02, 0.98, "(A)", transform=ax7A.transAxes,
          va="top", fontsize=13, fontweight="normal")
ax7A.legend(fontsize=9, frameon=False, loc="lower right")
brier_vals = [res_B[(nm, 1)]["Brier"].mean() for nm in CLASSIFIERS]
ax7B.barh(list(CLASSIFIERS.keys()), brier_vals,
          color=[cmap7(i) for i in range(len(CLASSIFIERS))])
ax7B.set_xlabel("Brier score", fontsize=13)
ax7B.tick_params(labelsize=12)
ax7B.text(0.98, 0.98, "(B)", transform=ax7B.transAxes,
          va="top", ha="right", fontsize=13, fontweight="normal")
ax7B.invert_yaxis()
fig7.savefig(f"{OUT}/Fig7_ROC_calibration.png", dpi=300, bbox_inches="tight")
plt.close(fig7)
print("  -> Fig7_ROC_calibration.png")
# =============================================================================
# SHAP analysis - Model B (Fig 8) and Model A (Fig 8_ModelA)
# =============================================================================
if SHAP_OK:
    print("SHAP analysis - Model B ...")
    X_shap = ctx_ml[MODEL_B].fillna(0)
    y_shap = ctx_ml["transition"]
    try:
        X_r, y_r = SMOTE(random_state=SEED).fit_resample(X_shap, y_shap)
    except Exception:
        X_r, y_r = X_shap, y_shap
    lgbm_s = LGBMClassifier(random_state=SEED,
                            class_weight="balanced", verbosity=-1)
    lgbm_s.fit(X_r, y_r)
    explainer = shap_lib.TreeExplainer(lgbm_s)
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    FEAT_DISPLAY = {
        "prev_state":             "Previous HMM state",
        "current_state":          "Current HMM state",
        "density_sum":            r"Density $\rho$ (m$^{-1}$)",
        "mean_neighbor_dist":     "Mean neighbour dist. (m)",
        "neighbors_1.0m":         r"Neighbours $\leq$ 1.0 m",
        "visible_bats":           "Visible bats",
        "neighbors_2.0m":         r"Neighbours $\leq$ 2.0 m",
        "nearest_neighbor_dist":  "Nearest neighbour dist. (m)",
        "mean_heading_diff":      r"Mean heading deviation $\Delta\theta$",
        "mean_vel_diff":          r"Mean velocity diff. $\Delta s$",
        "neighbors_0.5m":         r"Neighbours $\leq$ 0.5 m",
        "prev_transition":        "Prior-switch indicator",
    }
    plt.rcdefaults()
    plt.close("all")
    matplotlib.rcParams.update({"figure.autolayout": False})
    feat_imp_raw = pd.Series(mean_abs, index=MODEL_B).sort_values(ascending=True)
    feat_imp = feat_imp_raw.copy()
    feat_imp.index = [FEAT_DISPLAY.get(f, f) for f in feat_imp_raw.index]
    colors8 = ["#e07b54" if f in MODEL_A else "#4e8cbe"
               for f in feat_imp_raw.index]
    fig8A, ax8A = plt.subplots(figsize=(6, 6))
    fig8A.set_layout_engine(None)
    ax8A.barh(feat_imp.index, feat_imp.values, color=colors8)
    ax8A.set_xlabel("Mean |SHAP value|", fontsize=13)
    ax8A.tick_params(labelsize=12)
    ax8A.text(0.02, 0.98, "(A)", transform=ax8A.transAxes,
              va="top", ha="left", fontsize=13, fontweight="normal")
    ax8A.legend(handles=[
        mpatches.Patch(color="#e07b54", label="Social / spatial"),
        mpatches.Patch(color="#4e8cbe", label="State history"),
    ], fontsize=11, frameon=False, loc="lower right")
    fig8A.subplots_adjust(left=0.38, right=0.97, top=0.97, bottom=0.10)
    fig8A.savefig(f"{OUT}/_tmp_A.png", dpi=300, bbox_inches="tight")
    plt.close(fig8A)
    plt.close("all")
    matplotlib.rcdefaults()
    display_names = [FEAT_DISPLAY.get(f, f) for f in MODEL_B]
    shap_lib.summary_plot(shap_vals, X_shap,
                          feature_names=display_names,
                          show=False, plot_type="dot",
                          max_display=len(MODEL_B))
    fig8B = plt.gcf()
    fig8B.set_layout_engine(None)
    if fig8B.axes:
        ax_bee = fig8B.axes[0]
        ax_bee.set_title("")
        ax_bee.set_xlabel("SHAP value", fontsize=13)
        ax_bee.tick_params(labelsize=12)
        ax_bee.text(0.02, 0.98, "(B)", transform=ax_bee.transAxes,
                    va="top", fontsize=13, fontweight="normal", color="black")
    fig8B.subplots_adjust(left=0.38, right=0.97, top=0.97, bottom=0.10)
    fig8B.savefig(f"{OUT}/_tmp_B.png", dpi=300, bbox_inches="tight")
    plt.close(fig8B)
    plt.close("all")
    from PIL import Image as _PIL
    import os as _os
    imgA = _PIL.open(f"{OUT}/_tmp_A.png")
    imgB = _PIL.open(f"{OUT}/_tmp_B.png")
    hA   = imgA.height
    wB   = int(imgB.width * hA / imgB.height)
    imgB = imgB.resize((wB, hA), _PIL.LANCZOS)
    combo = _PIL.new("RGB", (imgA.width + wB, hA), (255, 255, 255))
    combo.paste(imgA, (0, 0))
    combo.paste(imgB, (imgA.width, 0))
    combo.save(f"{OUT}/Fig8_SHAP_overview.png")
    _os.remove(f"{OUT}/_tmp_A.png")
    _os.remove(f"{OUT}/_tmp_B.png")
    print("  -> Fig8_SHAP_overview.png")

    # -------------------------------------------------------------------------
    # MODEL A SHAP 
    # Model A uses ONLY social/spatial features - no state history - so the
    # attribution reveals which social variables drive switching predictions
    # independently of any "current state" or "previous state" information.
    # -------------------------------------------------------------------------
    print("SHAP analysis - Model A (social features only) ...")
    X_shap_A = ctx_ml[MODEL_A].fillna(0)
    y_shap_A = ctx_ml["transition"]
    try:
        X_rA, y_rA = SMOTE(random_state=SEED).fit_resample(X_shap_A, y_shap_A)
    except Exception:
        X_rA, y_rA = X_shap_A, y_shap_A
    lgbm_A = LGBMClassifier(random_state=SEED,
                            class_weight="balanced", verbosity=-1)
    lgbm_A.fit(X_rA, y_rA)
    explainer_A = shap_lib.TreeExplainer(lgbm_A)
    shap_vals_A = explainer_A.shap_values(X_shap_A)
    if isinstance(shap_vals_A, list):
        shap_vals_A = shap_vals_A[1]
    mean_abs_A = np.abs(shap_vals_A).mean(axis=0)
    imp_A = pd.Series(mean_abs_A, index=MODEL_A).sort_values(ascending=False)
    print("  Model A top social predictors (mean |SHAP|):")
    for f, v in imp_A.head(3).items():
        print(f"    {f:30s}  {v:.4f}")
    plt.rcdefaults()
    plt.close("all")
    matplotlib.rcParams.update({"figure.autolayout": False})
    feat_imp_A_raw = pd.Series(mean_abs_A, index=MODEL_A).sort_values(ascending=True)
    feat_imp_A = feat_imp_A_raw.copy()
    feat_imp_A.index = [FEAT_DISPLAY.get(f, f) for f in feat_imp_A_raw.index]
    fig8A_A, ax8A_A = plt.subplots(figsize=(6, 6))
    fig8A_A.set_layout_engine(None)
    ax8A_A.barh(feat_imp_A.index, feat_imp_A.values, color="#e07b54")
    ax8A_A.set_xlabel("Mean |SHAP value|", fontsize=13)
    ax8A_A.tick_params(labelsize=12)
    ax8A_A.text(0.02, 0.98, "(A)", transform=ax8A_A.transAxes,
                va="top", ha="left", fontsize=13, fontweight="normal")
    fig8A_A.subplots_adjust(left=0.38, right=0.97, top=0.97, bottom=0.10)
    fig8A_A.savefig(f"{OUT}/_tmp_A_ModelA.png", dpi=300, bbox_inches="tight")
    plt.close(fig8A_A)
    plt.close("all")
    matplotlib.rcdefaults()
    display_names_A = [FEAT_DISPLAY.get(f, f) for f in MODEL_A]
    shap_lib.summary_plot(shap_vals_A, X_shap_A,
                          feature_names=display_names_A,
                          show=False, plot_type="dot",
                          max_display=len(MODEL_A))
    fig8B_A = plt.gcf()
    fig8B_A.set_layout_engine(None)
    if fig8B_A.axes:
        ax_bee_A = fig8B_A.axes[0]
        ax_bee_A.set_title("")
        ax_bee_A.set_xlabel("SHAP value", fontsize=13)
        ax_bee_A.tick_params(labelsize=12)
        ax_bee_A.text(0.02, 0.98, "(B)", transform=ax_bee_A.transAxes,
                      va="top", fontsize=13, fontweight="normal", color="black")
    fig8B_A.subplots_adjust(left=0.38, right=0.97, top=0.97, bottom=0.10)
    fig8B_A.savefig(f"{OUT}/_tmp_B_ModelA.png", dpi=300, bbox_inches="tight")
    plt.close(fig8B_A)
    plt.close("all")
    imgA_A = _PIL.open(f"{OUT}/_tmp_A_ModelA.png")
    imgB_A = _PIL.open(f"{OUT}/_tmp_B_ModelA.png")
    hA_A   = imgA_A.height
    wB_A   = int(imgB_A.width * hA_A / imgB_A.height)
    imgB_A = imgB_A.resize((wB_A, hA_A), _PIL.LANCZOS)
    combo_A = _PIL.new("RGB", (imgA_A.width + wB_A, hA_A), (255, 255, 255))
    combo_A.paste(imgA_A, (0, 0))
    combo_A.paste(imgB_A, (imgA_A.width, 0))
    combo_A.save(f"{OUT}/Fig8_ModelA_SHAP.png")
    _os.remove(f"{OUT}/_tmp_A_ModelA.png")
    _os.remove(f"{OUT}/_tmp_B_ModelA.png")
    print("  -> Fig8_ModelA_SHAP.png")
else:
    print("  SHAP not available - SHAP figures skipped.")
# =============================================================================
# Density-conditioned Markov analysis
# =============================================================================
print("\nDensity-regime analysis ...")
q33 = ctx_ml["density_sum"].quantile(1 / 3)
q67 = ctx_ml["density_sum"].quantile(2 / 3)
print(f"  Tertile thresholds : q33 = {q33:.3f} m^-1,  q67 = {q67:.3f} m^-1")
ctx_ml["density_bin"] = pd.cut(
    ctx_ml["density_sum"],
    bins   = [0, q33, q67, np.inf],
    labels = ["Low", "Medium", "High"],
)
ctx_ml["state_label"] = ctx_ml["current_state"].map(STATE_NAMES)
ctx_ml["next_state"]  = ctx_ml.groupby("bat_id")["state_label"].shift(-1)
df_mc = ctx_ml.dropna(subset=["next_state", "density_bin"]).copy()

# Report the split of transitions between the density-stratified analysis
# and the trajectory endpoints excluded from it (used to explain the
# 30 vs 32 discrepancy noted in Table 3 of the manuscript).
n_all_ctx = int(ctx_ml["transition"].sum())
n_strat   = int(df_mc["transition"].sum())
print(f"  Transitions in ctx_ml (before stratification) : {n_all_ctx}")
print(f"  Transitions assigned to a density stratum      : {n_strat}")
print(f"  Excluded at trajectory endpoints (next state undefined) : "
      f"{n_all_ctx - n_strat}")

regime_rows = []
for d in ["Low", "Medium", "High"]:
    sd = df_mc[df_mc["density_bin"] == d]
    thresh = (f"rho <= {q33:.2f}" if d == "Low"
              else (f"{q33:.2f} < rho <= {q67:.2f}" if d == "Medium"
                    else f"rho > {q67:.2f}"))
    n_trans = int(sd["transition"].sum())
    n_frames = len(sd)
    # Wilson binomial 95% CI on the per-frame switching rate
    ci_lo, ci_hi = proportion_confint(n_trans, n_frames, alpha=0.05, method="wilson")
    regime_rows.append({
        "Regime":                    d,
        "Threshold (m^-1)":          thresh,
        "n bats":                    sd["bat_id"].nunique(),
        "n frames":                  n_frames,
        "n transitions":             n_trans,
        "Transition rate (per frm)": round(sd["transition"].mean(), 4),
        "95% CI lower":              round(ci_lo, 4),
        "95% CI upper":              round(ci_hi, 4),
        "95% CI":                    f"[{ci_lo*100:.1f}–{ci_hi*100:.1f}%]",
    })
tbl3 = pd.DataFrame(regime_rows)
tbl3.to_csv(f"{OUT}/Table3_regime_counts.csv", index=False)
print("\n  Table 3 - density regime statistics:")
print(tbl3.to_string(index=False))
# =============================================================================
# Figure 10: Density-conditioned Markov matrices
# =============================================================================
print("\nFigure 10 - Markov transition matrices ...")
fig10, axes10 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
for ax, (regime, panel_lbl) in zip(
        axes10, [("Low", "(A)"), ("Medium", "(B)"), ("High", "(C)")]):
    sub = df_mc[df_mc["density_bin"] == regime]
    mat = pd.DataFrame(0.0, index=STATE_ORDER, columns=STATE_ORDER)
    for s1 in STATE_ORDER:
        tot = (sub["state_label"] == s1).sum()
        for s2 in STATE_ORDER:
            cnt = ((sub["state_label"] == s1) & (sub["next_state"] == s2)).sum()
            mat.loc[s1, s2] = cnt / tot if tot > 0 else 0.0
    im = ax.imshow(mat.values, vmin=0, vmax=1, cmap="Blues")
    for i in range(3):
        for j in range(3):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold" if i == j else "normal",
                    color="white" if v > 0.55 else "black")
            if i == j:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    fill=False, edgecolor="gold", lw=2.5))
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(STATE_ORDER, fontsize=12, rotation=20)
    ax.set_yticklabels(STATE_ORDER, fontsize=12)
    ax.set_xlabel("Next state",    fontsize=13)
    ax.set_ylabel("Current state", fontsize=13)
    ax.text(0.02, 0.98, panel_lbl, transform=ax.transAxes,
            va="top", fontsize=13, fontweight="bold", color="white")
plt.colorbar(im, ax=axes10, shrink=0.6, label="Transition probability")
fig10.savefig(f"{OUT}/Fig10_Markov_heatmaps.png", dpi=300, bbox_inches="tight")
plt.close(fig10)
print("  -> Fig10_Markov_heatmaps.png")
# =============================================================================
# Monte Carlo posterior predictive check
# =============================================================================
print("\nMonte Carlo posterior predictive check ...")
X_mc = ctx_ml[MODEL_B].fillna(0)
y_mc = ctx_ml["transition"]
try:
    X_r2, y_r2 = SMOTE(random_state=SEED).fit_resample(X_mc, y_mc)
except Exception:
    X_r2, y_r2 = X_mc, y_mc
lgbm_mc = LGBMClassifier(random_state=SEED,
                         class_weight="balanced", verbosity=-1)
lgbm_mc.fit(X_r2, y_r2)
ctx_ml["switch_prob"] = lgbm_mc.predict_proba(X_mc)[:, 1]
observed = ctx_ml.groupby("bat_id")["transition"].sum().values
sim_mat  = np.array([
    ctx_ml.groupby("bat_id").apply(
        lambda g: rng.binomial(1, g["switch_prob"].values).sum()
    ).values
    for _ in range(N_SIMS)
])
sim_mean = sim_mat.mean(axis=0)
ci_lo    = np.percentile(sim_mat, 2.5,  axis=0)
ci_hi    = np.percentile(sim_mat, 97.5, axis=0)
coverage = np.mean((observed >= ci_lo) & (observed <= ci_hi)) * 100
ks_s, ks_p = ks_2samp(observed, sim_mean)
print(f"  Coverage (95% PI) : {coverage:.1f}%")
print(f"  KS test           : statistic = {ks_s:.3f},  p = {ks_p:.3f}")
rows_h = []
for h in HORIZONS:
    r = res_B[("LightGBM", h)]
    rows_h.append({
        "Horizon (frames)": h,
        "Duration (ms)":    round(h / 60 * 1000, 1),
        "ROC AUC":   round(r["ROC AUC"].mean(), 3),
        "Precision": round(r["Precision"].mean(), 3),
        "Recall":    round(r["Recall"].mean(), 3),
        "F1":        round(r["F1"].mean(), 3),
    })
pd.DataFrame(rows_h).to_csv(f"{OUT}/Table_horizons.csv", index=False)
# =============================================================================
# Figure 11: Multi-horizon prediction ROC curves
# =============================================================================
print("Figure 11 - multi-horizon prediction ROC ...")
fig11, ax11 = plt.subplots(1, 1, figsize=(7, 6), constrained_layout=True)
colors_h = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for h, col in zip(HORIZONS, colors_h):
    r = res_B[("LightGBM", h)]
    fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
    ms = round(h / 60 * 1000)
    ax11.plot(fpr, tpr, color=col, lw=2.0,
              label=f"h = {h} frames ({int(ms)} ms),  "
                    f"AUC = {r['ROC AUC'].mean():.3f}")
ax11.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
ax11.set_xlabel("False positive rate", fontsize=13)
ax11.set_ylabel("True positive rate",  fontsize=13)
ax11.tick_params(labelsize=12)
ax11.legend(fontsize=11, frameon=False, loc="lower right")
fig11.savefig(f"{OUT}/Fig11_prediction_PPC.png", dpi=300, bbox_inches="tight")
plt.close(fig11)
print("  -> Fig11_prediction_PPC.png")
# =============================================================================
# Summary of outputs
# =============================================================================
print("\n" + "=" * 60)
print("All analyses complete.")
print(f"Outputs: {os.path.abspath(OUT)}")
print("=" * 60)
all_files = sorted(glob.glob(f"{OUT}/*"))
print(f"\n{'File':<46}  {'Size':>9}")
print("-" * 57)
for f in all_files:
    sz = os.path.getsize(f)
    lb = f"{sz/1024:.1f} KB" if sz < 1e6 else f"{sz/1e6:.2f} MB"
    print(f"  {os.path.basename(f):<44}  {lb:>9}")
