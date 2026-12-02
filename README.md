# bat-flight-trajectory-data

This repository contains data and code for the study of gray bats (*Myotis grisescens*) during collective emergence flights.

## Data File

**bat_tracking_data.csv** — Processed 2D bat trajectories in tidy format (frame | bat_id | x | y)

| Column   | Description                        |
|----------|------------------------------------|
| `frame`  | Frame number (dt = 1/60 s)         |
| `bat_id` | Unique bat identifier (1–34)       |
| `x`      | X coordinate (metres)              |
| `y`      | Y coordinate (metres)              |

**9_23_allbats_xypts.csv** — DLTdv8 digitized image coordinates, 34 tracks × 4 cameras × 600 frames (`pt<i>_cam<j>_X/_Y`, NaN where a point was not digitized).

**9_23_calibration_dltCoefs.csv** — DLT calibration, 11 parameters per camera, no header.

**9_23_allbats_xyzpts.csv** — Reconstructed 3D coordinates for all 34 individuals (`pt<i>_X/_Y/_Z`), produced by `reconstruct_3d.py` from the two files above. 1,182 of the 600 × 34 track-frames were digitized in at least two cameras and could be triangulated; the remaining 181 single-camera points have no 3D position.

## Data Collection

Data were collected in August–September 2022 in Bristol, VA, USA, at a culvert on the creek upstream of the Moore Street bridge, which shelters a large colony (~10,000 individuals) of gray bats. The colony roosts within this culvert and emerges through a single opening at its downstream end. At sunset the bats funnel into the open creek corridor and navigate downstream along the stream channel, passing beneath the Moore Street bridge, to forage for insects. The corridor is bounded laterally by retaining walls on both sides. A synchronized multi-sensor array of four infrared-modified GoPro Hero3+ cameras (60 fps, 1080p) was installed along the bridge railing. Infrared illumination allowed high-contrast imaging without disturbing the bats.

## Data Processing

1. **3D Reconstruction.** Trajectories were reconstructed from synchronized multi-camera recordings using Direct Linear Transformation (DLT, DLTdv8), yielding continuous x–y–z positional data for each individual. 3D reconstruction was required for unambiguous identity assignment across the four synchronised camera views. The digitized image coordinates, the calibration and the reconstructed 3D coordinates are all deposited here, and `reconstruct_3d.py` rebuilds the 3D positions from the first two.
2. **Occlusion Handling.** Brief occlusions of 1–8 frames (when bats left the calibrated volume or were visually obstructed) were identified by visual inspection and filled by linear interpolation between the flanking observed positions. Occlusions exceeding this window were not interpolated, because unique individual identity across the four camera views cannot be maintained beyond this threshold.
3. **2D Projection.** For all analyses, the z coordinate was discarded and positions were projected to the horizontal (x, y) plane. Bats emerge along a walled creek corridor, so their lateral and along-stream displacements constitute the primary plane of social interaction geometry; the vertical component during the recording window reflects a shared ascent away from the water surface as the bats move downstream from the culvert exit, imposed by the corridor geometry rather than by differential social maneuvering between neighbours. `projection_validation.py` reproduces the measured evidence for this decision.

## Analysis Code

`BatCollectiveFlight_Analysis.py` reproduces all figures and tables reported in the manuscript, including HMM behavioral state identification, social-context clustering, predictive modeling with SHAP feature attribution for both Model A and Model B, density-conditioned Markov analysis, corridor-position analysis, and Monte Carlo posterior predictive checks.

`reconstruct_3d.py` rebuilds the 3D trajectories from the digitized image coordinates and the DLT calibration, and verifies the result against `bat_tracking_data.csv`: each reconstructed track is matched to a `bat_id` by median horizontal residual, the mapping is one-to-one across all 34 individuals, and the residuals are at the micrometre level.

`projection_validation.py` reproduces the checks that justify discarding the vertical coordinate.

```bash
python reconstruct_3d.py 9_23_allbats_xypts.csv 9_23_calibration_dltCoefs.csv \
                         9_23_allbats_xyzpts.csv bat_tracking_data.csv
python projection_validation.py 9_23_allbats_xyzpts.csv
```

### Requirements

Python 3.9 or later. Pinned versions are in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The hidden Markov and descriptive results are stable across environments: the state proportions (38.5% / 37.4% / 24.1%), the 32 recorded transitions, the density tertile thresholds (1.39 and 2.71 m⁻¹) and the corridor-position correlations reproduce exactly. The supervised-classifier results are not. Table 2 and Figures 7–9 depend on scikit-learn, imbalanced-learn, LightGBM, XGBoost and CatBoost, and a run under different versions of those libraries returns ROC AUC values that differ from the published ones by up to 0.05, although the ordering of the classifiers and the Model A to Model B gap are preserved. Use the pinned versions to reproduce the published table.

### Usage

```bash
pip install -r requirements.txt
python BatCollectiveFlight_Analysis.py
```

The script reads `bat_tracking_data.csv` from the current directory and writes all figures (300 dpi PNG) and tables (CSV) to a `./figures/` directory. It also runs in Google Colab — upload `bat_tracking_data.csv` via the Files panel, paste the script into a cell, and run.

## Methodological Notes

### Hidden Markov Model

The HMM is fitted directly on RobustScaler-normalised features without PCA, so that state profiles remain interpretable in their original biological units. Full covariance matrices capture inter-feature correlations (e.g. inverse-distance density and nearest-neighbour distance are anti-correlated). BIC is minimised over K = 2–5 states with eight random initialisations per K. Frames assigned to rare states (< 2% of observations) are removed entirely and not reassigned.

### Density Regimes

Three regimes (Low / Medium / High) are defined by data-driven tertile thresholds of the inverse-distance density ρᵢ(t), ensuring adequate observations in every regime for reliable Markov matrix estimation. Note that the density-stratified transition counts sum to 30 rather than the overall 32 transitions reported for socially eligible frames, because two transitions occurring at the terminal frame of individual trajectories — for which the subsequent state required for stratification is undefined — are excluded from this analysis. The code prints this breakdown to the console when it runs. The 927 frames tabulated are the 965 socially eligible bat-frame observations less the terminal frame of each of the 34 trajectories and four observations with incomplete social features.

### Corridor Position

Because all individuals traversed the same confined corridor, the pipeline also tests whether position within it covaries with switching or with local density. Lateral position is taken as distance from the corridor midline, defined as the median cross-stream coordinate of all socially eligible observations, because the calibration origin is not the channel centre. Neither axis predicts switching, and the per-bat table is written to `figures/table_corridor_position.csv`.

### Predictive Models

- **Model A** uses nine social and spatial features only (no state history). It serves as a direct test of the independent predictive value of social context.
- **Model B** extends Model A with current HMM state, previous HMM state, and a prior-switch indicator, quantifying the additional contribution of recent behavioral history.
- SMOTE is applied inside each training fold only (never to test folds) to address class imbalance (~3% switching frames).
- GroupKFold cross-validation (5 folds, grouped by bat identity) prevents data leakage across individuals.

### SHAP

Feature attribution is computed on the full dataset using trained LightGBM classifiers for both Model B (`Fig8_SHAP_overview.png`) and Model A (`Fig8_ModelA_SHAP.png`). Reporting the two separately clarifies which predictive information originates from social geometry alone (Model A) versus which arises when recent behavioral history is added (Model B). Because state-history variables mechanically carry strong predictive signal, examining Model A independently is essential to characterise the biological contribution of the social environment. Feature importance rankings were stable across GroupKFold folds.

### 2D Projection

All kinematic and social metrics are computed in the horizontal (x, y) plane. Bats emerge along a walled creek corridor; the lateral and along-stream axes constitute the primary plane of social interaction geometry. The vertical component during the 10-second window reflects a shared ascent away from the water surface as the bats move downstream from the culvert exit.

The decision is backed by measurement rather than assumption, and `projection_validation.py` reproduces every figure below. Mean vertical velocity is positive for all 34 individuals (+4.7 m/s, range 3.6 to 5.6). The 2D and 3D inverse-distance density estimates correlate at Spearman r = 0.981 and their tertile assignments coincide for 92.4% of bat-frame observations, so the density ordering the analyses use survives the projection. Vertical and horizontal separation covary positively (r = 0.438, n = 1,489 pairs): mean absolute vertical separation is 0.58 m for the closest third of pairs and 1.36 m for the farthest, and is slightly smaller among high-density than low-density pairs (0.93 m versus 1.06 m), the opposite of what vertical compensation for horizontal crowding would produce.

## Citation

If you use these data or code, please cite the associated manuscript (currently under review at *Ecology and Evolution*).

## Contact

Sumeyye Bakim — sumeyye.bakim@karatay.edu.tr
