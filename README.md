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

## Data Collection

Data were collected in August–September 2022 at Moore Street bridge, Bristol, VA, USA, which shelters a large colony (~10,000 individuals) of gray bats. A synchronized multi-sensor array of four infrared-modified GoPro Hero3+ cameras (60 fps, 1080p) was installed along the bridge railing. Infrared illumination allowed high-contrast imaging without disturbing the bats.

## Data Processing

1. **3D Reconstruction.** Trajectories were reconstructed from synchronized multi-camera recordings using Direct Linear Transformation (DLT, DLTdv8), yielding continuous x–y–z positional data for each individual. 3D reconstruction was required for unambiguous identity assignment across the four synchronised camera views.
2. **Occlusion Handling.** Brief occlusions of 1–8 frames (when bats left the calibrated volume or were visually obstructed) were identified by visual inspection and filled by linear interpolation between the flanking observed positions. Occlusions exceeding this window were not interpolated, because unique individual identity across the four camera views cannot be maintained beyond this threshold.
3. **2D Projection.** For all analyses, the z coordinate was discarded and positions were projected to the horizontal (x, y) plane. Bats emerge along a creek corridor beneath a bridge, so their lateral and along-stream displacements constitute the primary plane of social interaction geometry; the vertical component during the recording window reflects a shared directed ascent common to all individuals rather than differential social maneuvering between neighbours.

## Analysis Code

`BatCollectiveFlight_Analysis.py` reproduces all figures and tables reported in the manuscript, including HMM behavioral state identification, social-context clustering, predictive modeling with SHAP feature attribution for both Model A and Model B, density-conditioned Markov analysis, and Monte Carlo posterior predictive checks.

### Requirements

Python 3.9 or later, with:

```
hmmlearn, imbalanced-learn, xgboost, catboost, lightgbm, shap,
statsmodels, scikit-learn, pandas, numpy, matplotlib, seaborn
```

### Usage

```bash
pip install hmmlearn imbalanced-learn xgboost catboost lightgbm \
            shap statsmodels
python BatCollectiveFlight_Analysis.py
```

The script reads `bat_tracking_data.csv` from the current directory and writes all figures (300 dpi PNG) and tables (CSV) to a `./figures/` directory. It also runs in Google Colab — upload `bat_tracking_data.csv` via the Files panel, paste the script into a cell, and run.

## Methodological Notes

### Hidden Markov Model

The HMM is fitted directly on RobustScaler-normalised features without PCA, so that state profiles remain interpretable in their original biological units. Full covariance matrices capture inter-feature correlations (e.g. inverse-distance density and nearest-neighbour distance are anti-correlated). BIC is minimised over K = 2–5 states with eight random initialisations per K. Frames assigned to rare states (< 2% of observations) are removed entirely and not reassigned.

### Density Regimes

Three regimes (Low / Medium / High) are defined by data-driven tertile thresholds of the inverse-distance density ρᵢ(t), ensuring adequate observations in every regime for reliable Markov matrix estimation. Note that the density-stratified transition counts sum to 30 rather than the overall 32 transitions reported for socially eligible frames, because two transitions occurring at the terminal frame of individual trajectories — for which the subsequent state required for stratification is undefined — are excluded from this analysis. The code prints this breakdown to the console when it runs.

### Predictive Models

- **Model A** uses nine social and spatial features only (no state history). It serves as a direct test of the independent predictive value of social context.
- **Model B** extends Model A with current HMM state, previous HMM state, and a prior-switch indicator, quantifying the additional contribution of recent behavioral history.
- SMOTE is applied inside each training fold only (never to test folds) to address class imbalance (~3% switching frames).
- GroupKFold cross-validation (5 folds, grouped by bat identity) prevents data leakage across individuals.

### SHAP

Feature attribution is computed on the full dataset using trained LightGBM classifiers for both Model B (`Fig8_SHAP_overview.png`) and Model A (`Fig8_ModelA_SHAP.png`). Reporting the two separately clarifies which predictive information originates from social geometry alone (Model A) versus which arises when recent behavioral history is added (Model B). Because state-history variables mechanically carry strong predictive signal, examining Model A independently is essential to characterise the biological contribution of the social environment. Feature importance rankings were stable across GroupKFold folds.

### 2D Projection

All kinematic and social metrics are computed in the horizontal (x, y) plane. Bats emerge along a creek corridor beneath a bridge; the lateral and along-stream axes constitute the primary plane of social interaction geometry. The vertical component during the 10-second window reflects a shared directed ascent common to all individuals rather than differential social maneuvering.

## Citation

If you use these data or code, please cite the associated manuscript (currently under review at *Ecology and Evolution*).

## Contact

Sumeyye Bakim — sumeyye.bakim@karatay.edu.tr
