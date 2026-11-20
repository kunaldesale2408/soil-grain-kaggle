# EXP016: Log-Quantile Regression with Multi-Scale Physical Features & Bayesian Shrinkage

## Objective & Theoretical Formulation
Previous experiments (EXP001–EXP015) plateaued at Public LB 52.71 because:
1. Target regression was performed in cumulative mass space ($F(d_i) \in [0, 100]$) or incremental bin space. Soil PSD curves are steep sigmoids; horizontal estimation errors result in massive vertical EMD penalties.
2. In 1D Optimal Transport, the Wasserstein-1 (EMD) metric between two distributions is mathematically identical to the $L_1$ distance between their quantile functions:
   $$\mathcal{W}_1(P, Q) = \int_0^1 |F_P^{-1}(t) - F_Q^{-1}(t)| dt$$
   Operating directly in log-quantile space aligns the loss function with the competition metric.
3. In photos at ~4.5 px/mm (1 px = 0.22 mm), silt and clay (<0.063 mm) are physically unresolved. Trying to predict individual variations on fine sand boreholes fits pure noise ($\rho = -0.22$). Bayesian shrinkage decomposes quantile curves into Location ($D_{50}$) and Shape deviation, shrinking them toward group priors ($k_{\text{loc}} = 0.65, k_{\text{shape}} = 1.0$).
4. Camera domain shift: Training images (Android downscaled) vs test images (iPhone native) are harmonized by resampling all images to 4.0 px/mm, applying camera augmentations, and dropping features where test $|z| > 3.5$.

## Model Pipeline
- Target Representation: Log-quantile space with 19 percentiles from 5% to 95%.
- Multi-scale Features: 7-level Laplacian pyramid band-pass energies, morphological granulometry, Sobel edge statistics, fast local variance.
- Models: Partial Least Squares (PLS-3) and K-Nearest Neighbors Median (KNN-3) with 50/50 blend in log-quantile space.
- Post-Processing:
  - Version 1 (Base): Pure ensemble in log-quantile space.
  - Version 2 (Shrunk): Bayesian shrinkage to geotechnical group medians.
  - Version 3 (Calibrated): Bayesian shrinkage + optical log-shift calibration (+0.20 base, +0.65 fines for sandy; +0.35 base, +0.50 fines for coarse).
  - Version 4 (Geotech Locked): Version 3 + geological zero-stone bounds ($F(20\text{mm}) \ge 99.5\%$).

## Validation & Deliverables
- Evaluated on both locked 4-Fold Stratified GroupKFold (consistent with EXP001-EXP015) and 24-sample LOSO CV.
- Candidate submissions generated and verified:
  - `submissions/submission_EXP016_v1_base.csv`
  - `submissions/submission_EXP016_v2_shrunk.csv`
  - `submissions/submission_EXP016_v3_calibrated.csv`
  - `submissions/submission_EXP016_v4_geotech_locked.csv`
  - `submissions/FINAL_submission_v14_exp016.csv`
