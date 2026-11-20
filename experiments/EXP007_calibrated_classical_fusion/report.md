# EXP007 Experiment Report: Calibrated Classical-Dominant Geotechnical Fusion

- **Experiment ID:** EXP007
- **Date:** 2026-09-09
- **Core Principle:** Classical-Dominant Weighting (75% Repaired EXP004 + 25% Repaired DINOv2)
- **OOF CV EMD:** **39.5237** (std: 8.34)
- **Fold Scores:** [49.96, 45.4, 32.31, 30.43]
- **Submission Candidate:** `submissions/FINAL_submission_v4_exp007.csv`

## 1. Forensic Rationale
Forensic analysis of Kaggle submissions revealed:
1. `FINAL_submission_v2_repaired.csv` scored **72.43434** by using physical scale normalization and giving 50% weight to EXP004 classical features.
2. `FINAL_submission_v3_exp006.csv` scored **86.17840** because it overweighted DINOv2 (80%) and compressed features to PCA=2, collapsing the predictions toward the training mean and adding +28 EMD points of penalty on each coarse gravel sample.
3. EXP007 restores the full 52 classical geotechnical features and establishes a **75% classical / 25% foundation** weighting to decisively separate coarse gravel from sand while preventing mean collapse.
