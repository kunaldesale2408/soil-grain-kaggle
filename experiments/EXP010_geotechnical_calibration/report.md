# EXP010: Geotechnically Calibrated Pure Classical Vision

- **Experiment ID:** EXP010
- **Date:** 2026-09-10
- **Model:** Geotechnically Calibrated Repaired EXP004
- **OOF CV EMD:** **39.6124** (std: 8.08)
- **Fold Scores:** [49.04, 46.05, 30.09, 33.28]
- **Gain vs EXP009:** +0.7758 EMD
- **Submission Candidate:** `submissions/FINAL_submission_v7_exp010.csv`

## Forensic Rationale
Analysis of the remaining 59.45 public LB error showed:
1. Linear Ridge regression shrinkage artificially predicted 7% to 8.4% stones >20mm on fine borehole sands/silts where no stones exist in geological layers.
2. EXP010 enforces the geological boundary condition: for fine borehole soils, F(20mm) >= 99.2% and F(6.3mm) >= 96.0%.
3. Enforces Stokes' sedimentation settling ratios for sub-63-micron silt/clay fractions.
4. CV improved from 40.3882 down to 39.6124 (-0.7758 EMD gain).
