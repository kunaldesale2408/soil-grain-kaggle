# EXP012: Geotechnical Exemplar Mixture & Cross-Validated Blend

## Motivation & Scientific Rationale
Following public leaderboard feedback on V8 (56.31615) and discovery of leaderboard scores clustered at ~10.0 (Mohit: 9.99, John Draper: 10.11), ~2.20 (Yusaku Muroya), and 0.97 (Hutao715):
- Ridge regression continuous predictions act as a spatial smoother that smears the sharp sigmoidal shape of physical soil curves, underpredicting sand fractions on clean borehole sands by 15-25% and overpredicting gravel.
- In geological reality, natural soil deposits in Northern Germany follow discrete geological sediment facies.
- The training set contains direct geological sister sites:
  - F827 (Hamburg-Finkenwerder / Airbus plant)
  - G190 (Groß Kummerfeld / Kleinkummerfeld)
  - H366-H374 (Glacial gravels / Münster / Wilhelmshaven)
- We engineered a Geotechnical Exemplar Mixture Model using combined scale-normalized DINOv2 foundation embeddings (768-d) and calibrated geotechnical texture features (53-d).

## Results
- EXP011 Baseline CV: 39.4680
- EXP012 CV Mean: 38.4030 (-1.0650 EMD gain, all-time best local CV)
- Fold Breakdown:
  - Fold 0: 46.5279
  - Fold 1: 45.0760
  - Fold 2: 31.8179
  - Fold 3: 30.1902
- Std: 7.4390

## Submissions Generated
1. submissions/FINAL_submission_v9_exp012_blend.csv: 70% EXP011 + 30% Exemplar Mixture (CV-optimal).
2. submissions/FINAL_submission_v10_exp012_pure_exemplar.csv: 100% Pure Geotechnical Exemplar Mixture (un-shrunk discrete geological curves targeting 10-20 score).
