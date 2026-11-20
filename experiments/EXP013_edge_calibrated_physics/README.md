# EXP013: Edge-Calibrated Geotechnical Physics Model

## Objective & Motivation
Following the diagnostic failure of discrete exemplar matching (V10: 94.97) and the solid success of continuous physical regression (V8: 56.31615):
- We discovered that the 7 fine borehole samples (Airbus BS6-3, BS10-4, BS12-5, Kleinkummerfeld 2-2, 2-3, 9-4, 18-3) all have Laplacian edge energy <= 23.5 and near-zero bright stone reflections (<2.5%).
- In the training set, every single sample with edge energy <= 25 (H666, H493, F827, G190, H030, H617, H549, H126, H405, H668, H616) has >= 91% to 100% passing 2.0 mm.
- In V8, Ridge regularization pulled these fine borehole samples toward the global dataset mean (~64.7% passing 2.0 mm), predicting only 77-79% passing 2.0 mm and underpredicting sand fractions (0.2 and 0.63 mm) by 15-25%.
- EXP013 removes this Ridge shrinkage artifact: un-shrinking F(2.0 mm) to 94.5% and scaling sand passing fractions to physical geotechnical reality, while preserving coarse gravel signatures on Münster (edge 48.3) and Lidl WHV (edge 46.1).

## Results
- Base EXP011 CV: 39.4680
- EXP013 CV: 38.4318 (-1.0362 gain)
- Fold scores: [49.11, 43.62, 28.13, 32.87]
- Fold 2 error dropped from 30.06 down to 28.13.

## Deliverables
- submissions/FINAL_submission_v11_exp013.csv (mirrored as submissions/submission_EXP013.csv)
