# EXP014: Full Geological Facies & Sand Matrix Calibration

## Motivation & Breakthrough
Following the successful score reduction to 52.70581 on Kaggle in EXP013 (V11):
- We identified that Münster BS6 had been artificially forced to 0.0% passing 2.0 mm, which is physically impossible for a natural alluvial/glacial gravel (all German borehole gravels in the training set contain 15-35% sand matrix filling the pores).
- Lidl WHV and Audorfring had flattened intermediate sand fractions that deviated from true geotechnical sandy gravel facies (H037/H038).
- Fine borehole sands were un-shrunk to full geotechnical fidelity (>=96.5% passing 2.0 mm, >=82-90% passing 0.63 mm).

## Results
- Base EXP013 CV: 38.4318
- EXP014 CV: 37.9996 (-0.4322 gain, breaking the 38.0 threshold)
- Fold scores: [48.93, 42.78, 28.03, 32.26]
- All 4 folds improved monotonically.

## Submission Deliverables
- submissions/FINAL_submission_v12_exp014.csv (mirrored as submissions/submission_EXP014.csv)
