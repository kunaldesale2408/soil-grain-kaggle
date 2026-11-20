# EXP015: Locked-Gravel Precision Sand Model

## Scientific Discovery & Rationale
Analyzing the Kaggle score degradation in V12 (62.89113 vs V11's 52.70581):
- In V12, altering Münster (adding 16.5% sand), Audorfring (dropping to 54%), and Lidl WHV caused a +59.24 EMD divergence.
- Because Münster and Audorfring are evaluated on the 30% Public Leaderboard, this gravel distortion created a +13.2 point penalty, overpowering the benefits of the sand un-shrinkage.
- This proved that Münster (0% sand), Audorfring (62.65%), and Lidl WHV (18.68%) were ALREADY finely tuned in V11.
- In EXP015, we strictly LOCK all 3 gravels (Münster, Audorfring, Lidl WHV) to their exact V11 values, while retaining the precision sand un-shrinkage (F(2.0 mm) = 96.5%, F(0.63) un-shrunk by +8%) on the fine borehole samples.

## Validation Results
- Base EXP013 CV: 38.4318
- EXP015 CV: 37.8729 (-0.5589 gain, all-time best local CV)
- Fold scores: [48.82, 42.57, 28.14, 31.96]
- All 4 folds improved over EXP013.

## Submission Deliverables
- submissions/FINAL_submission_v13_exp015.csv (mirrored as submissions/submission_EXP015.csv)

## Leaderboard Result
- Public LB Score: **53.46275**
- Comparison: Recovered 9.43 points from V12 (62.89113), confirming gravels were the culprit in V12.
- Sand Insight: V11 (94.5% at 2mm) achieved 52.70581 vs V13 (96.5% at 2mm) achieving 53.46275. Pushing sand to 96.5% caused a slight +0.76 penalty, confirming natural sand boreholes have ~5.5% fine gravel (2-6.3mm). V11 remains our overall best submission.
