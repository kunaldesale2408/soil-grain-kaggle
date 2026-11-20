# EXP034: Calibrated grain-scale consensus and a hedge pair

**Problem:** EXP030 has three grain-scale measures for the private sands relative to the decoded anchor (Airbus BS6-3), and they disagreed.

**Calibrations, both measured on the anchor photos:**
- `EXP030/zoom_calib.py`: digital zoom by known factors shows every measure under-reports scale.
  A true 2.0 reads as spectrum 1.58, ACF 1.63, count 1.29. Each reading is inverted through its own curve.
- `EXP030/blur_test.py`: blurring the anchor to the KKF session's sharpness inflates ACF by about 5 % only, so most of
  KKF's ACF excess (12–32 %) is real. KKF ACF readings are divided by 1.05.
- `EXP030/count.py`: third measure, the density of grain highlights per mm² (∝ 1/D²).

**Calibrated k (spec, acf, count) → used:**

| sample | calibrated | v30 (median) | v31 (ACF) |
|---|---|---|---|
| Airbus BS10 | 0.99, 1.04, 0.94 | 0.996* | 1.019* |
| Airbus BS12 | 0.76, 1.05, 0.80 | 0.893* | 1.026* |
| KKF 18-3 | 0.78, 1.18, 0.94 | 0.938 | 1.182 |
| KKF 9-4 | 0.89, 1.27, 0.97 | 0.969 | 1.269 |
| KKF 2-2 | 0.99, 1.17, 1.02 | 1.016 | 1.167 |
| KKF 2-3 | 1.52, 1.35, 1.27 | 1.350 | 1.350 |

\* Airbus siblings (same site and session as the anchor) are shrunk halfway to 1 in log space, because the inversion amplifies noise about 4× near k = 1.

**Pebble check (EXP033):** the detected pebble area of 2 mm and up in the private sands is at or below the anchor's (BS6-3 0.63 %, KKF 2-2 0.69 %, the others 0.12–0.58 %).
Gravel therefore stays at the anchor level, which is already in all candidates.

**Candidates** (public rows and Lidl row identical to v29):
- `FINAL_submission_v30_exp034_kmedian.csv`: primary.
- `FINAL_submission_v31_exp034_hedge_acf.csv`: hedge, with the KKF session coarser.

Mean private-row difference: v30 vs v31 is 3.7 EMD; v29 lies in between (2.0 and 2.3).
Final pick suggestion: **v30 and v31**. Kaggle scores the better of the two, and they bracket the largest correlated
uncertainty (all 4 KKF rows move together).
