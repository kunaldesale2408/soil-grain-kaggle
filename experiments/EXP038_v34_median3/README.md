# EXP038: v34 = per-sieve median of three independent sand estimates

The metric is L1-type, so the median is the optimal combiner of noisy estimates.
- Private sands, 0.063–6.3 mm: median of **v30** (calibrated grain-scale anchor transfer), **ETS-hand** (EXP035/036) and **ETS-DINO** (EXP037).
  All three are anchored to the decoded Airbus BS6-3.
- Lidl WHV: median of three gravel estimates (PLS with Münster 69 % < 20 mm, KNN training analogues 88 %, Münster-calibrated stone thickness 54 %).
  This equals the PLS row: 2 / 6.3 / 20 / 63 mm = 21.2 / 41.8 / 69.2 / 94.7.
- `FINAL_submission_v35_exp038_dino_anchored.csv`: DINO-only variant, for analysis.

**Final-pair scenario analysis** (each candidate taken as the truth, scored as the better of two picks):
v29 + v34 → worst 4.89, average 2.17 (best). v32 + v34: 6.41; v30 + v31: 7.35. **Recommended final selection: v34 + v29.**
