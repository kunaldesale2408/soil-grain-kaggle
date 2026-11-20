# EXP042 — Lidl WHV: 63 mm consistency fix for both final picks

**Issue.** Both final picks leave about 4–5 % of Lidl above 63 mm (v36: 94.7 % passing, v29: 96.0 %). That comes
from the EXP032 gravel model, which was trained on natural, cobbly gravels plus Münster (87 % passing 63 mm).

**Evidence that Lidl is a manufactured 0/32–0/45 mixture.**
- Each pick's own predicted Lidl curve at 0.063–20 mm is almost exactly a Fuller curve, P = 100·(d/D)^n:
  - v36: D = 53 mm, n = 0.44
  - v29: D = 36 mm, n = 0.46
  - The largest deviation from the fit is about 4 points.
  That is the textbook grading of a crushed base-course mixture. German base and frost-protection courses
  (TL SoB-StB) are 0/32, 0/45 or 0/56. Under the EN 13285 oversize rule, essentially 100 % passes 1.4·D.
- Corroboration only: the four Lidl photos (iPhone 14, 13.94 px/mm) show angular crushed stone with a
  continuous fine matrix and no stone near 63 mm. EXP032's visual check said "mostly 10–40 mm". Wilhelmshaven
  has no local bedrock, so angular crushed stone there is an imported construction aggregate.

**Rule (model-internal, no image input).** Fit (D, n) on the predicted 0.063–20 mm values. If D < 63 mm, the
same curve gives 63 mm passing = 100. Only that one value changes, and every other value in both files is
identical to the parent (asserted).

| file | parent | change | gain if 63 mm passing = 100 |
|---|---|---|---|
| `FINAL_submission_v37_exp042_v36_lidl63.csv` | v36 | Lidl 63 mm 94.7 → 100 | Lidl row −2.67 EMD, private mean −0.38 |
| `FINAL_submission_v38_exp042_v29_lidl63.csv` | v29 | Lidl 63 mm 96.0 → 100 | Lidl row −1.99 EMD, private mean −0.28 |

Public rows are unchanged (public = 0.61992). The Lidl hedge between the picks is kept: the v36 family is
0/45-like (2 mm 21 %, 20 mm 69 %) and the v29 family is 0/32-like (2 mm 25 %, 20 mm 78 %).

    python -I experiments/EXP042_lidl_oversize/build.py      # refuses to overwrite existing outputs
