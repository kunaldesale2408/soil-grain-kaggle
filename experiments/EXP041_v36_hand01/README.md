# EXP041 — v36: v34 with the ETS-hand vote retrained on all unmixed ETS photos

`submissions/FINAL_submission_v36_exp041_hand01.csv`

v36 is identical to v34 (EXP038) except that the ETS-hand vote in the per-sieve median uses every `_01` ETS photo
(EXP040: ETS CV 43.49 → 43.18, blind BS6-3 7.71 → 6.57). The v30 and ETS-DINO votes are unchanged. Lidl
(PLS gravel row) and the public rows are unchanged, so public = 0.61992, the same as v34.

| private sand | EMD(v34, v36) |
|---|---|
| Airbus BS10-4bis7 | 1.27 |
| Airbus BS12-5bis8 | 0.00 |
| Kleinkummerfeld 18-3 | 1.55 |
| Kleinkummerfeld 2-2 | 0.15 |
| Kleinkummerfeld 2-3 | 0.38 |
| Kleinkummerfeld 9-4 | 0.05 |
| **mean over the 7 private rows** | **0.49** |

Hedge check against older candidates as "truth" (v28–v33, v35), pairing each with v29:

| pair | worst case | mean |
|---|---|---|
| v34 + v29 | 7.92 | 3.74 |
| v36 + v29 | 7.92 | 3.81 |

That scenario set contains the old ETS-hand vote (v32, v33), so it leans towards v34 by construction. It
can't tell apart two files only 0.49 apart. The evidence for v36 is the component-level check (EXP040).
The expected gain is small, at most about 0.5 EMD and likely less.

The build refuses to overwrite an existing output and asserts that the non-sand rows equal v34's.

    python -I experiments/EXP041_v36_hand01/build.py
