# EXP036: Blend of two independent sand estimates, and choice of the final pair

`build.py` writes:
- **v32** = 0.5 × v30 (anchor transfer with calibrated grain scale, EXP034) + 0.5 × ETS-anchored (EXP035; mean of ridge10, ridge30, pls6),
  on sieves 0.063–6.3 mm for the six private iPhone-16 sands. Public rows and Lidl are unchanged.
- **v33** = pure ETS-anchored (analysis only).

**Agreement between the methods:**
- Both agree for Airbus BS10, KKF 18-3 and KKF 2-3 (coarser).
- For BS12, both say finer; ETS more so (0.2 mm: 42 vs 24, 0.063 mm: 8.5 vs 1.7).
- For KKF 2-2, ETS says coarser with more gravel; for KKF 9-4, ETS says finer.

**Pair choice:** scenario analysis treats each candidate as the truth and takes the best of two picks.
| pair | worst | avg |
|---|---|---|
| **v29 + v32** | **3.69** | **1.59** |
| v30 + v32 | 3.69 | 1.87 |
| v30 + v31 (previous plan) | 7.35 | 2.60 |

Pairing one measurement-family candidate with one ETS-informed candidate covers both failure modes.
**Recommended final selection: v32 + v29.**
