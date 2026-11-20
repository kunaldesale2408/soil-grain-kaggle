# EXP032: Gravel model for Lidl WHV (private, iPhone 14, same day as Münster)

**Features** (4 px/mm on train and test, tray interior, flat-fielded):
- `features.py`: normalised grey pattern spectrum (`spec_*`) and a watershed stone segmentation (`seg_*`).
  The segmentation over-fragments large stones (Münster cobbles come out 92 % < 10 mm), so it is not used.
- `binary_gran.py`: binary granulometry. Stones are pixels brighter than a 20 mm local mean;
  `thin_d` is the share of stone area removed by an opening of size d. This **underestimates** cobbles,
  because only the lit half counts (Münster: 91 % thinner than 16 mm, yet 20 mm passing is 35 %).

**Gravel group** = 13 training gravels + Münster (decoded). Leave-one-out EMD on the training gravels: PLS-1 24.0, PLS-2 21.0,
KNN-3 22.0, median 24.1. Holding Münster out fails for every model (71–95), since nothing predicts a sample coarser than the rest.
So Münster must stay in training: Lidl lies between it and the training cluster, and the nearest analogue is H374.

**Lidl WHV (v29)** = 50/50 of PLS-1 and KNN-3 (neighbours H374, H183, H615):

| | 0.063 | 0.2 | 0.63 | 2 | 6.3 | 20 | 63 |
|---|---|---|---|---|---|---|---|
| v21/v28 (old guess) | 0.0 | 2.1 | 6.2 | 10.5 | 19.1 | 48.1 | 85.6 |
| **v29** | 6.1 | 9.1 | 13.8 | 24.9 | 49.4 | 78.3 | 96.0 |

The visual check agrees: clast-supported angular crushed stone, mostly 10–40 mm, finer than Münster and coarser than H183/H371/H615.
Output: `submissions/FINAL_submission_v29_exp032.csv` (= v28 with only the Lidl row changed; public score is unchanged by construction).
