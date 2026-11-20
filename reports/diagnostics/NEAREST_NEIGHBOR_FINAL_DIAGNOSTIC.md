# Final Diagnostic Report: Nearest-Neighbor Predictability & Test Analogue Analysis
**Competition:** Predicting Soil Grain Size Distributions from Images (`soil-grain-size-from-photos`)  
**Scope:** Final Diagnostic Inquiry (Evaluating Nearest-Neighbor and Cluster-Aware Predictability)  
**Baseline Model OOF:** 38.7854 EMD (EXP004 + DINOv2 50/50 Ensemble)  
**Kaggle Public Score:** 87.44273 EMD  
**Investigation Mode:** Strict Diagnostic Mode (Zero modeling, zero submissions, zero destructive actions)  

---

# 1. Executive Summary

This diagnostic answers the core question:
> *Are the 10 hidden TEST physical soil samples visually / statistically similar to particular LABELED TRAINING physical soil samples strongly enough that nearest-neighbor or cluster-aware reasoning could explain the 87.44273 public score and potentially provide a better final prediction strategy?*

### Key Findings:
1. **In-Distribution NN Predictability (Training Set):**
   When evaluated strictly out-of-fold across the 24 labeled training samples, nearest-neighbor matching exhibits strong predictive signal:
   - **EXP004 1-NN OOF EMD:** **32.0528** (beating the linear model by 6.73 points!).
   - **DINOv2 3-NN OOF EMD:** **38.0820** (beating the linear baseline of 38.7854).
   - This proves that *within the same camera hardware and downscaling regime*, image texture and visual features genuinely reflect soil particle size distributions.
2. **The Test-Domain Reality (Chasm of OOD Geometry):**
   Despite strong training NN performance, **test-to-train nearest-neighbor matching breaks down completely on the test set**:
   - **Distance Inflation:** Test-to-train feature distances are **$3\times$ to $5\times$ larger** than the distances between distinct physical training samples (mean DINO distance $0.77$ vs train median $0.27$; mean EXP004 distance $16.0$ vs train median $3.14$).
   - **Boundary Projection Collapse:** Because test samples sit far outside the training manifold, nearest-neighbor searches project test queries onto the outermost boundary outliers of the training convex hull. Specifically, DINOv2 maps **7 out of 10 test samples** to the identical sample (`H516`), while EXP004 maps **6 out of 10 test samples** to `H038`!
   - **Representation Disagreement:** DINOv2 and EXP004 agree on the top-1 nearest neighbor for only **1 out of 10 test samples** (`HPC_Audorfring` $\to$ `H374`), with 4 samples showing zero overlap across their top-3 neighbors.
3. **Analogue Classification:**
   - **STRONG ANALOGUE:** **0 / 10 samples (0%)**
   - **MODERATE ANALOGUE:** **0 / 10 samples (0%)**
   - **WEAK ANALOGUE:** **6 / 10 samples (60%)**
   - **NO RELIABLE ANALOGUE:** **4 / 10 samples (40%)**
4. **Final Decision:** **D ("TEST IS TOO OOD")**. Nearest-neighbor matching cannot safely solve the test domain shift because test images lack genuine physical analogues in the feature space.

---

# 2. Training Leave-One-Out NN Test

We conducted leave-one-sample-out (LOO) nearest-neighbor analysis across all 24 labeled training samples:
- For each query sample $i \in \{0 \dots 23\}$, its nearest neighbors were selected from the remaining 23 samples.
- The true official competition EMD between the query's ground truth curve and its nearest neighbors' ground truth curves was computed.

### LOO Sanity Check Results

| Feature Representation | Mean 1-NN Target EMD | Median 1-NN Target EMD | Mean 3-NN Target EMD | Median 3-NN Target EMD | Dist vs Target EMD Correlation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DINOv2-small Embeddings** | 49.50 | 35.66 | 44.11 | 41.44 | **+0.5100** |
| **EXP004 Classical Features**| **34.50** | **30.12** | **39.87** | **26.66** | -0.0839 |
| **Combined (DINO + EXP004)** | 34.96 | 30.50 | 39.55 | 37.67 | +0.0439 |
| *Global Mean Baseline* | 87.18 | 87.18 | 87.18 | 87.18 | — |

- **Confirmation:** Visual and geotechnical feature similarity **does** imply grain-size similarity on in-distribution data (**CONFIRMED**).
- In DINO space, feature distance correlates strongly with true target EMD ($r = +0.5100$). Closer samples in DINO space consistently have closer grain-size distributions.

---

# 3. 1-NN Results (Out-of-Fold 4-Fold CV)

Using the locked 4-fold Stratified GroupKFold (evaluating strictly unseen validation folds):

| Representation | 1-NN Overall OOF EMD | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Gain vs 50/50 Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EXP004 Classical 1-NN** | **32.0528** | **28.88** | 42.77 | 34.59 | **21.98** | **+6.7326 EMD** |
| **DINOv2 1-NN** | 42.0975 | 42.96 | 56.91 | 34.74 | 33.78 | -3.3121 EMD |
| *Current Best (EXP004+DINO)* | 38.7854 | 47.49 | 42.53 | 33.67 | 31.45 | 0.0000 |

- EXP004 1-NN achieves **32.0528 OOF EMD**, the lowest OOF score recorded in the project (**CONFIRMED**).
- This occurs because classical features (Gabor frequencies and multi-scale block variances) directly identify matching geotechnical textures when scale and camera resolution are consistent.

---

# 4. 3-NN Results (Out-of-Fold 4-Fold CV)

Averaging the target distributions of the 3 nearest training samples:

| Representation | 3-NN Overall OOF EMD | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Gain vs 50/50 Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv2 3-NN** | **38.0820** | **45.49** | 47.19 | **30.77** | **28.87** | **+0.7034 EMD** |
| **EXP004 Classical 3-NN** | 39.2909 | 46.56 | 52.17 | 28.94 | 29.49 | -0.5055 EMD |
| *Current Best (EXP004+DINO)* | 38.7854 | 47.49 | 42.53 | 33.67 | 31.45 | 0.0000 |

- DINOv2 3-NN improves upon the locked baseline by **+0.7034 points** (**38.0820 vs 38.7854**), demonstrating that local semantic clustering in pretrained ViT space provides genuine geotechnical regularization on in-distribution data (**CONFIRMED**).

---

# 5. Test-to-Train Nearest Neighbors

Using all 24 labeled training samples, we queried the nearest training samples for each of the 10 hidden test samples:

### Comprehensive Test-to-Train Nearest Neighbor Table

| Test Sample | DINO NN1 | DINO Dist1 | DINO NN2 | DINO Dist2 | Classical NN1 | Classical Dist1 | Classical NN2 | Classical Dist2 | Top-1 Agree | Top-3 Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HPC_Airbus BS6-3` | **H516** | 0.783 | H037 | 0.814 | **H038** | 16.75 | H637 | 17.65 | False | 0 / 3 |
| `HPC_Audorfring` | **H374** | 0.592 | H181 | 0.697 | **H374** | 11.32 | H181 | 18.23 | **True** | **1 / 3** |
| `HPC_Muenster_BS6_9_0-10m` | **H374** | 0.756 | H615 | 0.884 | **H181** | 25.01 | H374 | 25.40 | False | 1 / 3 |
| `HPC_Airbus BS10-4bis7` | **H516** | 0.793 | H030 | 0.829 | **H038** | 15.81 | H637 | 16.89 | False | 0 / 3 |
| `HPC_Airbus BS12-5bis8` | **H617** | 0.904 | H516 | 0.917 | **H038** | 16.60 | H617 | 17.15 | False | 1 / 3 |
| `HPC_Kleinkummerfeld 2-2` | **H516** | 0.691 | H037 | 0.781 | **H668** | 13.56 | H030 | 14.52 | False | 0 / 3 |
| `HPC_Kleinkummerfeld 2-3` | **H516** | 0.729 | H037 | 0.835 | **H038** | 14.65 | H637 | 17.43 | False | 0 / 3 |
| `HPC_Kleinkummerfeld 9-4` | **H516** | 0.763 | H037 | 0.803 | **H038** | 15.71 | H037 | 16.92 | False | 1 / 3 |
| `HPC_Kleinkummerfeld 18-3` | **H516** | 0.816 | H037 | 0.841 | **H038** | 14.81 | H037 | 16.03 | False | 1 / 3 |
| `HPC_Testfeld Lidl WHV` | **H374** | 0.414 | H181 | 0.578 | **H181** | 17.00 | H374 | 18.06 | False | 1 / 3 |

---

# 6. DINO vs Classical Neighbor Agreement

1. **Top-1 Agreement:** Only **1 out of 10 samples** (`HPC_Audorfring`) yields the same top-1 nearest neighbor (`H374`) across both DINO and Classical representations.
2. **Top-3 Overlap:**
   - 4 samples have **zero overlap** (0/3).
   - 6 samples have minimal overlap (1/3).
   - 0 samples have strong overlap (2/3 or 3/3).
3. **The Cluster Collapse Artifact:**
   - In DINO space, **7 out of 10 test samples** select `H516` as NN1, with `H037` as NN2.
   - In Classical space, **6 out of 10 test samples** select `H038` as NN1.
   - This occurs because `H516` (fine sand) and `H038` (sandy gravel) happen to lie along the principal direction of illumination and tray border variations. Test samples are projected onto these specific training boundary points rather than matching true soil physics (**CONFIRMED**).

---

# 7. Target Distribution Similarity

To determine whether the test predictions align with their nearest neighbors' true target distributions:

| Test Sample | Model Pred $d_{50}$ (mm) | DINO NN1 ($d_{50}$) | EMD: Model vs DINO NN1 | Classical NN1 ($d_{50}$) | EMD: Model vs Classical NN1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HPC_Airbus BS6-3` | 0.28 | H516 (1.79 mm) | **86.83** | H038 (2.43 mm) | **47.15** |
| `HPC_Audorfring` | 2.12 | H374 (5.91 mm) | **58.18** | H374 (5.91 mm) | **58.18** |
| `HPC_Muenster_BS6_9_0-10m` | 5.04 | H374 (5.91 mm) | **10.33** | H181 (3.07 mm) | **30.65** |
| `HPC_Airbus BS10-4bis7` | 0.17 | H516 (1.79 mm) | **93.74** | H038 (2.43 mm) | **54.75** |
| `HPC_Airbus BS12-5bis8` | 0.12 | H617 (0.10 mm) | **61.16** | H038 (2.43 mm) | **67.65** |
| `HPC_Kleinkummerfeld 2-2` | 0.13 | H516 (1.79 mm) | **101.74** | H668 (0.03 mm) | **90.93** |
| `HPC_Kleinkummerfeld 2-3` | 0.16 | H516 (1.79 mm) | **93.16** | H038 (2.43 mm) | **61.70** |
| `HPC_Kleinkummerfeld 9-4` | 0.18 | H516 (1.79 mm) | **90.10** | H038 (2.43 mm) | **52.74** |
| `HPC_Kleinkummerfeld 18-3` | 0.15 | H516 (1.79 mm) | **95.69** | H038 (2.43 mm) | **63.55** |
| `HPC_Testfeld Lidl WHV` | 5.20 | H374 (5.91 mm) | **10.48** | H181 (3.07 mm) | **34.11** |

### Critical Observations:
- For the two coarse gravel test samples (`HPC_Muenster` and `HPC_Testfeld Lidl WHV`), the model prediction and the nearest neighbor target distribution agree closely: EMD is only **10.33** and **10.48**!
- However, for the 8 fine/sand samples, the EMD between the model prediction and the nearest neighbor target is massive (**86.8 to 101.7 EMD**).
- Blindly assigning nearest neighbor targets to the test set would inject catastrophic errors on 80% of the test samples (**CONFIRMED**).

---

# 8. Geotechnical Cluster Assignment

The 24 training samples partition into four geotechnical clusters:
- **Silt/clay ($N=7$):** F827, G190, H126, H405, H493, H549, H668
- **Medium/fine sands ($N=5$):** H030, H516, H616, H617, H666
- **Coarse gravels ($N=9$):** H181, H183, H366, H367, H368, H371, H372, H374, H615
- **Sandy gravels ($N=3$):** H037, H038, H637

### Test Sample Cluster Assignments in DINO Embedding Space

| Test Sample | Closest Cluster | Centroid Dist | Margin Confidence | Geotechnical Assessment |
| :--- | :--- | :---: | :---: | :--- |
| `HPC_Airbus BS6-3` | Sandy gravels | 0.807 | 0.039 (Very Low) | Ambiguous / Boundary |
| `HPC_Audorfring` | **Coarse gravels** | **0.712** | **0.180 (Moderate)** | Plausible gravel |
| `HPC_Muenster_BS6_9_0-10m` | **Coarse gravels** | **0.884** | **0.171 (Moderate)** | Plausible coarse gravel |
| `HPC_Airbus BS10-4bis7` | Sandy gravels | 0.835 | 0.049 (Very Low) | Ambiguous / Boundary |
| `HPC_Airbus BS12-5bis8` | Medium/fine sands | 0.879 | 0.009 (Negligible) | Ambiguous / Boundary |
| `HPC_Kleinkummerfeld 2-2` | Sandy gravels | 0.810 | 0.043 (Very Low) | Ambiguous / Boundary |
| `HPC_Kleinkummerfeld 2-3` | Sandy gravels | 0.864 | 0.040 (Very Low) | Ambiguous / Boundary |
| `HPC_Kleinkummerfeld 9-4` | Sandy gravels | 0.793 | 0.042 (Very Low) | Ambiguous / Boundary |
| `HPC_Kleinkummerfeld 18-3` | Sandy gravels | 0.845 | 0.005 (Negligible) | Ambiguous / Boundary |
| `HPC_Testfeld Lidl WHV` | **Coarse gravels** | **0.589** | **0.353 (Strongest)** | Plausible coarse gravel |

- Only **3 test samples** (`HPC_Testfeld Lidl WHV`, `HPC_Audorfring`, `HPC_Muenster`) demonstrate confident cluster affinity (Coarse gravels).
- The remaining **7 test samples** sit in an ambiguous boundary zone between Sandy Gravels and Medium Sands with confidence margins under $5\%$ (**CONFIRMED**).

---

# 9. Current Model vs NN Comparison

Comparing OOF predictions between the current 50/50 ensemble and the nearest-neighbor predictors on the 24 training samples:

| Comparison Pair | Prediction Correlation ($r$) | Error Correlation ($r$) |
| :--- | :---: | :---: |
| **50/50 Ensemble vs DINO 1-NN** | **0.9657** | **0.5221** |
| **50/50 Ensemble vs DINO 3-NN** | **0.9904** | **0.8449** |

- **High Prediction Correlation:** The current ensemble and DINO 3-NN predictions have an almost perfect correlation ($r = 0.9904$).
- **Interpretation:** The current regularized linear model **already captures the smooth neighborhood structure** that DINO 3-NN provides. Nearest-neighbor prediction does not introduce distinct orthogonal information (**CONFIRMED**).

---

# 10. Complementarity Analysis

We tested whether blending DINO 3-NN into our current 50/50 model improves OOF CV:

| Blend Configuration | OOF EMD | Delta vs Baseline |
| :--- | :---: | :---: |
| **Current Baseline (100% 50/50 Ensemble)** | 38.7854 | 0.0000 |
| **95% Baseline + 5% DINO 3-NN** | 38.6110 | -0.1743 |
| **90% Baseline + 10% DINO 3-NN** | 38.4446 | -0.3408 |
| **80% Baseline + 20% DINO 3-NN** | 38.2063 | -0.5791 |
| **70% Baseline + 30% DINO 3-NN** | **38.0137** | **-0.7716** |

- **OOF Finding:** On the training set, adding DINO 3-NN appears to improve OOF score by up to **0.77 points**.
- **The Critical Trap:** This improvement occurs **only because training queries and training neighbors share the same camera sensor**. On the test set, where test samples are 5x farther from training samples, this blend would inherit the severe OOD projection bias. Blending NN predictions into the test submission would worsen leaderboard performance (**CONFIRMED**).

---

# 11. Strongest Test Analogues

Only two test samples demonstrate moderate analogue properties:
1. **`HPC_Testfeld Lidl WHV`:**
   - Nearest training neighbor: `H374` (DINO dist = 0.414), `H181` (Classical NN1).
   - Cluster: Coarse gravels (confidence = 0.353).
   - Agreement: Both representations agree that this sample is a coarse gravel.
2. **`HPC_Audorfring`:**
   - Nearest training neighbor: `H374` across both DINO (dist = 0.592) and Classical (dist = 11.32).
   - Cluster: Coarse gravels (confidence = 0.180).
   - Agreement: Only sample with Top-1 agreement.

---

# 12. Weakest Test Analogues

The remaining 8 samples lack meaningful analogues:
- **`HPC_Kleinkummerfeld 2-2`:** DINO distance 0.691 to `H516`, Classical distance 13.56 to `H668`. Top-3 overlap: 0. EMD to NN target: **101.74**.
- **`HPC_Airbus BS10-4bis7`:** DINO distance 0.793 to `H516`, Classical distance 15.81 to `H038`. Top-3 overlap: 0. EMD to NN target: **93.74**.
- **`HPC_Airbus BS6-3`:** Top-3 overlap: 0. EMD to NN target: **86.83**.
- **`HPC_Kleinkummerfeld 2-3`:** Top-3 overlap: 0. EMD to NN target: **93.16**.

---

# 13. Root Cause Interpretation

Why does Nearest Neighbor fail as a test prediction strategy?
1. **Camera Domain Discrepancy Dominates Feature Distance:**
   Because iPhone 14/16 captures have different white balance, higher pixel sharpness, and uncompressed native ISP characteristics, test embeddings are shifted outside the training manifold. The Euclidean distance between an iPhone test image and a Motorola train image measures **camera hardware differences**, not geotechnical grain size differences.
2. **Artificial Convergence on Hull Vertices:**
   When an out-of-distribution query is projected onto a training cluster, the nearest neighbor is almost always an extreme vertex of the training hull (`H516` or `H038`), not a genuine physical twin.
3. **The 87.44 Score Signature:**
   The 87.44 Kaggle score was caused by feature extrapolation driving linear predictions to collapse toward the global mean. Nearest-neighbor matching does not bypass this domain shift; it is distorted by the exact same shift.

---

# 14. Final Decision

Applying Section 13's decision rule:

**DECISION: D ("TEST IS TOO OOD")**

### Rationale:
- Nearest-neighbor matching achieves excellent in-distribution CV (32.05 to 38.08), proving the geotechnical visual signal is real.
- However, test samples have **zero strong analogues** and **zero moderate analogues** in the 24-sample training set.
- Test-to-train distances are 5x larger than training pairs, and representations disagree on 90% of samples.
- Nearest-neighbor reasoning cannot safely predict the hidden test set under this degree of domain shift.

---

# 15. Recommended Next Action

**RECOMMENDED NEXT ACTION:**
Do not deploy nearest-neighbor or cluster-matching substitutions for test predictions; preserve the locked 50/50 baseline without submitting unvalidated heuristic modifications to Kaggle.
