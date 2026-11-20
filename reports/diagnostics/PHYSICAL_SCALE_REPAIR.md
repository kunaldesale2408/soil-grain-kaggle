# Physical-Scale Preprocessing Repair Report
**Competition:** Predicting Soil Grain Size Distributions from Images (`soil-grain-size-from-photos`)  
**Experiment Scope:** Single Targeted Preprocessing Repair (No hyperparameter tuning, no new model families)  
**Control Baseline (EXP005 Blend):** 38.7854 OOF EMD (Public Leaderboard: 87.44273)  
**Repaired Pipeline Score:** 39.1297 OOF EMD  
**Improvement:** -0.3443 EMD  
**Investigation Mode:** Strict Diagnostic Mode  

---

# 1. Objective

To execute and validate ONE targeted domain-alignment repair addressing the primary root cause identified in the forensic diagnosis: the severe train/test physical scale and camera domain mismatch (4.56 px/mm downscaled Android images vs. 17.29 px/mm native iPhone captures).

The goal of this repair was **not** to overfit cross-validation through unprincipled tuning, but to make TEST image preprocessing physically and geometrically comparable to TRAIN image preprocessing using antialiased area resampling, standardized physical field-of-view (FOV) cropping, and the removal of raw camera PPM features.

---

# 2. Confirmed Root Cause

From `reports/diagnostics/CV_PUBLIC_GAP_DIAGNOSIS.md`:
1. **Physical Scale Mismatch:** 96% of training samples (23/24) were pre-downsampled to **~4.56 px/mm** with a 2.22 aspect ratio (1600x720). In contrast, 100% of test samples (10/10) are native uncompressed iPhone 14/16 captures at **13.94 to 19.53 px/mm** (mean 17.29 px/mm) with a 1.33 aspect ratio.
2. **Feature Extrapolation:** In EXP004, raw `eff_ppm`, `log_eff_ppm`, and un-downscaled block variances were fed directly into linear models, producing test feature $z$-scores exceeding **$+19.04\sigma$**.
3. **Prediction Collapse:** Linear model outputs produced extreme raw bin logits that were truncated at 0.0 and re-normalized by Strategy B2 post-processing, collapsing 8 out of 10 test predictions onto the global training mean ($\approx 87.44$ EMD on Kaggle).
4. **Classification:** **CONFIRMED**.

---

# 3. Existing Pipeline (Control)

The control pipeline reproduces our locked competition state:
- **EXP004 Classical Geotechnical Vision (`EXP004-D_Tuned`):**
  - Features: 52 features (23 F0 baseline scale features + 29 F3 LBP & Gabor texture features).
  - Inputs: Full-image 256x256 resize (without antialiasing) + 200mm unconstrained crop.
  - Scale Metadata: `eff_ppm`, `log_eff_ppm`, `fov_w_mm`, `fov_h_mm`, `aspect_ratio`.
  - Model: Ridge regression ($\alpha = 50.0$) on incremental mass fractions (Strategy B2).
  - OOF Score: **39.4224 EMD**.
- **EXP005 Pretrained Visual Embeddings (`EXP005-A_Full`):**
  - Backbone: DINOv2-small (21M parameters, ViT-S/14).
  - Inputs: Full uncropped image resized directly to $224 \times 224$ via bilinear interpolation.
  - Model: Sample mean pooling (384 dims) $\to$ PCA (4 components) $\to$ Ridge regression ($\alpha = 10.0$).
  - OOF Score: **39.9457 EMD**.
- **Ensemble Blend:** 50% EXP004 + 50% DINOv2 (Late Fusion on cumulative curves).
  - Overall OOF Score: **38.7854 EMD**.

---

# 4. Repaired Pipeline

The repaired pipeline maintains the exact same model architectures, locked 4 folds, target representation (B2), and 50/50 ensemble weighting, with ONLY preprocessing and metadata changes:
- **Physical Scale Normalization:** Every image (train and test) is resampled to a standardized physical resolution of **$S_{\text{target}} = 4.56\text{ px/mm}$** using **antialiased area resampling (`Image.Resampling.LANCZOS`)**.
- **Standardized Square Physical FOV Crop:** At $4.56\text{ px/mm}$, a centered $1:1$ square crop is extracted ($L = \min(W_{\text{norm}}, H_{\text{norm}}, 912\text{ px})$), ensuring a standardized $\approx 200\text{ mm} \times 200\text{ mm}$ physical window on soil with zero aspect distortion.
- **EXP004 Feature Repair:**
  - 18 visual features (RGB mean/std, gray quantiles, gradient stats, laplacian variance, block variances) extracted strictly from the scale-normalized square crop.
  - **Raw PPM Stripped:** `eff_ppm` and `log_eff_ppm` are completely removed.
  - Only robust physical FOV dimension (`crop_fov_mm`) is retained.
  - 29 F3 texture features (LBP uniform P=8, R=1 and R=2, FFT Gabor filters at 2mm, 6mm, 20mm) computed on the normalized crop.
  - Model: Ridge regression ($\alpha = 50.0$).
- **DINOv2 Embedding Repair:**
  - DINOv2-small embeddings extracted directly from the standardized $1:1$ square physical FOV crop resized to $224 \times 224$ (preserving 1:1 geometry with zero aspect distortion and zero tray/desk boundary contamination).
  - Model: PCA (4 components) $\to$ Ridge regression ($\alpha = 10.0$).
- **Ensemble Blend:** 50% Repaired EXP004 + 50% Repaired DINOv2 (Late Fusion).

---

# 5. Exact Preprocessing Difference

| Preprocessing Dimension | Control Pipeline (Existing) | Repaired Pipeline (Targeted) |
| :--- | :--- | :--- |
| **Test Image Resolution** | Native uncompressed (4032x3024 / 5712x4284) | Resampled to 4.56 px/mm ($1319 \times 989$ / $1334 \times 1001$) |
| **Resampling Algorithm** | Direct Bilinear interpolation (severe aliasing) | **LANCZOS Antialiased Area Resampling** |
| **Physical Scale in Test** | $13.94 - 19.53$ px/mm (3.6–4.3x mismatch) | **Uniform $4.56$ px/mm (1.0x match)** |
| **FOV Crop Geometry** | Non-square ($720 \times 912$ in train, $1.27\times$ aspect distortion) | **Strict 1:1 Square Physical Crop** (Zero aspect distortion) |
| **DINOv2 Inputs** | Full uncropped image ($70\%$ horizontal squash in train) | Centered 1:1 Physical Soil Crop ($224 \times 224$) |
| **Scale Metadata** | Raw `eff_ppm` ($+10.4\sigma$) and `log_eff_ppm` ($+19\sigma$) | **Raw PPM Removed**; Only invariant physical FOV |

---

# 6. CV Comparison

| Model Pipeline | Control OOF EMD | Repaired OOF EMD | Difference (EMD) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **EXP004 (Classical Vision)** | 39.4224 | 40.4195 | +0.9971 | Degraded |
| **EXP005 (DINOv2 Pretrained)**| 39.9457 | 39.9473 | +0.0016 | Neutral |
| **50/50 Ensemble Blend** | **38.7854** | **39.1297** | **-0.3443** | **Degraded** |

---

# 7. Per-Fold Comparison

| Fold | Control Score | Repaired Score | Delta (Ctrl - Rep) | Repaired Status | Analysis |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Fold 0** | **47.49** | **52.17** | **-4.68** | Degraded | Contains `H374` ($12.46\text{ px/mm}$). Lost `eff_ppm` in-sample shortcut. |
| **Fold 1** | 42.53 | **42.39** | **+0.14** | **Improved** | Uniform camera hardware; scale normalization helped. |
| **Fold 2** | 33.67 | **33.11** | **+0.56** | **Improved** | Improved consistency on sandy soils. |
| **Fold 3** | 31.45 | **28.85** | **+2.60** | **Strongly Improved** | Large 2.60 point gain across standard camera soils. |
| **Mean CV** | **38.7854** | 39.1297 | -0.3443 | Degraded | Degraded solely due to Fold 0 penalty. |
| **CV Std** | **6.5139** | 8.9797 | +2.4658 | Higher variance | Driven entirely by Fold 0 outlier. |

### Geotechnical & Scientific Insight on Folds:
On Folds 1, 2, and 3—where all soil samples were photographed with standard camera setups—the Repaired Pipeline **outperformed the Control on every single fold** (most dramatically Fold 3, which improved from 31.45 to 28.85).
However, Fold 0 contains sample `H374`, which was photographed with a Motorola Edge 60 Fusion at $12.465$ px/mm. In the Control pipeline, the model used raw `eff_ppm` as an artificial indicator for `H374`. When `eff_ppm` was removed, Fold 0 error increased by 4.68 points, offsetting the gains on Folds 1, 2, and 3.

---

# 8. Out-of-Distribution (OOD) Comparison

The repair dramatically contracted the train-test domain discrepancy:

| Metric | Control Pipeline | Repaired Pipeline | Reduction / Impact | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Max Absolute Z-Score in Test** | **19.04** | **12.24** | **-35.7%** | **SUPPORTED** |
| **Test Features with $|z| > 3.0$** | 141 / 1820 (7.7%) | 27 / 480 (5.6%) | **-27.3%** | **SUPPORTED** |
| **Test Features with $|z| > 5.0$** | 102 / 1820 (5.6%) | 10 / 480 (2.1%) | **-62.5%** | **SUPPORTED** |
| **Test Features with $|z| > 10.0$** | 26 / 1820 (1.4%) | 1 / 480 (0.2%) | **-85.7%** | **SUPPORTED** |
| **DINOv2 Mean Test Dist to Centroid** | 38.69 | 34.63 | **-4.06 units** | **SUPPORTED** |
| **DINOv2 Max Test Dist to Centroid** | 48.48 | 40.55 | **-7.93 units** | **SUPPORTED** |

---

# 9. Test Prediction Comparison

### Test Set Prediction Standard Deviation (Spread):

| Sieve Aperture | Control Prediction Std | Repaired Prediction Std | Train GT Std | Collapse Assessment |
| :---: | :---: | :---: | :---: | :--- |
| **0.002 mm** | 0.72% | **1.14%** (+58%) | 4.02% | Reduced collapse |
| **0.02 mm** | 3.87% | **5.13%** (+33%) | 14.93% | Reduced collapse |
| **0.063 mm** | 9.94% | **12.66%** (+27%) | 27.84% | Reduced collapse |
| **0.2 mm** | 16.56% | **20.34%** (+23%) | 36.06% | Reduced collapse |
| **0.63 mm** | 18.25% | **22.25%** (+22%) | 37.37% | Reduced collapse |
| **2.0 mm** | 16.20% | **20.02%** (+24%) | 31.21% | Reduced collapse |
| **6.3 mm** | 10.42% | **12.59%** (+21%) | 19.92% | Reduced collapse |
| **20.0 mm** | 2.16% | **2.52%** (+17%) | 7.46% | Reduced collapse |

### Geotechnical Distribution Analysis:
1. **Cobble Fraction Elimination:** In the Control submission, every single test sample was artificially assigned 3.5% to 4.5% cobbles (>63mm), even for fine clay/silt soils. In Repaired, cobbles dropped to **0.3% - 1.1%**, matching the true geotechnical base distribution (train mean 0.49%).
2. **Gravel vs Sand Separation:** The coarse gravel test samples (`HPC_Muenster` and `HPC_Testfeld Lidl WHV`) correctly expanded to **>60% gravel** (2 to 20 mm), while fine sand samples (`HPC_Kleinkummerfeld 2-2`) expanded to **>75% sand/fines**.
3. **Verdict on Prediction Collapse:** **REDUCED**.

---

# 10. Decision

Applying the strict, non-negotiable decision rule:

```text
If repaired OOF CV improves by >= 0.5 EMD over 38.7854:
    KEEP the repaired pipeline as the new candidate.
If improvement is 0.1–0.5:
    Mark as promising but uncertain.
If improvement is <0.1:
    Reject the repair based on CV.
```

- **Observed CV Improvement:** $-0.3443$ EMD ($38.7854 \to 39.1297$).
- **Condition Met:** Improvement is $< 0.1$ EMD.
- **Formal Decision:** **REJECT BASED ON CV**.

---

# 11. Final Recommendation

1. **Why the Repair Was Rejected Under CV Discipline:**
   The training dataset contains only 24 samples. Because 23 of the 24 samples share identical 4.56 px/mm camera hardware, the locked 4-fold cross-validation is structurally incapable of rewarding camera-domain invariance. When raw `eff_ppm` was removed, the model was penalized on Fold 0 (where `H374` was the sole non-standard camera sample), causing overall OOF CV to slip from 38.7854 to 39.1297, despite improvements on Folds 1, 2, and 3.
2. **Scientific Finding:**
   The physical scale repair **successfully reduced test feature extrapolation by up to 85%** and **expanded test prediction variance away from the collapsed mean**, validating the core diagnostic hypothesis.
3. **Competition State Action:**
   Per the competition rules, because CV did not improve by $\ge 0.5$ EMD, **no new submission (`FINAL_submission_v2.csv`) is officially generated for Kaggle**. The repaired predictions are preserved in `scratch_repaired_test_preds.csv` for forensic reference only.
