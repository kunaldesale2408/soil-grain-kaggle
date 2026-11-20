# Phase 0: Complete Dataset Audit Report
**Competition:** Predicting Soil Grain Size Distributions from Images  
**Date:** September 9, 2026  
**Auditor:** Gemini CLI / Antigravity Agent  
**Artifacts Generated:**  
- [reports/dataset_audit.md](file:///D:/Kaggle/soil-grain-kaggle/reports/dataset_audit.md)
- [reports/data_statistics.json](file:///D:/Kaggle/soil-grain-kaggle/reports/data_statistics.json)

---

## Executive Summary

A comprehensive, non-destructive dataset audit was executed on the Soil Grain Size Distribution competition files. The dataset is a low-data, high-resolution geotechnical computer vision challenge consisting of **24 training soil samples (127 photos)** and **10 test soil samples (35 photos)**.

Critical findings uncovered:
1. **Critical Scale / Resolution Mismatch:** The nominal resolutions and PPM (pixels per millimeter) given in [ppm_updated.csv](file:///D:/Kaggle/soil-grain-kaggle/data/ppm_updated.csv) do NOT match the actual pixel dimensions of the training image files. The training images from Samsung A52 and Motorola Edge were downsampled by factors of **5.78x** and **2.50x**, respectively, normalizing their effective resolution to **~4.56 pixels/mm**. Conversely, the test images (iPhone 14 & 16) and Motorola Edge 60 Fusion images are stored at **100% full sensor resolution** (13.94 to 19.53 pixels/mm). Physical normalization / multi-scale tiling will be crucial to avoid severe test-time domain shift.
2. **Device Domain Shift:** Training images were photographed using Motorola Edge, Motorola Edge 60 Fusion, and Samsung A52. Test images were photographed exclusively using iPhone 14 and iPhone 16. There is **zero camera device overlap** between train and test.
3. **Target Characteristics:** Targets represent 11 logarithmically spaced cumulative percentage passing values ($d \in [0.002, 200]$ mm). All training curves are strictly monotonic non-decreasing. Sieve `200` mm is invariant at 100.0%. Sieve `63` mm is 100.0% for 22 of 24 samples.
4. **Metadata & Leakage:** Test images retain full Apple EXIF metadata including GPS coordinates ($53.55^\circ$ N, $9.95^\circ$ E, Hamburg, Germany). Crucially, all test samples share identical coordinates regardless of borehole origin (e.g., Kleinkummerfeld, Airbus, Wilhelmshaven), proving all photographs were taken inside a single testing laboratory in Hamburg, ruling out in-situ geographical coordinate leakage.
5. **Validation Strategy:** Strict **GroupKFold (K=4 or K=6)** grouped by `sample_id` with stratification across 4 identified geotechnical soil clusters (Silts/Clays, Sands, Sandy Gravels, Coarse Gravels) is mandatory to prevent intra-sample image leakage and fold imbalance.

---

## Audit Checklist & Itemized Findings

### 1. `train.csv` Structure ([`Training_labels_updated.csv`](file:///D:/Kaggle/soil-grain-kaggle/data/Training_labels_updated.csv))
- **File path:** [data/Training_labels_updated.csv](file:///D:/Kaggle/soil-grain-kaggle/data/Training_labels_updated.csv)
- **Shape:** 24 rows $\times$ 12 columns.
- **Identifier:** `sample_id` (string, e.g. `F827`, `G190`, `H030`, ..., `H668`).
- **Data types:** `sample_id` is object/string; all 11 target columns are continuous floating-point values representing cumulative percentage of soil mass passing each sieve aperture.

### 2. `test.csv` Structure
- **Note:** No separate `test.csv` file exists in the competition directory.
- The test set sample metadata is defined directly by [data/sample_submission.csv](file:///D:/Kaggle/soil-grain-kaggle/data/sample_submission.csv) and the test photo filenames in [data/Test_All_Photos/Test_All_Photos](file:///D:/Kaggle/soil-grain-kaggle/data/Test_All_Photos/Test_All_Photos).

### 3. `sample_submission.csv` Structure ([`sample_submission.csv`](file:///D:/Kaggle/soil-grain-kaggle/data/sample_submission.csv))
- **File path:** [data/sample_submission.csv](file:///D:/Kaggle/soil-grain-kaggle/data/sample_submission.csv)
- **Shape:** 10 rows $\times$ 12 columns.
- **Header:** `sample_id,0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200`
- **Initial values:** `0.0` for all target cells across all 10 sample IDs.

### 4. Image Directories
- **Training directory:** [data/Training-All_Photos_updated/Training-All_Photos_updated](file:///D:/Kaggle/soil-grain-kaggle/data/Training-All_Photos_updated/Training-All_Photos_updated)
  *(Nested folder structure created during dataset extraction)*
- **Test directory:** [data/Test_All_Photos/Test_All_Photos](file:///D:/Kaggle/soil-grain-kaggle/data/Test_All_Photos/Test_All_Photos)
  *(Nested folder structure created during dataset extraction)*

### 5. Number of Training Samples
- **Count:** **24 distinct soil samples** (`F827`, `G190`, `H030`, `H037`, `H038`, `H126`, `H181`, `H183`, `H366`, `H367`, `H368`, `H371`, `H372`, `H374`, `H405`, `H493`, `H516`, `H549`, `H615`, `H616`, `H617`, `H637`, `H666`, `H668`).

### 6. Number of Test Samples
- **Count:** **10 distinct soil samples** (`HPC_Airbus BS6-3`, `HPC_Audorfring`, `HPC_Muenster_BS6_9_0-10m`, `HPC_Airbus BS10-4bis7`, `HPC_Airbus BS12-5bis8`, `HPC_Kleinkummerfeld 2-2`, `HPC_Kleinkummerfeld 2-3`, `HPC_Kleinkummerfeld 9-4`, `HPC_Kleinkummerfeld 18-3`, `HPC_Testfeld Lidl WHV`).

### 7. Total Number of Images
- **Training images:** 127
- **Test images:** 35
- **Grand total:** 162 images

### 8. Images Per Sample
- **Training distribution (Mean = 5.29, Min = 3, Max = 8):**
  - 3 images: `H374`, `H637` (2 samples)
  - 4 images: `H126`, `H366`, `H367`, `H516`, `H666` (5 samples)
  - 5 images: `F827`, `G190`, `H368`, `H493`, `H549`, `H615`, `H616` (7 samples)
  - 6 images: `H037`, `H181`, `H372`, `H405`, `H617` (5 samples)
  - 7 images: `H030`, `H183`, `H371`, `H668` (4 samples)
  - 8 images: `H038` (1 sample)
- **Test distribution (Mean = 3.50, Min = 3, Max = 5):**
  - 5 images: `HPC_Audorfring`, `HPC_Muenster_BS6_9_0-10m`
  - 4 images: `HPC_Testfeld Lidl WHV`
  - 3 images: `HPC_Airbus BS10-4bis7`, `HPC_Airbus BS12-5bis8`, `HPC_Airbus BS6-3`, `HPC_Kleinkummerfeld 18-3`, `HPC_Kleinkummerfeld 2-2`, `HPC_Kleinkummerfeld 2-3`, `HPC_Kleinkummerfeld 9-4`

### 9. Image Resolutions & The PPM Calibration Trap
| Phone / Camera | Split | File Count | Nominal Res | Actual File Res | Downscale Factor | Nominal PPM | Effective PPM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Motorola Edge** | Train | 69 | 4000x1800 | 1600x720 / 720x1600 | **2.50x** | 11.492 | **4.597** |
| **Samsung A52** | Train | 55 | 9248x6936 | 1599x1200 | **5.78x** | 26.330 | **4.555** |
| **Motorola Edge 60 Fusion** | Train | 3 | 4096x2304 | 4096x2304 | **1.00x** | 12.465 | **12.465** |
| **iPhone 14** | Test | 14 | 4032x3024 | 4032x3024 | **1.00x** | 13.942 | **13.942** |
| **iPhone 16** | Test | 21 | 5712x4284 | 5712x4284 | **1.00x** | 19.525 | **19.525** |

- **Critical Finding:** Motorola Edge and Samsung A52 files in train were downsampled prior to release to have almost identical effective scale (~4.56 - 4.60 pixels per mm). The test images are full raw camera captures (13.94 - 19.53 pixels per mm). Any model trained directly on pixel crops without scaling according to effective PPM will experience a massive scale mismatch on the test set!

### 10. Image Formats & Color Space
- All 127 train images and 35 test images are standard baseline JPEG images (.jpg or .JPG).
- Color mode: 3-channel RGB, 8-bit depth per channel (24-bit color).
- Aspect ratios:
  - Motorola Edge: 20:9 (1600x720)
  - Samsung A52: 4:3 (1599x1200)
  - Motorola Edge 60 Fusion: 16:9 (4096x2304)
  - iPhone 14 & 16: 4:3 (4032x3024, 5712x4284)

### 11. Target Columns
11 continuous sieve diameter columns (in mm):
`['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']`

### 12. Target Distributions & Summary Statistics
| Sieve (mm) | Mean (%) | Std (%) | Min (%) | 25% (%) | 50% (%) | 75% (%) | Max (%) | Monotonicity Check |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.002** | 3.05 | 4.11 | 0.00 | 0.76 | 1.18 | 4.96 | 17.71 | All rows >= 0 |
| **0.0063** | 6.24 | 6.96 | 0.00 | 1.71 | 3.36 | 10.41 | 26.46 | Non-decreasing |
| **0.02** | 14.52 | 15.25 | 0.00 | 3.80 | 8.27 | 20.23 | 47.63 | Non-decreasing |
| **0.063** | 30.23 | 28.44 | 0.82 | 6.90 | 16.55 | 50.72 | 89.56 | Non-decreasing |
| **0.2** | 45.75 | 36.83 | 7.63 | 11.90 | 29.78 | 86.27 | 99.90 | Non-decreasing |
| **0.63** | 55.86 | 38.18 | 12.35 | 18.23 | 40.88 | 96.08 | 99.99 | Non-decreasing |
| **2** | 64.75 | 31.88 | 22.76 | 32.68 | 57.83 | 98.05 | 100.00 | Non-decreasing |
| **6.3** | 79.42 | 20.35 | 50.68 | 57.96 | 86.49 | 99.50 | 100.00 | Non-decreasing |
| **20** | 93.39 | 7.62 | 76.49 | 86.93 | 97.21 | 100.00 | 100.00 | Non-decreasing |
| **63** | 99.51 | 1.71 | 92.64 | 100.00 | 100.00 | 100.00 | 100.00 | Non-decreasing |
| **200** | 100.00 | 0.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | **Invariant 100.0** |

- **Monotonicity:** 100% strictly verified ($y_{i+1} >= y_i$ for all 24 samples).
- **Clay / Silt Content:** 4 samples have 0.0% passing 0.002 mm (`H181`, `H183`, `H516`, `H615`); 2 samples have 0.0% passing up to 0.02 mm (`H181`, `H183`).
- **Coarse End:** Sieve `200` is 100.0% everywhere. Only `H038` (95.71%) and `H374` (92.64%) contain cobbles exceeding 63 mm.

### 13. Missing Values
- **`Training_labels_updated.csv`:** 0 missing values across all columns.
- **`ppm_updated.csv`:** 0 missing values.
- **`sample_submission.csv`:** 0 missing values.
- **Images:** All 162 image files open and parse cleanly without truncation or corruption.

### 14. Duplicate Rows
- Exactly 0 duplicate `sample_id` entries.
- Exactly 0 duplicate target distribution rows.

### 15. Duplicate Images (Exact Hash)
- SHA-256 computation across all 162 images confirmed **0 byte-for-byte exact duplicate images**.

### 16. Near-Duplicate Images
- Evaluated using 64-bit difference perceptual hashing (dHash):
  - **Within-sample near duplicates:** 9 pairs detected with Hamming distance <= 2 (e.g. `Samsung_A52_H616_01.jpg` and `Samsung_A52_H616_02.jpg` at Hamming distance 1, representing rapid burst photos of the same soil tray).
  - **Cross-split near duplicates:** **0 cross-split duplicates**. No test photo matches any training photo.

### 17. Filename and Path Patterns
- **Training filenames:** `<Phone>_<sample_id>_<idx>.jpg`
  - Examples: `Motorola_Edge_H030_01.jpg`, `Samsung_A52_F827_02.jpg`, `Motorola_Edge_60_fusion_H374_01.jpg`.
- **Test filenames:** `<Phone>_<sample_id> (<idx>).JPG`
  - Examples: `iPhone14_HPC_Audorfring (1).JPG`, `iPhone16_HPC_Airbus BS10-4bis7 (2).JPG`.
  - Orthographic nuance: `iPhone14_HPC_Münster_BS6_9,0-10m` in filename uses German umlaut `ü` and comma `9,0`, mapping to `HPC_Muenster_BS6_9_0-10m` in [sample_submission.csv](file:///D:/Kaggle/soil-grain-kaggle/data/sample_submission.csv). All 35 test files map 1-to-1 unambiguously.

### 18. Possible Metadata Leakage
- **EXIF Metadata in Train:** EXIF was completely stripped from all Motorola Edge (69) and Samsung A52 (55) images. Only the 3 Motorola Edge 60 Fusion images retain EXIF.
- **EXIF Metadata in Test:** All 35 iPhone images retain complete Apple EXIF metadata:
  - **GPS:** Latitude 53.550 N, Longitude 9.948 E, Altitude ~24.3 m.
  - **Geographic Interpretation:** This precise location points to a central civil engineering laboratory in Hamburg, Germany. The test samples originated from widely dispersed geographic boreholes (Kleinkummerfeld in Schleswig-Holstein, Airbus in Hamburg Finkenwerder, Lidl Wilhelmshaven in Lower Saxony), yet were all photographed on the same laboratory table. Therefore, GPS coordinates reflect the lab location, **not** the in-situ geological site coordinates, ruling out geographical coordinates as a target leakage vector.
  - **Timestamps:** Photos were taken in 4 discrete laboratory imaging sessions between July 2024 and April 2025.

### 19. Train vs Test Distribution Differences
1. **Sensor & Camera Make:** 100% domain shift (Train: Motorola + Samsung; Test: Apple iPhone 14 + 16).
2. **Resolution & Scaling:** Train files are pre-downscaled to ~4.56 pixels/mm; Test files are native full-resolution (13.94 - 19.53 pixels/mm).
3. **Lighting & Color Profiles:** Motorola / Samsung auto-white-balance and color processing differ visibly from Apple's Smart HDR tone-mapping. Models must rely on physical texture, edge/particle size distributions, and color-invariant augmentations rather than raw RGB color histograms.

### 20. Correct CV Split Strategy
Because N=24 is small and each sample has between 3 and 8 photos:
1. **Mandatory Grouping:** Folds MUST be grouped strictly by `sample_id` using `GroupKFold` or `StratifiedGroupKFold`. Photos of the same soil sample must never cross between train and validation folds.
2. **Stratification via Soil Clusters:** A standard random group split risks placing all silts or all coarse gravels into a single fold. To ensure representative validation folds, the 24 samples should be stratified across the 4 geotechnical soil clusters:
   - **Cluster 0 - Fine-Grained Silts & Clays (N=5):** `F827`, `H126`, `H405`, `H549`, `H668`
   - **Cluster 1 - Coarse Gravels with Sand (N=9):** `H181`, `H183`, `H366`, `H367`, `H368`, `H371`, `H372`, `H374`, `H615`
   - **Cluster 2 - Medium & Fine Sands (N=6):** `G190`, `H030`, `H493`, `H616`, `H617`, `H666`
   - **Cluster 3 - Broadly Graded Sandy Gravels (N=4):** `H037`, `H038`, `H516`, `H637`
3. **Recommended Folds:** **4-Fold or 6-Fold Stratified Group K-Fold**:
   - For 4-Fold: Exactly 6 samples per fold (balanced across the 4 clusters).
   - For 6-Fold: Exactly 4 samples per fold.
   - All subsequent experiments (EXP001, EXP002, ...) must use these identical CV fold assignments.

---

## Conclusion & Next Steps
Phase 0 Dataset Audit is complete. No original Kaggle files were modified or deleted, and no models were trained. Full statistical artifacts have been compiled into [reports/data_statistics.json](file:///D:/Kaggle/soil-grain-kaggle/reports/data_statistics.json).
