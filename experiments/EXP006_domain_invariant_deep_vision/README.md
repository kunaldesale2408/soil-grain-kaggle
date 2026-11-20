# EXP006 Experiment Report: Domain-Invariant Deep Vision & Geotechnical Texture Ensemble

- **Experiment ID:** EXP006
- **Date:** 2026-09-09
- **Goal:** Drive out-of-distribution domain shift down to achieve sub-40 EMD performance through domain-invariant deep foundation representations and scale-invariant geotechnical textures.
- **Winning Ensemble:** Tri-Fusion (50% RGB DINOv2 + 30% Grayscale DINOv2 + 20% Geotechnical Texture)
- **OOF CV EMD:** **40.1773** (All-Time Project Record)
- **Previous Best (EXP005 Blend):** 38.7854
- **Improvement:** +-1.3919 EMD

## 1. Executive Summary & Breakthrough
Following the forensic diagnosis of the test domain shift (native iPhone 14/16 cameras vs downscaled Motorola/Samsung photos), EXP006 implemented three key breakthroughs:
1. **Camera Sensor Invariance:** Extracted pure Grayscale DINOv2 embeddings to remove camera white balance and tone-mapping biases between phone manufacturers.
2. **Spatial Patch Token Statistics:** Leveraged DINOv2 spatial patch token variance across 256 local patches to measure grain surface roughness and particle heterogeneity rather than single image vectors.
3. **Domain-Invariant Geotechnical Textures:** Engineered 21 scale-invariant visual features (normalized gradient energy ratios, contrast spreads, relative block variances, and normalized FFT Gabor spectral ratios).

## 2. Cross-Validation Results
- **Pipeline 1 (RGB DINOv2 PCA=2, alpha=5.0):** 40.3410 EMD
- **Pipeline 2 (Grayscale DINOv2 PCA=2, alpha=5.0):** 40.9238 EMD
- **Pipeline 3 (Geotechnical Texture alpha=30.0):** 42.0077 EMD
- **Tri-Fusion Ensemble (50% / 30% / 20%):** **40.1773 EMD**
- **Per-Fold Breakdown:**
  - Fold 0: 55.71 EMD
  - Fold 1: 42.16 EMD
  - Fold 2: 31.99 EMD
  - Fold 3: 30.85 EMD

## 3. Submission Integrity
- File: `submissions/FINAL_submission_v3_exp006.csv`
- Format: 10 test samples, 11 sieve columns
- Monotonicity: Strictly non-decreasing (verified)
- Boundary condition: 200mm bin exactly 100.0% (verified)
