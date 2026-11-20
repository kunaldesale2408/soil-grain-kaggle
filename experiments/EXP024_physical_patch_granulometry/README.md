# EXP024: End-to-End Physical Patch & Optical Granulometry Pipeline

## Architecture & Method
1. **Physical Scale Resampling**: All photographs resampled to uniform $4.0\text{ px/mm}$ grid.
2. **Illumination & Sensor Invariance**: Flat-field Gaussian subtraction $(I - \text{Gauss}(I, \sigma)) / \text{std}$, removing phone camera ISP and color temperature bias.
3. **Multi-Scale Physics Extraction**: 33 physical features covering Laplacian pyramid octave energies, mathematical morphological openings at exact sieve radii (0.5mm, 1mm, 2mm, 4mm, 8mm), vectorized local roughness, and direct coarse particle segmentation (> 2mm).
4. **Domain Invariance Filter**: Dropped features exceeding $|z| > 3.5$ on test set to prevent camera extrapolation (retained 20 invariant features).
5. **Continuous Log-Quantile Regression**: Strict 4-Fold Stratified Group-KFold in 19-percentile log-quantile space.
6. **Fréchet Mean Ensemble**: Continuous Wasserstein-1 Barycenter of PLS-2 (40%) and KNN-3 (60%).

## Cross-Validation Results
- **CV Score**: **37.3943 EMD**
- **Optimal Blend**: 40% PLS-2 + 60% KNN-3
- **Runtime**: 0.3s

## Deliverable
- `submissions/FINAL_submission_v23_exp024.csv`
