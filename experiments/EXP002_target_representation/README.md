# EXP002: Target Representation Benchmark

## Objective
Determine whether predicting incremental mass fractions (and reconstructing cumulative curves via cumsum) improves validation performance compared with direct cumulative regression, compositional transforms (ALR, CLR), and simplex projections.

All strategies were evaluated using identical classical vision features across the locked 4-fold Stratified Group-KFold split ($N=24$ samples) with Ridge regression ($\\alpha=10.0$).

## Benchmark Results

| Strategy | Target Type | Post-Processing | Mean CV (EMD) | CV Std | Overall OOF | Worst Fold (Score) | Monotonicity Violations (Raw) |
|---|---|---|---|---|---|---|---|
| **B2: Incremental Bins (ReLU+Norm -> Cumsum) [WINNER]** | Mass Fractions | Simplex Normalize -> Cumsum | **42.5390** | 12.6468 | **42.5390** | Fold 0 (60.80) | **0 (Guaranteed Monotonic)** |
| **A2: Direct Cumulative (Monotonic)** | Cumulative | Cumulative Maximum | **42.9582** | 12.6984 | **42.9582** | Fold 0 (60.80) | 0 (Enforced) |
| **A3: Direct Cumulative (Isotonic)** | Cumulative | PAVA Isotonic | **42.9851** | 12.6880 | **42.9851** | Fold 0 (60.80) | 0 (Enforced) |
| **A1: Direct Cumulative (Raw)** | Cumulative | Clip to [0,100] & pin 100 | **42.9934** | 12.6824 | **42.9934** | Fold 0 (60.80) | 10 samples |
| **B1: Incremental Bins (Raw Cumsum)** | Mass Fractions | Linear Cumsum | **42.9934** | 12.6824 | **42.9934** | Fold 0 (60.80) | 10 samples |
| **C1: Compositional CLR** | CLR Log-Ratios | CLR Inverse (Softmax) | **47.8747** | 16.5788 | **47.8747** | Fold 0 (74.76) | 0 (Guaranteed Monotonic) |
| **C2: Compositional ALR** | ALR Log-Ratios | ALR Inverse (Softmax) | **47.8747** | 16.5788 | **47.8747** | Fold 0 (74.76) | 0 (Guaranteed Monotonic) |
| **D: Softmax Projection** | Mass Fractions | Softmax Scale | **71.1579** | 8.8507 | **71.1579** | Fold 0 (84.24) | 0 (Guaranteed Monotonic) |

## Artifacts Generated
- [config.json](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP002_target_representation/config.json)
- [metrics.json](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP002_target_representation/metrics.json)
- [cv_predictions.csv](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP002_target_representation/cv_predictions.csv)
- [predictions/EXP002_oof.csv](file:///D:/Kaggle/soil-grain-kaggle/predictions/EXP002_oof.csv)
- [submissions/EXP002_target_representation.csv](file:///D:/Kaggle/soil-grain-kaggle/submissions/EXP002_target_representation.csv)
- [reports/EXP002_target_representation.md](file:///D:/Kaggle/soil-grain-kaggle/reports/EXP002_target_representation.md)
