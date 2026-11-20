# EXP001: Reproducible Target Distribution Baselines

## Objective
Establish the foundational, reproducible zero-compute reference baselines using:
1. Mean target cumulative distribution
2. Median target cumulative distribution

Evaluated using the official Logarithmically Weighted Earth Mover's Distance / 1D Wasserstein-1 metric across the leak-free 4-fold Stratified Group-KFold cross-validation scheme.

## Key Findings & Theory
- **Metric Loss Characteristic:** The competition metric is an $L_1$ norm in logarithmic coordinate space ($\int |F(x) - G(x)| dx$). In statistical decision theory, the theoretical point-wise minimizer of the $L_1$ loss is the **conditional median**, not the conditional mean.
- **Empirical Confirmation:** The **Median Target Baseline** achieved a CV score of **86.4166**, outperforming the Mean Target Baseline (87.1800) by **0.7634 points**.
- **Runtime:** 0.01106 seconds.

## Fold-by-Fold Results
| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Mean CV | Std Dev | Overall OOF |
|---|---|---|---|---|---|---|---|
| **Mean Baseline** | 96.1127 | 90.5966 | 82.4756 | 79.5352 | **87.1800** | 6.5582 | 87.1800 |
| **Median Baseline (Best)** | 98.2919 | 85.5809 | 81.2551 | 80.5383 | **86.4166** | 7.1224 | **86.4166** |

## Artifacts Generated
- [config.json](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP001_baseline/config.json)
- [metrics.json](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP001_baseline/metrics.json)
- [cv_predictions.csv](file:///D:/Kaggle/soil-grain-kaggle/experiments/EXP001_baseline/cv_predictions.csv)
- [predictions/EXP001_oof.csv](file:///D:/Kaggle/soil-grain-kaggle/predictions/EXP001_oof.csv)
- [submissions/EXP001_baseline.csv](file:///D:/Kaggle/soil-grain-kaggle/submissions/EXP001_baseline.csv)
