# EXP002: Target Representation Benchmark Report

**Competition:** Predicting Soil Grain Size Distributions from Images  
**Metric:** Logarithmically Weighted Earth Mover's Distance / 1D Wasserstein-1  
**Experiment ID:** EXP002  
**Baseline Reference (EXP001):** 86.4166  
**Best CV Achieved:** **42.5390** (Strategy B2: Incremental Bins with ReLU+Norm)

---

## 1. Strategy Comparison Table

| Strategy Code | Strategy Name | Target Space | Post-Processing / Reconstruction | Mean CV | Std Dev | Overall OOF | Improvement over EXP001 | Raw Monotonicity Violations |
|---|---|---|---|---|---|---|---|---|
| **B2** | **Incremental Bins (ReLU+Norm -> Cumsum)** | Mass Fractions ($\\Delta y_i$) | $\\max(b, 0) \\rightarrow \\text{norm}(100) \\rightarrow \\text{cumsum}$ | **42.5390** | 12.6468 | **42.5390** | **+43.8776** | **0 (Guaranteed Monotonic)** |
| **A2** | Direct Cumulative (Monotonic) | Cumulative ($F_i$) | Cumulative Maximum (`np.maximum.accumulate`) | **42.9582** | 12.6984 | **42.9582** | +43.4584 | 0 (Enforced) |
| **A3** | Direct Cumulative (Isotonic) | Cumulative ($F_i$) | PAVA Isotonic Regression | **42.9851** | 12.6880 | **42.9851** | +43.4315 | 0 (Enforced) |
| **A1** | Direct Cumulative (Raw) | Cumulative ($F_i$) | Clip to [0, 100] & pin $F_{11}=100$ | **42.9934** | 12.6824 | **42.9934** | +43.4232 | 10 samples violated |
| **B1** | Incremental Bins (Raw Cumsum) | Mass Fractions ($\\Delta y_i$) | Linear $\\text{cumsum}$ | **42.9934** | 12.6824 | **42.9934** | +43.4232 | 10 samples violated |
| **C1** | Compositional CLR | Centered Log-Ratios | Inverse CLR (Softmax) $\\rightarrow \\text{cumsum}$ | **47.8747** | 16.5788 | **47.8747** | +38.5419 | 0 (Guaranteed Monotonic) |
| **C2** | Compositional ALR | Additive Log-Ratios | Inverse ALR (Softmax) $\\rightarrow \\text{cumsum}$ | **47.8747** | 16.5788 | **47.8747** | +38.5419 | 0 (Guaranteed Monotonic) |
| **D** | Simplex Softmax Projection | Mass Fractions ($\\Delta y_i$) | Softmax Scale $\\rightarrow \\text{cumsum}$ | **71.1579** | 8.8507 | **71.1579** | +15.2587 | 0 (Guaranteed Monotonic) |

---

## 2. Fold-by-Fold Comparison

| Strategy | Fold 0 (Silt/Gravel heavy) | Fold 1 (Silt/Sand) | Fold 2 (Sand heavy) | Fold 3 (Gravel heavy) | Mean CV | Std Dev | Worst Fold |
|---|---|---|---|---|---|---|---|
| **B2 (Winner)** | 60.8015 | 47.7752 | 29.6203 | 31.9592 | **42.5390** | 12.6468 | Fold 0 (60.80) |
| **A2 (Monotonic)** | 60.8015 | 49.0872 | 30.0451 | 31.8991 | **42.9582** | 12.6984 | Fold 0 (60.80) |
| **A3 (Isotonic)** | 60.8015 | 49.1311 | 30.0965 | 31.9115 | **42.9851** | 12.6880 | Fold 0 (60.80) |
| **A1 (Raw)** | 60.8015 | 49.1387 | 30.1220 | 31.9115 | **42.9934** | 12.6824 | Fold 0 (60.80) |
| **C1 (CLR)** | 74.7572 | 43.5872 | 29.3972 | 43.7570 | **47.8747** | 16.5788 | Fold 0 (74.76) |
| **D (Softmax)** | 84.2423 | 63.5352 | 62.5485 | 74.3057 | **71.1579** | 8.8507 | Fold 0 (84.24) |

---

## 3. Analysis & Key Questions Answered

### Q1: Does predicting incremental mass fractions actually improve the metric?
**YES.** Strategy B2 (Incremental Bins with ReLU and sum-to-100 normalization) achieves **42.5390**, improving by **0.4544 points** over Direct Cumulative Raw (A1: 42.9934) and **0.4192 points** over Direct Cumulative Monotonic (A2: 42.9582). Because bins are constrained to be non-negative and normalized to sum to 100%, cumulative curves are guaranteed to be strictly non-decreasing with an exact 100.0% endpoint.

### Q2: Does ALR/CLR compositional modeling help?
**NO.** Compositional ALR and CLR models yielded a CV score of **47.8747**, lagging behind Strategy B2 by **5.3357 points**.
- **Root Cause:** In soil mechanics, extreme sieve fractions are legitimately zero (17.8% of all bins are 0.0%, and 91.7% of sieve 200 mm bins are 0.0%). The log-ratio transform requires a pseudo-count ($\\epsilon = 10^{-3}$), which introduces large negative spikes ($\\approx -6.9$) into the regression target space, distorting linear fit stability on boundary fractions.

### Q3: Does monotonic post-processing help?
**YES.** Comparing Direct Cumulative Raw (A1: 42.9934, where 10 samples violated monotonicity) with Monotonic Cumulative Maximum (A2: 42.9582, zero violations) confirms that eliminating non-physical downward dips in the cumulative curve systematically reduces the EMD metric.

### Q4: Is there evidence of unstable folds?
**YES.** Across all 8 strategies, **Fold 0 is consistently the highest-error fold** (score ~60.80), while **Fold 2 is consistently the easiest fold** (score ~29.62).
- **Physical Reason:** Fold 0 contains samples with extreme bimodality: `F827` and `H668` (extreme silts with $>80\%$ passing 0.063 mm) alongside `H038` (a sandy gravel with cobbles $>63$ mm). Predicting both fine and coarse extremes simultaneously makes Fold 0 the hardest validation challenge.

---

## 4. Recommended Target Representation for All Future Experiments

Based strictly on the locked OOF CV results using the official competition metric:
**RECOMMENDED:** **Strategy B2 — Incremental Mass Fractions with Non-Negative Projection and Sum Normalization ($\\max(b, 0) \\rightarrow \\text{normalize}(100) \\rightarrow \\text{cumsum}$).**

- **Why:**
  1. Achieved the best CV score (**42.5390**).
  2. Guarantees mathematical adherence to competition constraints ($F_1 \\le F_2 \\le \\dots \\le F_{11} = 100.0\\%$) without ad-hoc post-processing.
  3. Avoids the zero-imputation instability of log-ratio compositional approaches.
