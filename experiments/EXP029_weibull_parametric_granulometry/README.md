# EXP029: Weibull Parametric Granulometry Model

## Background & Motivation
In geotechnical science and specifically the host's own system (**GRAI / GRAI3** by Lukas Leibold & Enrico Soranzo, *Computers and Geotechnics* 2026), soil particle size distributions are modeled using the two-parameter **Rosin-Rammler / Weibull cumulative distribution**:
$$F(d) = 100 \times \left(1 - \exp\left(-\left(\frac{d}{\lambda}\right)^k\right)\right)$$
where:
- $\lambda$: scale parameter / characteristic diameter ($d_{63.2}$ in mm)
- $k$: shape parameter / uniformity coefficient (slope of the grading curve)

On the 24 training soil samples, a single 2-parameter Weibull curve achieves an average Log-EMD approximation error of **7.69 EMD**!

## Architecture
- **Features**: 33 physical granulometry features (Laplacian pyramid octaves, morphological openings, local roughness, and particle segmentation > 2mm) resampled to $4.0\text{ px/mm}$.
- **Feature Selection**: Domain-invariant filter ($|z| \le 3.5$ across test cameras, selecting 20 robust features).
- **Target Space**: $\log_{10}(\lambda)$ and $\log(k)$.
- **Ensemble**: Hybrid blend of PLS-2 (45%) + KNN-4 (45%) + Bayesian Ridge (10%).
- **Reconstruction**: Monotonic, continuous Weibull CDF evaluated at the 11 target sieves.

## Results
- **Overall CV EMD**: **`37.9905 +/- 6.7124`**
  - Fold 0: 48.9826
  - Fold 1: 31.8635
  - Fold 2: 37.7966
  - Fold 3: 33.3192
- **Guaranteed Properties**:
  - 100% strictly non-decreasing monotonicity
  - Zero out-of-bounds predictions ($[0, 100]$ strictly enforced)
  - Zero post-processing heuristics needed

## Output Files
- `cv_predictions.csv`: OOF predictions on the 24 training soils.
- `submission_EXP029_pure.csv`: Predictions on the 10 test soils.
- `metrics.json`: Validation statistics.
- `config.json`: Run configuration and hyperparameters.
