"""
Official Metric Implementation for Kaggle Soil Grain Size Distribution Competition.

Metric: Logarithmically Weighted Earth Mover's Distance / 1D Wasserstein-1.
Lower is better. Perfect prediction = 0.0.

Support Points (mm):
  0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0

Coordinates:
  x = log10(sieve_diameter)
  Spacing: delta_log10(d) ~ 0.5 decades per step across 5.0 decades.
"""

from typing import Union, Tuple, Optional
import numpy as np
import pandas as pd
import scipy.stats


# Official 11 Sieve Support Diameters in millimeters
SUPPORT_POINTS = np.array([
    0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0
], dtype=np.float64)

# Exact Column Names used in Training_labels_updated.csv and sample_submission.csv
COLUMN_NAMES = [
    '0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200'
]

# Logarithmic coordinates (base 10)
LOG_SUPPORT_POINTS = np.log10(SUPPORT_POINTS)

# Interval widths in log10 space (10 intervals)
# Each interval width is ~0.5 decades
LOG_INTERVALS = np.diff(LOG_SUPPORT_POINTS)

# Total logarithmic range from 0.002 mm to 200 mm (exactly 5.0 decades)
TOTAL_LOG_RANGE = LOG_SUPPORT_POINTS[-1] - LOG_SUPPORT_POINTS[0]


def validate_predictions(
    y: Union[np.ndarray, pd.DataFrame, list],
    name: str = "Predictions",
    check_monotonic: bool = True,
    check_endpoint: bool = True,
    tolerance: float = 1e-4
) -> np.ndarray:
    """
    Validates input format, shape, bounds, monotonicity, and endpoint for soil grain curves.

    Parameters
    ----------
    y : Union[np.ndarray, pd.DataFrame, list]
        Array of cumulative passing percentages (0 to 100).
    name : str
        Variable name for descriptive error messages.
    check_monotonic : bool
        If True, validates that y is monotonically non-decreasing.
    check_endpoint : bool
        If True, validates that the final sieve (200 mm) equals 100.0.
    tolerance : float
        Numerical tolerance for float comparison.

    Returns
    -------
    np.ndarray
        Cleaned 2D numpy array of shape (N, 11).
    """
    if isinstance(y, pd.DataFrame):
        # If DataFrame has sample_id, drop it or select target columns
        matching_cols = [c for c in COLUMN_NAMES if c in y.columns]
        if len(matching_cols) == len(COLUMN_NAMES):
            arr = y[COLUMN_NAMES].values.astype(np.float64)
        else:
            arr = y.values.astype(np.float64)
    else:
        arr = np.asarray(y, dtype=np.float64)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D array, got {arr.ndim}D.")

    if arr.shape[1] != len(SUPPORT_POINTS):
        raise ValueError(
            f"{name} must have {len(SUPPORT_POINTS)} columns corresponding to support points, "
            f"got {arr.shape[1]} columns."
        )

    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    if np.any(arr < -tolerance) or np.any(arr > 100.0 + tolerance):
        raise ValueError(
            f"{name} values must be percentages in [0.0, 100.0]. "
            f"Found min={arr.min():.4f}, max={arr.max():.4f}."
        )

    # Clip slight floating point excursions
    arr = np.clip(arr, 0.0, 100.0)

    if check_monotonic:
        diffs = np.diff(arr, axis=1)
        if np.any(diffs < -tolerance):
            invalid_rows = np.where(np.any(diffs < -tolerance, axis=1))[0]
            raise ValueError(
                f"{name} must be monotonically non-decreasing. "
                f"Monotonicity violated at row indices: {invalid_rows.tolist()}."
            )

    if check_endpoint:
        last_col = arr[:, -1]
        if np.any(np.abs(last_col - 100.0) > tolerance):
            invalid_rows = np.where(np.abs(last_col - 100.0) > tolerance)[0]
            raise ValueError(
                f"{name} final column (200 mm) must equal 100.0. "
                f"Violated at row indices: {invalid_rows.tolist()}."
            )

    return arr


def log_weighted_emd(
    y_true: Union[np.ndarray, pd.DataFrame, list],
    y_pred: Union[np.ndarray, pd.DataFrame, list],
    method: str = "step",
    normalize_by_range: bool = False,
    return_mean: bool = True
) -> Union[float, np.ndarray]:
    r"""
    Computes the Logarithmically Weighted Earth Mover's Distance / 1D Wasserstein-1 metric.

    Mathematical Definition:
      Let x = log10(d) be the logarithmic sieve size in decades.
      Let F(x) and G(x) be the true and predicted cumulative mass distributions (in % or normalized to 1).
      The 1D Wasserstein-1 distance is:
          W_1(F, G) = \int_{-\infty}^{\infty} |F(x) - G(x)| dx

      On discrete sieve intervals [x_i, x_{i+1}) with empirical cumulative values F_i and G_i:
          W_1 = \sum_{i=0}^{9} |F_i - G_i| * (x_{i+1} - x_i)

      When evaluated against scipy.stats.wasserstein_distance, this formula matches identically.

    Parameters
    ----------
    y_true : Union[np.ndarray, pd.DataFrame, list]
        Ground truth cumulative percentages [0, 100], shape (N, 11) or (11,).
    y_pred : Union[np.ndarray, pd.DataFrame, list]
        Predicted cumulative percentages [0, 100], shape (N, 11) or (11,).
    method : str, default='step'
        Integration method:
          - 'step': Exact discrete empirical CDF distance (matches scipy.stats.wasserstein_distance).
          - 'trapezoid': Continuous piecewise-linear trapezoidal rule between sieve coordinates.
    normalize_by_range : bool, default=False
        If True, divides the integral by TOTAL_LOG_RANGE (5.0 decades) so the score
        represents mean absolute error across the continuous logarithmic domain (in % mass).
        If False, returns the raw integral in units of [% * decades].
    return_mean : bool, default=True
        If True, returns the scalar mean across all samples in the batch.
        If False, returns a 1D numpy array of sample-level scores.

    Returns
    -------
    Union[float, np.ndarray]
        Scalar metric score (if return_mean=True) or 1D array of scores (if return_mean=False).
    """
    yt = validate_predictions(y_true, name="y_true", check_monotonic=True, check_endpoint=True)
    yp = validate_predictions(y_pred, name="y_pred", check_monotonic=False, check_endpoint=False)

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true shape {yt.shape} != y_pred shape {yp.shape}.")

    # Absolute difference in cumulative curves at the 11 support points (N, 11)
    abs_diff = np.abs(yt - yp)

    if method == "step":
        # On each interval [x_i, x_{i+1}), the cumulative step value is abs_diff[:, i].
        # At x >= x_10, both cumulative distributions equal 100%, so difference is zero.
        # Total integral is sum_{i=0}^{9} abs_diff[:, i] * delta_x[i]
        sample_scores = np.sum(abs_diff[:, :-1] * LOG_INTERVALS, axis=1)
    elif method == "trapezoid":
        # Continuous piecewise-linear trapezoidal integration
        # 0.5 * sum_{i=0}^{9} (abs_diff[:, i] + abs_diff[:, i+1]) * delta_x[i]
        sample_scores = 0.5 * np.sum((abs_diff[:, :-1] + abs_diff[:, 1:]) * LOG_INTERVALS, axis=1)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'step' or 'trapezoid'.")

    if normalize_by_range:
        sample_scores = sample_scores / TOTAL_LOG_RANGE

    if return_mean:
        return float(np.mean(sample_scores))
    return sample_scores


def competition_metric(
    y_true: Union[np.ndarray, pd.DataFrame, list],
    y_pred: Union[np.ndarray, pd.DataFrame, list],
    return_mean: bool = True
) -> Union[float, np.ndarray]:
    """
    Primary competition evaluation entry point.
    Computes the exact log-weighted Earth Mover's Distance / Wasserstein-1.
    """
    return log_weighted_emd(
        y_true=y_true,
        y_pred=y_pred,
        method="step",
        normalize_by_range=False,
        return_mean=return_mean
    )


def verify_against_scipy(y_true_1d: np.ndarray, y_pred_1d: np.ndarray) -> Tuple[float, float, float]:
    """
    Direct comparison between log_weighted_emd and scipy.stats.wasserstein_distance.

    Parameters
    ----------
    y_true_1d : np.ndarray
        Single sample 1D cumulative percentages (length 11).
    y_pred_1d : np.ndarray
        Single sample 1D cumulative percentages (length 11).

    Returns
    -------
    Tuple[float, float, float]
        (our_metric_normalized_to_1, scipy_wasserstein, absolute_discrepancy)
    """
    # Mass fractions summing to 1
    u_true = np.diff(y_true_1d, prepend=0.0) / 100.0
    u_pred = np.diff(y_pred_1d, prepend=0.0) / 100.0

    # scipy on 1D logarithmic coordinates
    scipy_val = scipy.stats.wasserstein_distance(LOG_SUPPORT_POINTS, LOG_SUPPORT_POINTS, u_true, u_pred)

    # Our step calculation with probability mass normalized to 1 (divide by 100)
    our_val = log_weighted_emd(y_true_1d, y_pred_1d, method="step", return_mean=True) / 100.0

    diff = abs(our_val - scipy_val)
    return our_val, scipy_val, diff
