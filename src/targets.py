"""
Target Representation and Engineering for Soil Grain Size Distribution.

Implements bidirectional conversion, mathematical validation, and projections between:
1. Cumulative Percentage Passing Curves (F_1 <= F_2 <= ... <= F_11 = 100.0)
2. Incremental Mass Fraction Bins (b_i >= 0, sum(b_i) = 100.0)
3. Compositional Transforms (ALR, CLR) and Softmax Logits for constrained regression.
"""

from typing import Union, Tuple, Optional
import numpy as np
import pandas as pd


COLUMN_NAMES = [
    '0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200'
]
NUM_POINTS = len(COLUMN_NAMES)  # 11


def _to_2d_numpy(y: Union[np.ndarray, pd.DataFrame, list]) -> Tuple[np.ndarray, bool]:
    """Converts 1D/2D array or DataFrame to (N, 11) float64 numpy array and tracks if original was 1D."""
    if isinstance(y, pd.DataFrame):
        matching_cols = [c for c in COLUMN_NAMES if c in y.columns]
        if len(matching_cols) == NUM_POINTS:
            arr = y[COLUMN_NAMES].values.astype(np.float64)
        else:
            arr = y.values.astype(np.float64)
    else:
        arr = np.asarray(y, dtype=np.float64)

    is_1d = (arr.ndim == 1)
    if is_1d:
        arr = arr.reshape(1, -1)

    if arr.ndim != 2 or arr.shape[1] != NUM_POINTS:
        raise ValueError(
            f"Expected array of shape (N, {NUM_POINTS}) or ({NUM_POINTS},), got shape {arr.shape}."
        )

    return arr, is_1d


def validate_cumulative(
    cumulative: Union[np.ndarray, pd.DataFrame, list],
    tolerance: float = 1e-4,
    strict: bool = True
) -> np.ndarray:
    """
    Validates cumulative representation:
      1. All values in [0.0, 100.0]
      2. Monotonically non-decreasing: F_1 <= F_2 <= ... <= F_11
      3. Final endpoint: F_11 == 100.0

    Parameters
    ----------
    cumulative : Union[np.ndarray, pd.DataFrame, list]
        Array of cumulative percentages.
    tolerance : float
        Numerical float tolerance.
    strict : bool
        If True, raises ValueError on violation. If False, returns boolean validity mask.

    Returns
    -------
    np.ndarray
        Validated (N, 11) array if strict=True.
    """
    arr, _ = _to_2d_numpy(cumulative)

    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Cumulative array contains NaN or infinite values.")

    # Range check
    if np.any(arr < -tolerance) or np.any(arr > 100.0 + tolerance):
        min_val, max_val = arr.min(), arr.max()
        raise ValueError(
            f"Cumulative values must be within [0.0, 100.0]. Found min={min_val:.4f}, max={max_val:.4f}."
        )

    # Monotonicity check
    diffs = np.diff(arr, axis=1)
    is_monotonic = not np.any(diffs < -tolerance)
    if not is_monotonic and strict:
        invalid_rows = np.where(np.any(diffs < -tolerance, axis=1))[0]
        raise ValueError(
            f"Cumulative curves must be monotonically non-decreasing (F_1 <= F_2 <= ... <= F_11). "
            f"Violated at sample row indices: {invalid_rows.tolist()}."
        )

    # Endpoint check
    last_col = arr[:, -1]
    is_valid_end = not np.any(np.abs(last_col - 100.0) > tolerance)
    if not is_valid_end and strict:
        invalid_rows = np.where(np.abs(last_col - 100.0) > tolerance)[0]
        raise ValueError(
            f"Final cumulative value (200 mm) must equal 100.0. "
            f"Violated at sample row indices: {invalid_rows.tolist()}."
        )

    return arr


def validate_bins(
    bins: Union[np.ndarray, pd.DataFrame, list],
    tolerance: float = 1e-4,
    strict: bool = True
) -> np.ndarray:
    """
    Validates bin representation:
      1. All bins >= 0.0
      2. sum(bins) == 100.0 per sample

    Parameters
    ----------
    bins : Union[np.ndarray, pd.DataFrame, list]
        Array of incremental mass percentages.
    tolerance : float
        Numerical float tolerance.
    strict : bool
        If True, raises ValueError on violation.

    Returns
    -------
    np.ndarray
        Validated (N, 11) array.
    """
    arr, _ = _to_2d_numpy(bins)

    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Bins array contains NaN or infinite values.")

    if np.any(arr < -tolerance):
        invalid_rows = np.where(np.any(arr < -tolerance, axis=1))[0]
        min_val = arr.min()
        raise ValueError(
            f"All mass fraction bins must be >= 0.0. Found min={min_val:.4f} "
            f"at row indices: {invalid_rows.tolist()}."
        )

    row_sums = np.sum(arr, axis=1)
    if np.any(np.abs(row_sums - 100.0) > tolerance):
        invalid_rows = np.where(np.abs(row_sums - 100.0) > tolerance)[0]
        worst_err = np.max(np.abs(row_sums - 100.0))
        raise ValueError(
            f"Sum of bins per sample must equal 100.0 (sum(bins) == 100). "
            f"Worst discrepancy = {worst_err:.4f} at row indices: {invalid_rows.tolist()}."
        )

    return arr


def cumulative_to_bins(
    cumulative: Union[np.ndarray, pd.DataFrame, list],
    validate: bool = True,
    tolerance: float = 1e-5
) -> np.ndarray:
    """
    Converts cumulative percentages F into incremental mass fraction bins b:
      b_1 = F_1
      b_i = F_i - F_{i-1} for i = 2 ... 11

    Properties:
      - all b_i >= 0
      - sum(b_i) = F_11 = 100.0
    """
    arr, is_1d = _to_2d_numpy(cumulative)

    if validate:
        validate_cumulative(arr, tolerance=tolerance)

    # Compute incremental differences: b_1 = F_1, b_i = F_i - F_{i-1}
    bins = np.diff(arr, prepend=0.0, axis=1)

    # Clean slight numerical float imprecision
    bins = np.clip(bins, 0.0, None)
    row_sums = np.sum(bins, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    bins = (bins / row_sums) * 100.0

    if is_1d:
        return bins[0]
    return bins


def bins_to_cumulative(
    bins: Union[np.ndarray, pd.DataFrame, list],
    normalize: bool = False,
    validate: bool = False,
    tolerance: float = 1e-5
) -> np.ndarray:
    """
    Converts mass fraction bins b into cumulative percentage curve F:
      F_i = sum_{k=1}^i b_k

    Properties:
      - F_1 <= F_2 <= ... <= F_11
      - F_11 = 100.0
    """
    arr, is_1d = _to_2d_numpy(bins)

    if validate:
        validate_bins(arr, tolerance=tolerance)

    if normalize:
        arr = np.clip(arr, 0.0, None)
        row_sums = np.sum(arr, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        arr = (arr / row_sums) * 100.0

    cum = np.cumsum(arr, axis=1)

    # Enforce exact 100.0 endpoint
    cum[:, -1] = 100.0
    cum = np.clip(cum, 0.0, 100.0)

    if is_1d:
        return cum[0]
    return cum


def project_to_simplex(
    raw_predictions: Union[np.ndarray, pd.DataFrame, list],
    method: str = "softmax_scale"
) -> np.ndarray:
    """
    Projects arbitrary unconstrained real-valued outputs into valid bin fractions:
    satisfying b_i >= 0 and sum(b_i) = 100.0.

    Methods:
      - 'softmax_scale': Computes softmax(z) * 100.0 (smooth, strictly positive, no divide by zero).
      - 'relu_normalize': Computes relu(z), then normalizes to sum to 100.0.
    """
    arr, is_1d = _to_2d_numpy(raw_predictions)

    if method == "softmax_scale":
        # Numerical stability via subtracting max
        z = arr - np.max(arr, axis=1, keepdims=True)
        exp_z = np.exp(z)
        bins = (exp_z / np.sum(exp_z, axis=1, keepdims=True)) * 100.0
    elif method == "relu_normalize":
        clipped = np.maximum(arr, 0.0)
        sums = np.sum(clipped, axis=1, keepdims=True)
        # Fallback to uniform if sum is zero
        zero_mask = (sums.squeeze(-1) == 0.0)
        if np.any(zero_mask):
            clipped[zero_mask] = 100.0 / NUM_POINTS
            sums = np.sum(clipped, axis=1, keepdims=True)
        bins = (clipped / sums) * 100.0
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'softmax_scale' or 'relu_normalize'.")

    if is_1d:
        return bins[0]
    return bins


def enforce_cumulative_monotonicity(
    raw_cumulative: Union[np.ndarray, pd.DataFrame, list]
) -> np.ndarray:
    """
    Post-processes unconstrained cumulative predictions to strictly enforce:
      1. Values in [0, 100]
      2. Monotonicity: F_{i} <= F_{i+1} via cumulative maximum
      3. Endpoint: F_11 = 100.0
    """
    arr, is_1d = _to_2d_numpy(raw_cumulative)
    arr = np.clip(arr, 0.0, 100.0)

    # Monotonicity via cumulative maximum along axis 1
    monotonic = np.maximum.accumulate(arr, axis=1)

    # Pin final column to exactly 100.0
    monotonic[:, -1] = 100.0

    if is_1d:
        return monotonic[0]
    return monotonic


# Compositional Data Analysis (CoDa) Transforms
def bins_to_alr(bins: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Additive Log-Ratio (ALR) transform from 11-part simplex to R^10.
    alr_i = log((b_i + eps) / (b_11 + eps)) for i = 1 ... 10.
    """
    arr, is_1d = _to_2d_numpy(bins)
    p = np.clip(arr, 0.0, None) + eps
    ref = p[:, -1:]
    alr = np.log(p[:, :-1] / ref)
    if is_1d:
        return alr[0]
    return alr


def alr_to_bins(alr: np.ndarray) -> np.ndarray:
    """
    Inverse Additive Log-Ratio (ALR) transform from R^10 to 11-part simplex summing to 100.0.
    """
    arr = np.asarray(alr, dtype=np.float64)
    is_1d = (arr.ndim == 1)
    if is_1d:
        arr = arr.reshape(1, -1)

    # Append 0 for the reference 11th component
    zeros = np.zeros((arr.shape[0], 1), dtype=np.float64)
    augmented = np.hstack([arr, zeros])

    # Softmax to simplex
    z = augmented - np.max(augmented, axis=1, keepdims=True)
    exp_z = np.exp(z)
    bins = (exp_z / np.sum(exp_z, axis=1, keepdims=True)) * 100.0

    if is_1d:
        return bins[0]
    return bins


def bins_to_clr(bins: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Centered Log-Ratio (CLR) transform from 11-part simplex to R^11 on hyperplane sum(clr) = 0.
    clr_i = log(b_i + eps) - mean(log(b + eps)).
    """
    arr, is_1d = _to_2d_numpy(bins)
    p = np.clip(arr, 0.0, None) + eps
    log_p = np.log(p)
    geom_mean = np.mean(log_p, axis=1, keepdims=True)
    clr = log_p - geom_mean
    if is_1d:
        return clr[0]
    return clr


def clr_to_bins(clr: np.ndarray) -> np.ndarray:
    """
    Inverse Centered Log-Ratio (CLR) transform from R^11 to 11-part simplex summing to 100.0.
    """
    arr = np.asarray(clr, dtype=np.float64)
    is_1d = (arr.ndim == 1)
    if is_1d:
        arr = arr.reshape(1, -1)

    z = arr - np.max(arr, axis=1, keepdims=True)
    exp_z = np.exp(z)
    bins = (exp_z / np.sum(exp_z, axis=1, keepdims=True)) * 100.0
    if is_1d:
        return bins[0]
    return bins
