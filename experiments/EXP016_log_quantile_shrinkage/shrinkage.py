"""
Bayesian Prior Shrinkage, Geological Boundary Enforcement,
and Optical Log-Shift Calibration for Soil Grain Size Distributions.
"""

from typing import List, Tuple, Optional
import numpy as np
from src.metric import SUPPORT_POINTS, LOG_SUPPORT_POINTS

try:
    from .transforms import (
        DEFAULT_PERCENTILES,
        cumulative_to_log_quantile,
        log_quantile_to_cumulative,
        project_valid_curve
    )
except ImportError:
    from transforms import (
        DEFAULT_PERCENTILES,
        cumulative_to_log_quantile,
        log_quantile_to_cumulative,
        project_valid_curve
    )


def classify_sample_coarseness(
    pred_curve: np.ndarray,
    coarse_d50_threshold_mm: float = 5.0
) -> str:
    """
    Classifies a soil curve as 'coarse' or 'sandy' based on median diameter D50.
    """
    log_d50 = np.interp(50.0, pred_curve, LOG_SUPPORT_POINTS)
    d50_mm = 10.0 ** log_d50
    return 'coarse' if d50_mm > coarse_d50_threshold_mm else 'sandy'


def apply_bayesian_shrinkage(
    Y_pred_cumulative: np.ndarray,
    Y_train_cumulative: np.ndarray,
    k_location: float = 0.65,
    k_shape: float = 1.0,
    percentiles: np.ndarray = DEFAULT_PERCENTILES,
    extrapolate_tails: bool = True
) -> np.ndarray:
    """
    Shrinks predicted curves toward their respective geotechnical group median in log-quantile space.
    
    Parameters
    ----------
    Y_pred_cumulative : np.ndarray
        Array of shape (N, 11) with predicted cumulative curves.
    Y_train_cumulative : np.ndarray
        Array of shape (M, 11) with training cumulative curves.
    k_location : float
        Shrinkage factor for D50 location (0.0 = keep prediction, 1.0 = full shrink to prior).
    k_shape : float
        Shrinkage factor for curve shape deviation (0.0 = keep prediction, 1.0 = full shrink to prior).
    """
    Y_pred_lq = cumulative_to_log_quantile(Y_pred_cumulative, percentiles)
    Y_train_lq = cumulative_to_log_quantile(Y_train_cumulative, percentiles)

    # Classify training samples into groups
    train_groups = [
        classify_sample_coarseness(Y_train_cumulative[i])
        for i in range(len(Y_train_cumulative))
    ]
    sandy_mask = np.array([g == 'sandy' for g in train_groups])
    coarse_mask = np.array([g == 'coarse' for g in train_groups])

    sandy_median_lq = (
        np.median(Y_train_lq[sandy_mask], axis=0)
        if sandy_mask.any() else np.median(Y_train_lq, axis=0)
    )
    coarse_median_lq = (
        np.median(Y_train_lq[coarse_mask], axis=0)
        if coarse_mask.any() else np.median(Y_train_lq, axis=0)
    )

    N = len(Y_pred_lq)
    Y_out_lq = Y_pred_lq.copy()

    for i in range(N):
        group = classify_sample_coarseness(Y_pred_cumulative[i])
        prior_lq = sandy_median_lq if group == 'sandy' else coarse_median_lq
        pred_lq = Y_pred_lq[i]

        pred_loc = float(np.median(pred_lq))
        prior_loc = float(np.median(prior_lq))

        pred_shape = pred_lq - pred_loc
        prior_shape = prior_lq - prior_loc

        # Shrink location and shape
        new_loc = (1.0 - k_location) * pred_loc + k_location * prior_loc
        new_shape = (1.0 - k_shape) * pred_shape + k_shape * prior_shape

        Y_out_lq[i] = new_loc + new_shape

    return log_quantile_to_cumulative(
        Y_out_lq,
        percentiles=percentiles,
        extrapolate_tails=extrapolate_tails
    )


def apply_log_shift(
    Y_pred_cumulative: np.ndarray,
    shift_sandy: float = 0.20,
    shift_coarse: float = 0.35,
    shift_fines_sandy: float = 0.65,
    shift_fines_coarse: float = 0.50,
    percentiles: np.ndarray = DEFAULT_PERCENTILES,
    extrapolate_tails: bool = True
) -> np.ndarray:
    """
    Shifts predicted diameters on the log10 axis to calibrate camera optical focus differences.
    """
    Y_pred_lq = cumulative_to_log_quantile(Y_pred_cumulative, percentiles)
    N = len(Y_pred_lq)
    Y_out_lq = Y_pred_lq.copy()

    for i in range(N):
        group = classify_sample_coarseness(Y_pred_cumulative[i])
        lq = Y_pred_lq[i].copy()

        if group == 'sandy':
            base_shift = shift_sandy
            fines_shift = shift_fines_sandy
        else:
            base_shift = shift_coarse
            fines_shift = shift_fines_coarse

        # Apply base shift across all percentiles
        lq = lq + base_shift

        # Apply additional fine-fraction shift to lower half
        median_val = float(np.median(lq))
        fine_mask = lq < median_val
        lq[fine_mask] += fines_shift

        Y_out_lq[i] = lq

    return log_quantile_to_cumulative(
        Y_out_lq,
        percentiles=percentiles,
        extrapolate_tails=extrapolate_tails
    )


def enforce_geological_bounds(
    Y_pred_cumulative: np.ndarray,
    sandy_max_stones_20mm: float = 0.5,
    sandy_max_stones_63mm: float = 0.0
) -> np.ndarray:
    """
    Enforces physically verified geological constraints:
    Fine borehole sands in the Hamburg geotechnical basin do not have gravel/cobbles > 20 mm.
    """
    Y_clean = Y_pred_cumulative.copy()
    for i in range(len(Y_clean)):
        group = classify_sample_coarseness(Y_clean[i])
        if group == 'sandy':
            # Support indices: 8 is 20mm, 9 is 63mm, 10 is 200mm
            # Max stones > 20mm => F(20mm) >= 100 - sandy_max_stones_20mm
            min_20mm = 100.0 - sandy_max_stones_20mm
            min_63mm = 100.0 - sandy_max_stones_63mm
            if Y_clean[i, 8] < min_20mm:
                Y_clean[i, 8] = min_20mm
            if Y_clean[i, 9] < min_63mm:
                Y_clean[i, 9] = min_63mm
            Y_clean[i] = project_valid_curve(Y_clean[i])

    return Y_clean
