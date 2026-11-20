"""
Target transformations between Cumulative Distribution Function (CDF)
and Log-Quantile space for Soil Grain Size Distributions.
"""

from typing import Union, Tuple, Optional
import numpy as np
from src.metric import SUPPORT_POINTS, LOG_SUPPORT_POINTS

# Standard 19 percentiles from 5% to 95%
DEFAULT_PERCENTILES = np.linspace(5, 95, 19)


def cumulative_to_log_quantile(
    F: np.ndarray,
    percentiles: np.ndarray = DEFAULT_PERCENTILES
) -> np.ndarray:
    """
    Converts cumulative mass curve F at the 11 official sieve supports
    to log10(diameter) at fixed percentiles.
    
    Parameters
    ----------
    F : np.ndarray
        Array of shape (11,) or (N, 11) with cumulative passing percentages.
    percentiles : np.ndarray
        1D array of percentiles (e.g. 5 to 95).
        
    Returns
    -------
    np.ndarray
        Array of shape (len(percentiles),) or (N, len(percentiles)).
    """
    squeeze_output = False
    if F.ndim == 1:
        F = F[np.newaxis, :]
        squeeze_output = True

    N = len(F)
    P = len(percentiles)
    log_q = np.zeros((N, P), dtype=np.float64)

    for i in range(N):
        # Ensure monotonic non-decreasing for interpolation
        f_safe = np.maximum.accumulate(np.clip(F[i], 0.0, 100.0))
        f_safe[-1] = 100.0
        
        # Interpolate log10-diameters at desired percentiles
        log_q[i] = np.interp(percentiles, f_safe, LOG_SUPPORT_POINTS)

    if squeeze_output:
        return log_q.squeeze(axis=0)
    return log_q


def log_quantile_to_cumulative(
    log_q: np.ndarray,
    percentiles: np.ndarray = DEFAULT_PERCENTILES,
    extrapolate_tails: bool = True
) -> np.ndarray:
    """
    Converts log-quantile predictions back to cumulative % at the 11 official sieve supports.
    
    Parameters
    ----------
    log_q : np.ndarray
        Array of shape (len(percentiles),) or (N, len(percentiles)) containing log10(diameters).
    percentiles : np.ndarray
        1D array of percentiles used for log_q.
    extrapolate_tails : bool
        If True, smoothly extrapolates tails down to 0% and up to 100% to avoid artificial 5% flats.
        
    Returns
    -------
    np.ndarray
        Array of shape (11,) or (N, 11) with valid cumulative passing percentages.
    """
    squeeze_output = False
    if log_q.ndim == 1:
        log_q = log_q[np.newaxis, :]
        squeeze_output = True

    N = len(log_q)
    F_pred = np.zeros((N, len(LOG_SUPPORT_POINTS)), dtype=np.float64)

    for i in range(N):
        lq = np.sort(log_q[i])
        
        if extrapolate_tails and len(lq) >= 2:
            # Bottom tail: slope between lowest two percentiles
            s_bot = (lq[1] - lq[0]) / (percentiles[1] - percentiles[0] + 1e-8)
            lq_0 = lq[0] - percentiles[0] * s_bot
            
            # Top tail: slope between highest two percentiles
            s_top = (lq[-1] - lq[-2]) / (percentiles[-1] - percentiles[-2] + 1e-8)
            lq_100 = lq[-1] + (100.0 - percentiles[-1]) * s_top
            
            ext_lq = np.concatenate([[lq_0], lq, [lq_100]])
            ext_p = np.concatenate([[0.0], percentiles, [100.0]])
            F_raw = np.interp(LOG_SUPPORT_POINTS, ext_lq, ext_p)
        else:
            F_raw = np.interp(LOG_SUPPORT_POINTS, lq, percentiles)

        F_pred[i] = project_valid_curve(F_raw)

    if squeeze_output:
        return F_pred.squeeze(axis=0)
    return F_pred


def project_valid_curve(pred: np.ndarray) -> np.ndarray:
    """
    Projects arbitrary 1D predictions onto the valid competition cumulative curve manifold:
    - Clip to [0, 100]
    - Enforce non-decreasing monotonicity
    - Enforce exactly 100.0 at the final sieve (200 mm)
    """
    curve = np.clip(pred, 0.0, 100.0)
    curve = np.maximum.accumulate(curve)
    curve[-1] = 100.0
    return curve
