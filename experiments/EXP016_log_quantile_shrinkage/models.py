"""
Model implementations operating directly in Log-Quantile target space:
- Partial Least Squares (PLS)
- K-Nearest Neighbors Median Regressor (KNN-Median)
- Ridge Regressor
- Hybrid Log-Quantile Ensemble
"""

from typing import Optional, Union, List
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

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


class LogQuantilePLS:
    """
    Partial Least Squares Regressor in Log-Quantile Space.
    Latent component decomposition avoids overfitting on small N=24 sample size.
    """
    def __init__(self, n_components: int = 3, percentiles: np.ndarray = DEFAULT_PERCENTILES, extrapolate_tails: bool = True):
        self.n_components = n_components
        self.percentiles = percentiles
        self.extrapolate_tails = extrapolate_tails
        self.scaler = StandardScaler()
        self.pls = PLSRegression(n_components=n_components, max_iter=1000)

    def fit(self, X: np.ndarray, Y: np.ndarray, is_log_quantile: bool = False):
        if not is_log_quantile:
            Y_lq = cumulative_to_log_quantile(Y, self.percentiles)
        else:
            Y_lq = Y
        X_scaled = self.scaler.fit_transform(X)
        self.pls.fit(X_scaled, Y_lq)
        return self

    def predict_lq(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.pls.predict(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_lq = self.predict_lq(X)
        return log_quantile_to_cumulative(
            pred_lq,
            percentiles=self.percentiles,
            extrapolate_tails=self.extrapolate_tails
        )


class LogQuantileKNNMedian:
    """
    K-Nearest Neighbors returning the median of the neighbor curves in log-quantile space.
    Optimal for L1 Earth Mover's Distance.
    """
    def __init__(self, k: int = 3, percentiles: np.ndarray = DEFAULT_PERCENTILES, extrapolate_tails: bool = True):
        self.k = k
        self.percentiles = percentiles
        self.extrapolate_tails = extrapolate_tails
        self.scaler = StandardScaler()
        self.X_train_scaled = None
        self.Y_train_lq = None

    def fit(self, X: np.ndarray, Y: np.ndarray, is_log_quantile: bool = False):
        if not is_log_quantile:
            self.Y_train_lq = cumulative_to_log_quantile(Y, self.percentiles)
        else:
            self.Y_train_lq = Y
        self.X_train_scaled = self.scaler.fit_transform(X)
        return self

    def predict_lq(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        N = len(X_scaled)
        P = self.Y_train_lq.shape[1]
        out = np.zeros((N, P), dtype=np.float64)

        for i in range(N):
            dists = np.sum((self.X_train_scaled - X_scaled[i]) ** 2, axis=1)
            nn_idx = np.argsort(dists)[:min(self.k, len(self.X_train_scaled))]
            out[i] = np.median(self.Y_train_lq[nn_idx], axis=0)

        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_lq = self.predict_lq(X)
        return log_quantile_to_cumulative(
            pred_lq,
            percentiles=self.percentiles,
            extrapolate_tails=self.extrapolate_tails
        )


class LogQuantileRidge:
    """Ridge regression in Log-Quantile space."""
    def __init__(self, alpha: float = 1.0, percentiles: np.ndarray = DEFAULT_PERCENTILES, extrapolate_tails: bool = True):
        self.alpha = alpha
        self.percentiles = percentiles
        self.extrapolate_tails = extrapolate_tails
        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, Y: np.ndarray, is_log_quantile: bool = False):
        if not is_log_quantile:
            Y_lq = cumulative_to_log_quantile(Y, self.percentiles)
        else:
            Y_lq = Y
        X_scaled = self.scaler.fit_transform(X)
        self.ridge.fit(X_scaled, Y_lq)
        return self

    def predict_lq(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.ridge.predict(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_lq = self.predict_lq(X)
        return log_quantile_to_cumulative(
            pred_lq,
            percentiles=self.percentiles,
            extrapolate_tails=self.extrapolate_tails
        )
