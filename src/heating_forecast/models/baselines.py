"""
baselines.py — Essential energy-forecasting baselines, Physics-Informed Ridge
Regression, and distribution-free Split Conformal Prediction intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from ..features import CausalStandardScaler


@dataclass
class LagBaselineForecaster:
    """
    Persistence / Seasonal-Naive baseline reading a strictly lagged load column
    (e.g., ``load_lag_1h``, ``load_lag_24h``, or ``load_lag_168h``).
    """

    lag_column: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LagBaselineForecaster":
        if self.lag_column not in X.columns:
            raise KeyError(f"Lag column {self.lag_column!r} not found in feature matrix.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.lag_column].to_numpy(dtype=float)


class PhysicsRidgeForecaster:
    """
    Physics-informed L2-regularized linear model (closed-form Ridge) operating
    on causal heating-degree-hours, RC thermal-mass effective temperature,
    cyclical calendar interactions, and operational lags.

    Fits ``CausalStandardScaler`` strictly inside ``fit()`` (zero test leakage)
    and optionally winsorizes extreme training-only meter spikes without ever
    altering validation/test evaluation targets.
    """

    def __init__(self, alpha: float = 10.0, clip_train_sigma: Optional[float] = 4.5) -> None:
        self.alpha = float(alpha)
        self.clip_train_sigma = clip_train_sigma
        self.scaler = CausalStandardScaler()
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "PhysicsRidgeForecaster":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).copy()

        # Optional conservative spike clipping on TRAINING targets only
        if self.clip_train_sigma is not None and len(y_arr) > 10:
            med = float(np.median(y_arr))
            mad = float(np.median(np.abs(y_arr - med)))
            robust_std = max(1.4826 * mad, 1e-6)
            hi = med + self.clip_train_sigma * robust_std
            lo = max(0.0, med - self.clip_train_sigma * robust_std)
            y_arr = np.clip(y_arr, lo, hi)

        X_scaled = self.scaler.fit_transform(X_arr)
        y_mean = float(np.mean(y_arr))
        y_centered = y_arr - y_mean

        # Solve (X^T X + alpha * I) w = X^T y_centered
        n_features = X_scaled.shape[1]
        gram = X_scaled.T @ X_scaled + self.alpha * np.eye(n_features, dtype=float)
        rhs = X_scaled.T @ y_centered
        self.coef_ = np.linalg.solve(gram, rhs)
        self.intercept_ = y_mean
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("PhysicsRidgeForecaster must be fitted before predict().")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=float))
        preds = X_scaled @ self.coef_ + self.intercept_
        return np.maximum(0.0, preds)


class SplitConformalWrapper:
    """
    Distribution-free Split Conformal Prediction wrapper for time-series point
    forecasters. Reserves the strictly chronological tail of the training fold
    as a calibration set to produce finite-sample calibrated ``(1 - alpha)``
    prediction intervals ``[lower, upper]`` needed for district heating reserve
    and thermal-storage dispatch.
    """

    def __init__(
        self,
        base_model: Any,
        *,
        alpha: float = 0.10,
        calib_fraction: float = 0.15,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        if not (0.05 <= calib_fraction <= 0.40):
            raise ValueError("calib_fraction must be in [0.05, 0.40].")
        self.base_model = base_model
        self.alpha = float(alpha)
        self.calib_fraction = float(calib_fraction)
        self.q_hat_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SplitConformalWrapper":
        n = len(X)
        n_cal = max(20, int(round(n * self.calib_fraction)))
        split = n - n_cal
        if split < 20:
            raise ValueError(f"Training split too small ({n}) for conformal calibration.")

        X_fit, y_fit = X.iloc[:split], y.iloc[:split]
        X_cal, y_cal = X.iloc[split:], y.iloc[split:]

        self.base_model.fit(X_fit, y_fit)
        cal_preds = self.base_model.predict(X_cal)
        residuals = np.abs(y_cal.to_numpy(dtype=float) - cal_preds)

        # Finite-sample conformal quantile: ceil((n_cal + 1)(1 - alpha)) / n_cal
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - self.alpha)) / n_cal)
        self.q_hat_ = float(np.quantile(residuals, q_level, method="higher"))
        return self

    def predict_interval(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        point = self.base_model.predict(X)
        lower = np.maximum(0.0, point - self.q_hat_)
        upper = point + self.q_hat_
        return point, lower, upper
