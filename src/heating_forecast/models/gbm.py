"""
gbm.py — Optional Gradient Boosted Decision Tree (LightGBM / XGBoost) tabular
forecaster for district heating benchmarks.

Requires ``pip install -e ".[gbm]"``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


class TabularGBMForecaster:
    """Thin scikit-learn-compatible wrapper around LightGBM or XGBoost regressors."""

    def __init__(
        self,
        backend: str = "lightgbm",
        seed: int = 42,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        max_depth: int = 6,
    ) -> None:
        self.backend = backend
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.model_: Optional[Any] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TabularGBMForecaster":
        if self.backend == "lightgbm":
            from lightgbm import LGBMRegressor  # type: ignore[import-not-found]

            self.model_ = LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.seed,
                verbosity=-1,
            )
        elif self.backend == "xgboost":
            from xgboost import XGBRegressor  # type: ignore[import-not-found]

            self.model_ = XGBRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.seed,
                n_jobs=4,
            )
        else:
            raise ValueError(f"Unsupported backend {self.backend!r}. Use 'lightgbm' or 'xgboost'.")

        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("TabularGBMForecaster must be fitted before predict().")
        return np.maximum(0.0, np.asarray(self.model_.predict(X), dtype=float))
