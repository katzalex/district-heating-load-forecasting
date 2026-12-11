"""
metrics.py — Standard energy-forecasting point & probabilistic metrics.

Includes WAPE (preferred over MAPE when low summer/shoulder loads approach
zero), Skill Score over Seasonal Naive persistence, Pinball Loss, and Conformal
Prediction Interval coverage / width diagnostics.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), WAPE (%), sMAPE (%), and R² on raw target."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))

    denom_safe = np.maximum(np.abs(yt), 1e-6)
    mape_pct = float(np.mean(abs_err / denom_safe) * 100.0)
    wape_pct = float((np.sum(abs_err) / max(np.sum(np.abs(yt)), 1e-6)) * 100.0)
    smape_pct = float(
        np.mean(2.0 * abs_err / np.maximum(np.abs(yt) + np.abs(yp), 1e-6)) * 100.0
    )

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        "r2": r2,
        "mae_kwh": mae,
        "rmse_kwh": rmse,
        "mape_pct": mape_pct,
        "wape_pct": wape_pct,
        "smape_pct": smape_pct,
    }


def compute_skill_score(model_error: float, baseline_error: float) -> float:
    """
    Forecast Skill Score relative to a reference baseline (e.g. Seasonal Naive):
        SS = 1 - (model_error / baseline_error)
    ``SS > 0`` means improvement over baseline; ``SS == 1`` is a perfect forecast.
    """
    if baseline_error <= 1e-12:
        return 0.0
    return float(1.0 - (model_error / baseline_error))


def pinball_loss(y_true: np.ndarray, y_quantile: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss for quantile level ``q in (0, 1)``."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_quantile, dtype=float)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Evaluate empirical coverage, mean interval width, and average pinball loss."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    covered = (yt >= lo) & (yt <= hi)
    coverage = float(np.mean(covered))
    mean_width = float(np.mean(hi - lo))
    avg_pinball = 0.5 * (
        pinball_loss(yt, lo, alpha / 2.0) + pinball_loss(yt, hi, 1.0 - alpha / 2.0)
    )
    return {
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage": coverage,
        "mean_interval_width_kwh": mean_width,
        "avg_pinball_loss_kwh": avg_pinball,
    }
