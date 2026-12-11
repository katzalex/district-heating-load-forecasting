"""
features.py — Strictly causal, segment-aware feature engineering for district
heating load forecasting.

Methodological guarantees:
  1. **Zero future leakage:** No centered moving averages (``center=True`` is
     banned). Every rolling/EWMA/lag feature at time ``t`` depends exclusively
     on observations at ``<= t - horizon`` (past-observed telemetry) plus
     known calendar / weather forecast covariates for ``t``.
  2. **Raw target evaluation:** Target ``heat_load_kwh`` is NEVER smoothed.
  3. **Segment-aware lags:** Filtering to heating seasons (Oct–Apr) introduces
     a 5-month discontinuity; all shifts and rolling windows are computed *per
     contiguous hourly segment* so April 30 is never stitched onto October 1.
  4. **Cyclical calendar encodings:** ``sin``/``cos`` projections for hour of
     day, day of week, and day of year (eliminating 23:00 -> 00:00 jumps).
  5. **Train-only scaling:** ``CausalStandardScaler`` fits mean/std strictly on
     the training fold without peeking at validation or test observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .synthetic import add_nwp_forecast_error

DEFAULT_HEATING_MONTHS = (10, 11, 12, 1, 2, 3, 4)


def filter_heating_season(
    df: pd.DataFrame,
    heating_months: Sequence[int] = DEFAULT_HEATING_MONTHS,
) -> pd.DataFrame:
    """Filter hourly DataFrame to the German heating season (default Oct–Apr)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input DataFrame must have a DatetimeIndex.")
    return df[df.index.month.isin(heating_months)].copy()


def assign_contiguous_segments(
    index: pd.DatetimeIndex,
    max_gap_hours: float = 1.0,
) -> pd.Series:
    """
    Assign an integer segment ID that increments whenever consecutive timestamps
    differ by more than ``max_gap_hours`` (e.g., the 5-month summer gap between
    April 30 and October 1).
    """
    diffs = index.to_series().diff().dt.total_seconds().div(3600.0)
    breaks = (diffs > max_gap_hours).fillna(False).cumsum().astype(int)
    breaks.name = "segment_id"
    return breaks


def causal_hampel_clip_train_only(
    series: pd.Series,
    window: int = 24,
    n_sigmas: float = 4.0,
) -> pd.Series:
    """
    Strictly causal (trailing-only) Hampel filter for optional denoising of
    *training input lags* only — never applied to evaluation targets, and uses
    a conservative 4σ threshold so real winter cold snaps are preserved.
    """
    rolling_med = series.rolling(window=window, min_periods=3, center=False).median()
    mad = (series - rolling_med).abs().rolling(window=window, min_periods=3, center=False).median()
    scale = (1.4826 * mad).replace(0.0, np.nan)
    is_spike = (series - rolling_med).abs() > (n_sigmas * scale)
    cleaned = series.copy()
    cleaned[is_spike.fillna(False)] = rolling_med[is_spike.fillna(False)]
    return cleaned


def build_causal_features(
    df: pd.DataFrame,
    *,
    horizon: int = 1,
    base_temperature_c: float = 15.0,
    thermal_inertia_hours: float = 18.0,
    weather_noise_std_c: float = 0.0,
    noise_seed: int = 123,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Build a strictly causal feature matrix ``X``, **raw unsmoothed** target
    ``y`` (``heat_load_kwh`` at time ``t``), and ``segment_id`` series for a
    given forecast lead time ``horizon`` (in hours, e.g. 1 or 24).

    Covariate discipline:
      - **Known future calendar covariates (at target time ``t``):** cyclical
        ``hour``, ``weekday``, ``dayofyear``, ``is_weekend``, ``is_holiday``.
      - **Weather forecast covariates (at target time ``t``):** outdoor
        temperature (optionally perturbed with AR(1) NWP error), heating degree
        hours ``max(0, 15 - T)``, causal RC thermal inertia ``T_eff``, humidity,
        solar proxy, wind, and temperature × diurnal interactions.
      - **Past-observed operational telemetry (strictly lagged by ``>= horizon``
        within each contiguous segment):** heat load lags (``h``, ``h+1``,
        ``h+2``, ``24h``, ``48h``, ``168h``), causal 24h rolling load mean/std
        ending at ``t - h``, and hydronic lags (``flow_m3h``, ``supply_temp_c``,
        ``return_temp_c``, ``delta_t_c`` at ``t - h``).
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be >= 1 hour.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex.")

    work = df.sort_index().copy()
    segments = assign_contiguous_segments(work.index)
    work["segment_id"] = segments

    # Weather available for target hour t (oracle if noise_std == 0, else noisy NWP)
    t_forecast = add_nwp_forecast_error(
        work["temperature_c"],
        noise_std_c=weather_noise_std_c,
        horizon_hours=horizon,
        seed=noise_seed,
    )

    feats = pd.DataFrame(index=work.index)

    # 1. Known future cyclical calendar features (at target time t)
    hour = work.index.hour.to_numpy(dtype=float)
    dow = work.index.weekday.to_numpy(dtype=float)
    doy = work.index.dayofyear.to_numpy(dtype=float)

    feats["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feats["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    feats["is_weekend"] = (dow >= 5).astype(float)
    feats["is_holiday"] = work["is_holiday"].astype(float)

    # 2. Weather forecast & physics features (strictly causal per segment)
    feats["temp_forecast_c"] = t_forecast
    feats["hdh_forecast"] = np.maximum(0.0, base_temperature_c - t_forecast)
    feats["hdh_sq"] = feats["hdh_forecast"] ** 2
    feats["humidity_pct"] = work["humidity_pct"].astype(float)
    feats["solar_wm2"] = work["solar_wm2"].astype(float)
    feats["wind_ms"] = work["wind_ms"].astype(float)

    # Causal EWMA effective temperature per segment (never bridges summer gap!)
    alpha_rc = 1.0 - np.exp(-1.0 / max(thermal_inertia_hours, 1e-3))
    t_eff_parts = []
    for _, seg_idx in work.groupby("segment_id").groups.items():
        seg_t = t_forecast.loc[seg_idx]
        t_eff_parts.append(seg_t.ewm(alpha=alpha_rc, adjust=False).mean())
    t_eff_causal = pd.concat(t_eff_parts).reindex(work.index)
    feats["temp_eff_rc_c"] = t_eff_causal
    feats["hdh_eff_rc"] = np.maximum(0.0, base_temperature_c - t_eff_causal)

    # Physics interactions: heating degree-hours modulated by diurnal & workday schedule
    feats["hdh_x_hour_sin"] = feats["hdh_eff_rc"] * feats["hour_sin"]
    feats["hdh_x_hour_cos"] = feats["hdh_eff_rc"] * feats["hour_cos"]
    feats["hdh_x_weekend"] = feats["hdh_eff_rc"] * feats["is_weekend"]
    feats["hdh_x_wind"] = feats["hdh_eff_rc"] * np.maximum(0.0, feats["wind_ms"] - 3.0)

    # 3. Past-observed operational telemetry (strictly lagged >= horizon per segment)
    load_lags = sorted({horizon, horizon + 1, horizon + 2, max(horizon, 24), max(horizon, 48), max(horizon, 168)})
    grp = work.groupby("segment_id", sort=False)

    for lag in load_lags:
        feats[f"load_lag_{lag}h"] = grp["heat_load_kwh"].shift(lag)

    # Causal trailing 24h rolling statistics ending strictly at t - horizon
    shifted_load = grp["heat_load_kwh"].shift(horizon)
    feats[f"load_roll24_mean_lag_{horizon}h"] = (
        shifted_load.groupby(work["segment_id"], sort=False)
        .transform(lambda s: s.rolling(24, min_periods=12, center=False).mean())
    )
    feats[f"load_roll24_std_lag_{horizon}h"] = (
        shifted_load.groupby(work["segment_id"], sort=False)
        .transform(lambda s: s.rolling(24, min_periods=12, center=False).std())
    )

    # Hydronic operational lags available at forecast issue time (t - horizon)
    for col in ("flow_m3h", "supply_temp_c", "return_temp_c", "delta_t_c"):
        feats[f"{col}_lag_{horizon}h"] = grp[col].shift(horizon)

    # Raw, unsmoothed ground-truth target
    y_raw = work["heat_load_kwh"].astype(float).copy()

    valid_mask = feats.notna().all(axis=1) & y_raw.notna()
    return (
        feats.loc[valid_mask].copy(),
        y_raw.loc[valid_mask].copy(),
        segments.loc[valid_mask].copy(),
    )


@dataclass
class CausalStandardScaler:
    """Zero-dependency z-score scaler fit strictly on the training split."""

    mean_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "CausalStandardScaler":
        arr = np.asarray(X, dtype=float)
        self.mean_ = arr.mean(axis=0)
        std = arr.std(axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("CausalStandardScaler must be fitted before transform().")
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
