"""
Causality and temporal-integrity regression tests for the forecasting pipeline.
"""

import numpy as np
import pandas as pd
import pytest

from heating_forecast.features import (
    CausalStandardScaler,
    assign_contiguous_segments,
    build_causal_features,
    filter_heating_season,
)
from heating_forecast.models.sequence import compute_tcn_receptive_field
from heating_forecast.splits import build_segment_safe_windows, generate_rolling_origin_folds
from heating_forecast.synthetic import generate_synthetic_district_heating


def test_causal_features_invariant_to_future_target_perturbation():
    """Perturbing heat_load_kwh after cutoff t0 MUST NOT alter any feature at t <= t0."""
    df = generate_synthetic_district_heating(
        start_date="2021-10-01 00:00:00",
        end_date="2021-12-31 23:00:00",
        seed=42,
    )
    cutoff = pd.Timestamp("2021-11-20 12:00:00")

    df_shocked = df.copy()
    future_mask = df_shocked.index > cutoff
    for col in ("heat_load_kwh", "flow_m3h", "supply_temp_c", "return_temp_c", "delta_t_c"):
        df_shocked.loc[future_mask, col] = 99999.0

    X_clean, y_clean, _ = build_causal_features(df, horizon=24)
    X_shock, y_shock, _ = build_causal_features(df_shocked, horizon=24)

    past = X_clean.index <= cutoff
    pd.testing.assert_frame_equal(X_clean.loc[past], X_shock.loc[past])
    pd.testing.assert_series_equal(y_clean.loc[past], y_shock.loc[past])


def test_train_only_scaler_ignores_test_distribution():
    """Extreme test-fold outliers must not shift scaler mean/std fit on train."""
    rng = np.random.default_rng(0)
    X_train = rng.normal(10.0, 2.0, size=(500, 4))
    X_test_normal = rng.normal(10.0, 2.0, size=(100, 4))
    X_test_extreme = X_test_normal * 1e6 + 1e7

    s1 = CausalStandardScaler().fit(X_train)
    s2 = CausalStandardScaler().fit(X_train)
    _ = s1.transform(X_test_normal)
    _ = s2.transform(X_test_extreme)

    np.testing.assert_array_equal(s1.mean_, s2.mean_)
    np.testing.assert_array_equal(s1.scale_, s2.scale_)


def test_segment_windowing_never_bridges_five_month_summer_gap():
    """Sliding windows over Oct–Apr 2021/22 + Oct–Apr 2022/23 must never cross Apr 30 -> Oct 1."""
    df_full = generate_synthetic_district_heating(
        start_date="2021-10-01 00:00:00",
        end_date="2023-04-30 23:00:00",
        seed=42,
    )
    df_heat = filter_heating_season(df_full, heating_months=[10, 11, 12, 1, 2, 3, 4])
    segs = assign_contiguous_segments(df_heat.index)
    assert segs.nunique() == 2

    X, y, valid_segs = build_causal_features(df_heat, horizon=24)
    X_seq, y_multi, end_idx = build_segment_safe_windows(
        X.to_numpy(), y.to_numpy(), valid_segs.to_numpy(), lookback=48, horizon=24
    )
    assert len(X_seq) > 0
    assert X_seq.shape[1:] == (48, X.shape[1])
    assert y_multi.shape[1] == 24

    # Verify every window's start..end timestamps span exactly (48 + 24 - 1) = 71 contiguous hours
    timestamps = X.index
    for e_i in end_idx:
        s_i = e_i - (48 + 24) + 1
        span_hours = (timestamps[e_i] - timestamps[s_i]).total_seconds() / 3600.0
        assert span_hours == 71.0


def test_rolling_origin_folds_strictly_chronological_with_gap():
    idx = pd.date_range("2022-01-01", periods=3000, freq="1h")
    folds = generate_rolling_origin_folds(
        idx, n_folds=4, min_train_size=1500, test_size=300, gap=24
    )
    assert len(folds) == 4
    for f in folds:
        delta_h = (f.test_start - f.train_end).total_seconds() / 3600.0
        assert delta_h >= 25.0  # gap=24 means at least 25 hourly steps between last train & first test


def test_tcn_receptive_field_formula():
    # Configured CausalTCN (k=3, dilations=[1,2,4,8]) covers 48h lookback cleanly: RF = 61
    rf_good = compute_tcn_receptive_field(kernel_size=3, dilations=[1, 2, 4, 8], nb_stacks=1)
    assert rf_good == 61
    assert rf_good >= 48

    # Verify receptive-field calculation for deeper dilation stacks
    rf_deep = compute_tcn_receptive_field(kernel_size=2, dilations=[2**i for i in range(1, 9)])
    assert rf_deep == 1021
