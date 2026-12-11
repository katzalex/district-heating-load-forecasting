import numpy as np
import pytest

from heating_forecast.features import build_causal_features, filter_heating_season
from heating_forecast.metrics import (
    compute_interval_metrics,
    compute_point_metrics,
    compute_skill_score,
)
from heating_forecast.models.baselines import (
    LagBaselineForecaster,
    PhysicsRidgeForecaster,
    SplitConformalWrapper,
)
from heating_forecast.synthetic import generate_synthetic_district_heating


def test_point_metrics_and_skill_score():
    yt = np.array([100.0, 200.0, 300.0, 400.0])
    yp = np.array([110.0, 190.0, 310.0, 390.0])
    pm = compute_point_metrics(yt, yp)
    assert pm["mae_kwh"] == pytest.approx(10.0)
    assert pm["rmse_kwh"] == pytest.approx(10.0)
    assert pm["wape_pct"] == pytest.approx(4.0)
    assert pm["r2"] > 0.99
    assert compute_skill_score(10.0, 40.0) == pytest.approx(0.75)


def test_physics_ridge_beats_seasonal_naive_and_conformal_is_calibrated():
    df = generate_synthetic_district_heating(
        start_date="2021-10-01 00:00:00",
        end_date="2022-04-30 23:00:00",
        seed=42,
    )
    df_heat = filter_heating_season(df)
    X, y, _ = build_causal_features(df_heat, horizon=24)

    split = int(len(X) * 0.80)
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_te, y_te = X.iloc[split:], y.iloc[split:]

    sn24 = LagBaselineForecaster("load_lag_24h").fit(X_tr, y_tr)
    sn_rmse = compute_point_metrics(y_te.to_numpy(), sn24.predict(X_te))["rmse_kwh"]

    conformal = SplitConformalWrapper(
        PhysicsRidgeForecaster(alpha=10.0), alpha=0.10, calib_fraction=0.15
    ).fit(X_tr, y_tr)
    point, lo, hi = conformal.predict_interval(X_te)

    pm = compute_point_metrics(y_te.to_numpy(), point)
    iv = compute_interval_metrics(y_te.to_numpy(), lo, hi, alpha=0.10)

    assert pm["rmse_kwh"] < sn_rmse * 0.5
    assert compute_skill_score(pm["rmse_kwh"], sn_rmse) > 0.5
    # Empirical 90% coverage should be well-calibrated near 0.90
    assert 0.80 <= iv["empirical_coverage"] <= 0.98
    assert (hi >= lo).all()
