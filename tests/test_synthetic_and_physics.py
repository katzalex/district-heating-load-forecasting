import numpy as np
import pytest

from heating_forecast.synthetic import (
    WATER_VOLUMETRIC_HEAT_CAP_KWH_PER_M3_K,
    add_nwp_forecast_error,
    compute_thermal_inertia_temperature,
    generate_synthetic_district_heating,
)


def test_synthetic_generator_is_deterministic_and_physically_consistent():
    df1 = generate_synthetic_district_heating(
        start_date="2022-01-01 00:00:00",
        end_date="2022-01-31 23:00:00",
        seed=42,
    )
    df2 = generate_synthetic_district_heating(
        start_date="2022-01-01 00:00:00",
        end_date="2022-01-31 23:00:00",
        seed=42,
    )
    assert df1.equals(df2)
    assert not df1.isna().any().any()
    assert (df1["heat_load_kwh"] > 0).all()
    assert (df1["supply_temp_c"] > df1["return_temp_c"]).all()

    # Verify hydronic energy balance: Q = c_p * rho * V_dot * delta_T
    reconstructed_q = (
        WATER_VOLUMETRIC_HEAT_CAP_KWH_PER_M3_K * df1["flow_m3h"] * df1["delta_t_c"]
    )
    np.testing.assert_allclose(reconstructed_q, df1["heat_load_kwh"], rtol=2e-3)


def test_thermal_inertia_filter_is_strictly_causal():
    t_base = np.full(100, 5.0)
    t_future_shock = t_base.copy()
    t_future_shock[50:] = -25.0

    eff_base = compute_thermal_inertia_temperature(t_base, tau_hours=18.0)
    eff_shock = compute_thermal_inertia_temperature(t_future_shock, tau_hours=18.0)
    # Past values up to index 49 must be bit-for-bit identical
    np.testing.assert_array_equal(eff_base[:50], eff_shock[:50])
    # Effective temp responds smoothly (never instantaneously drops to -25°C at t=50)
    assert eff_shock[50] > -20.0
    assert eff_shock[-1] < eff_shock[50]


def test_nwp_forecast_error_scales_with_noise_std():
    df = generate_synthetic_district_heating(
        start_date="2022-01-01 00:00:00",
        end_date="2022-03-31 23:00:00",
        seed=7,
    )
    oracle = add_nwp_forecast_error(df["temperature_c"], noise_std_c=0.0)
    noisy = add_nwp_forecast_error(df["temperature_c"], noise_std_c=2.0, horizon_hours=24, seed=7)
    assert oracle.equals(df["temperature_c"])
    err_std = float((noisy - df["temperature_c"]).std())
    assert 1.2 < err_std < 3.0
