"""
synthetic.py — Physics-based synthetic Munich district heating dataset generator.

Replaces NDA-protected E.ON operational data with a transparent, reproducible,
thermodynamically consistent benchmark modeled after a mixed-use Munich urban
district (~88,000 m², 1,150 apartments + 7,000 workplaces):
  - Realistic Munich hourly meteorology (seasonal + diurnal + synoptic cold-snap
    AR(1) process, plus optional live fetch from open ``meteostat`` stations).
  - First-order RC building thermal mass filter:
        T_eff(t) = (1 - beta) * T_eff(t-1) + beta * T_out(t)
  - Heating-degree-hour space heating demand + domestic hot water (DHW) baseload
    + weekday office / weekend residential diurnal occupancy curves + Bavarian
    public holidays.
  - Consistent 3rd-generation hydronic heating curve (supply temperature,
    return temperature, and volumetric flow rate satisfying Q = c_p * rho * V_dot * dT).
  - Realistic AR(1) Numerical Weather Prediction (NWP) forecast error injection
    for honest day-ahead (24h) evaluation beyond oracle weather.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# Specific heat capacity of water [kWh / (m³ * K)] ≈ 4.184 kJ/(kg*K) * 980 kg/m³ / 3600
WATER_VOLUMETRIC_HEAT_CAP_KWH_PER_M3_K = 1.1389

# Major Bavarian public holidays (fixed dates) affecting Munich office occupancy
BAVARIAN_FIXED_HOLIDAYS = {
    (1, 1),   # Neujahr
    (1, 6),   # Heilige Drei Könige
    (5, 1),   # Tag der Arbeit
    (10, 3),  # Tag der Deutschen Einheit
    (11, 1),  # Allerheiligen
    (12, 25), # 1. Weihnachtstag
    (12, 26), # 2. Weihnachtstag
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _simulate_munich_weather(
    index: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Synthesize realistic hourly Munich weather (temperature, humidity, solar, wind)."""
    n = len(index)
    doy = index.dayofyear.to_numpy(dtype=float)
    hour = index.hour.to_numpy(dtype=float)

    # Munich annual cycle: mean ~9.0°C, winter troughs ~-2°C, summer peaks ~20°C
    seasonal_temp = 9.0 - 10.2 * np.cos(2.0 * np.pi * (doy - 18.0) / 365.25)
    # Diurnal swing larger in summer (~5°C), smaller in winter (~2.5°C)
    diurnal_amp = 2.5 + 1.8 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (doy - 18.0) / 365.25))
    diurnal_temp = -diurnal_amp * np.cos(2.0 * np.pi * (hour - 4.0) / 24.0)

    # Synoptic weather fronts / multi-day cold snaps via AR(1) (tau ≈ 72h)
    synoptic = np.zeros(n, dtype=float)
    phi = np.exp(-1.0 / 72.0)
    sigma_innov = 3.8 * np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        synoptic[t] = phi * synoptic[t - 1] + rng.normal(0.0, sigma_innov)

    temperature_c = seasonal_temp + diurnal_temp + synoptic + rng.normal(0.0, 0.35, size=n)

    # Solar irradiance proxy [W/m²] (daylight hours only, modulated by cloudiness AR(1))
    daylight = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))
    seasonal_solar = 240.0 + 420.0 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (doy - 18.0) / 365.25))
    cloud = np.clip(0.65 + 0.25 * rng.normal(0.0, 1.0, size=n), 0.15, 1.0)
    solar_wm2 = daylight * seasonal_solar * cloud

    # Relative humidity [%] anti-correlated with diurnal warmth
    humidity_pct = np.clip(
        78.0 - 1.1 * (temperature_c - seasonal_temp) + rng.normal(0.0, 4.5, size=n),
        30.0,
        100.0,
    )
    wind_ms = np.clip(rng.gamma(shape=2.2, scale=1.4, size=n), 0.2, 18.0)

    return pd.DataFrame(
        {
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "solar_wm2": solar_wm2,
            "wind_ms": wind_ms,
        },
        index=index,
    )


def fetch_meteostat_munich_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Optional helper to fetch real open hourly Munich weather from Meteostat
    (station 10865 München-Stadt). Requires ``pip install -e ".[weather]"``.
    """
    from meteostat import Hourly, Point  # type: ignore[import-not-found]

    munich = Point(48.1351, 11.5820, 519)
    df = Hourly(munich, pd.Timestamp(start_date), pd.Timestamp(end_date)).fetch()
    out = pd.DataFrame(index=df.index)
    out["temperature_c"] = df["temp"].interpolate(limit=6).bfill().ffill()
    out["humidity_pct"] = df["rhum"].interpolate(limit=6).bfill().ffill()
    out["wind_ms"] = (df["wspd"].fillna(10.0) / 3.6).clip(lower=0.2)
    out["solar_wm2"] = (df["tsun"].fillna(0.0) / 60.0) * 500.0
    return out


def compute_thermal_inertia_temperature(
    temperature_c: np.ndarray,
    tau_hours: float = 18.0,
) -> np.ndarray:
    """
    Strictly causal first-order RC building thermal mass filter:
        T_eff[t] = (1 - beta) * T_eff[t-1] + beta * T_out[t],   beta = 1 - exp(-1/tau)
    Captures delayed indoor heat loss through concrete/masonry envelopes.
    """
    beta = 1.0 - np.exp(-1.0 / max(tau_hours, 1e-3))
    t_eff = np.empty_like(temperature_c, dtype=float)
    t_eff[0] = temperature_c[0]
    for t in range(1, len(temperature_c)):
        t_eff[t] = (1.0 - beta) * t_eff[t - 1] + beta * temperature_c[t]
    return t_eff


def _diurnal_occupancy_factor(index: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mixed-use urban quarter occupancy multiplier (apartments + offices):
      - Weekdays: strong morning ramp (06:00–09:00), office plateau, evening residential peak.
      - Weekends / Bavarian holidays: delayed morning ramp, reduced office load (-16%).
    """
    hour = index.hour.to_numpy(dtype=float)
    is_weekend = (index.weekday >= 5).astype(int)
    is_holiday = np.array(
        [1 if (ts.month, ts.day) in BAVARIAN_FIXED_HOLIDAYS else 0 for ts in index],
        dtype=int,
    )
    is_non_workday = np.maximum(is_weekend, is_holiday)

    # Smooth diurnal curves (morning warm-up + evening domestic peak - night setback)
    weekday_curve = (
        1.00
        + 0.16 * np.exp(-0.5 * ((hour - 8.0) / 2.2) ** 2)
        + 0.11 * np.exp(-0.5 * ((hour - 18.5) / 2.6) ** 2)
        - 0.14 * np.exp(-0.5 * ((hour - 2.5) / 2.5) ** 2)
    )
    weekend_curve = (
        0.86
        + 0.13 * np.exp(-0.5 * ((hour - 10.0) / 2.5) ** 2)
        + 0.14 * np.exp(-0.5 * ((hour - 19.0) / 2.8) ** 2)
        - 0.12 * np.exp(-0.5 * ((hour - 3.0) / 2.5) ** 2)
    )
    factor = np.where(is_non_workday == 1, weekend_curve, weekday_curve)
    return factor, is_holiday


def generate_synthetic_district_heating(
    *,
    start_date: str = "2021-10-01 00:00:00",
    end_date: str = "2023-04-30 23:00:00",
    base_temperature_c: float = 15.0,
    thermal_inertia_hours: float = 18.0,
    design_peak_load_kw: float = 2800.0,
    base_dhw_load_kw: float = 320.0,
    sensor_spike_rate: float = 0.002,
    seed: int = 42,
    weather_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Generate a physically consistent hourly district heating dataset with:
      - Meteorology: ``temperature_c``, ``humidity_pct``, ``solar_wm2``, ``wind_ms``
      - Calendar: ``is_holiday``
      - Hydronic telemetry: ``supply_temp_c``, ``return_temp_c``, ``delta_t_c``,
        ``flow_m3h``
      - Target: ``heat_load_kwh`` (raw unsmoothed hourly energy demand, kWh/h = kW)
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start_date, end=end_date, freq="1h", name="timestamp")

    if weather_df is None:
        wdf = _simulate_munich_weather(index, rng)
    else:
        wdf = weather_df.reindex(index).interpolate(limit=6).bfill().ffill()

    t_out = wdf["temperature_c"].to_numpy(dtype=float)
    solar = wdf["solar_wm2"].to_numpy(dtype=float)
    wind = wdf["wind_ms"].to_numpy(dtype=float)

    # Building mass effective temperature (strictly causal RC filter)
    t_eff = compute_thermal_inertia_temperature(t_out, tau_hours=thermal_inertia_hours)

    # Space heating proportional to effective heating degree-hours (with slight convective wind loss & solar gain)
    hdh_eff = np.maximum(0.0, base_temperature_c - t_eff)
    hdh_inst = np.maximum(0.0, base_temperature_c - t_out)
    hdh_blend = 0.72 * hdh_eff + 0.28 * hdh_inst

    occupancy, is_holiday = _diurnal_occupancy_factor(index)
    slope_kw_per_k = (design_peak_load_kw - base_dhw_load_kw) / 25.0

    space_heating_kw = (
        slope_kw_per_k
        * hdh_blend
        * occupancy
        * (1.0 + 0.012 * np.maximum(0.0, wind - 3.0))
        - 0.22 * solar * (hdh_blend > 0.5)
    )
    space_heating_kw = np.maximum(0.0, space_heating_kw)

    # Domestic hot water + distribution losses with mild diurnal pattern
    hour = index.hour.to_numpy(dtype=float)
    dhw_kw = base_dhw_load_kw * (
        0.92
        + 0.18 * np.exp(-0.5 * ((hour - 7.5) / 2.0) ** 2)
        + 0.16 * np.exp(-0.5 * ((hour - 19.5) / 2.2) ** 2)
    )

    # Correlated stochastic occupancy residual (AR(1), tau ≈ 4h) + meter white noise
    n = len(index)
    ar_noise = np.zeros(n, dtype=float)
    phi_n = np.exp(-1.0 / 4.0)
    for t in range(1, n):
        ar_noise[t] = phi_n * ar_noise[t - 1] + rng.normal(0.0, 26.0 * np.sqrt(1.0 - phi_n**2))

    clean_load_kwh = np.maximum(
        120.0,
        space_heating_kw + dhw_kw + ar_noise + rng.normal(0.0, 22.0, size=n),
    )

    # Rare realistic meter telemetry spikes (kept in raw target to test robustness!)
    raw_load_kwh = clean_load_kwh.copy()
    if sensor_spike_rate > 0.0:
        spike_mask = rng.random(n) < sensor_spike_rate
        raw_load_kwh[spike_mask] *= rng.uniform(1.22, 1.45, size=int(spike_mask.sum()))

    # 3rd-generation district heating curve: supply temp rises in cold weather (70–95°C)
    supply_temp_c = np.clip(
        70.0 + 1.15 * np.maximum(0.0, 12.0 - t_out) + rng.normal(0.0, 0.6, size=n),
        68.0,
        96.0,
    )
    # Return temperature (~45–56°C, rising slightly under high load)
    return_temp_c = np.clip(
        45.0 + 0.0032 * raw_load_kwh + rng.normal(0.0, 0.5, size=n),
        42.0,
        supply_temp_c - 12.0,
    )
    delta_t_c = supply_temp_c - return_temp_c
    # Hydronic identity: Q [kWh/h] = c_p * rho * V_dot [m³/h] * delta_T [K]
    flow_m3h = raw_load_kwh / (WATER_VOLUMETRIC_HEAT_CAP_KWH_PER_M3_K * delta_t_c)

    df = pd.DataFrame(
        {
            "temperature_c": np.round(t_out, 3),
            "humidity_pct": np.round(wdf["humidity_pct"].to_numpy(dtype=float), 2),
            "solar_wm2": np.round(solar, 2),
            "wind_ms": np.round(wind, 2),
            "is_holiday": is_holiday,
            "supply_temp_c": np.round(supply_temp_c, 3),
            "return_temp_c": np.round(return_temp_c, 3),
            "delta_t_c": np.round(delta_t_c, 3),
            "flow_m3h": np.round(flow_m3h, 3),
            "heat_load_kwh": np.round(raw_load_kwh, 3),
        },
        index=index,
    )
    return df


def add_nwp_forecast_error(
    temperature_c: pd.Series,
    *,
    noise_std_c: float,
    horizon_hours: int = 24,
    seed: int = 123,
) -> pd.Series:
    """
    Inject realistic temporally correlated AR(1) Numerical Weather Prediction
    (NWP) error into realized outdoor temperatures to simulate day-ahead
    weather forecast uncertainty (``noise_std_c == 0.0`` recovers oracle weather).
    """
    if noise_std_c <= 0.0:
        return temperature_c.copy()

    rng = np.random.default_rng(seed)
    n = len(temperature_c)
    tau = max(4.0, float(horizon_hours) / 2.0)
    phi = np.exp(-1.0 / tau)
    err = np.zeros(n, dtype=float)
    innov_std = noise_std_c * np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        err[t] = phi * err[t - 1] + rng.normal(0.0, innov_std)
    return pd.Series(temperature_c.to_numpy(dtype=float) + err, index=temperature_c.index)


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Generate a synthetic Munich district heating CSV dataset."
    )
    parser.add_argument("--start-date", default="2021-10-01 00:00:00")
    parser.add_argument("--end-date", default="2023-04-30 23:00:00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "outputs" / "synthetic_munich_heating.csv",
    )
    args = parser.parse_args(argv)

    df = generate_synthetic_district_heating(
        start_date=args.start_date,
        end_date=args.end_date,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output)
    print(f"Generated {len(df)} hourly rows -> {args.output}")
    print(
        f"Temperature range: [{df['temperature_c'].min():.1f}, {df['temperature_c'].max():.1f}] °C | "
        f"Heat load mean={df['heat_load_kwh'].mean():.1f} kWh, peak={df['heat_load_kwh'].max():.1f} kWh"
    )


if __name__ == "__main__":
    cli_main()
