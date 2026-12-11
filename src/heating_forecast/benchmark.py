"""
benchmark.py — End-to-end leak-free rolling-origin CV benchmark runner.

Evaluates Persistence, Seasonal Naive (24h & 168h), Physics-Informed Ridge,
and Split Conformal 90% prediction intervals on raw unsmoothed synthetic
Munich district heating data across both 1h and 24h horizons, plus an NWP
weather forecast error sensitivity ablation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .features import build_causal_features, filter_heating_season
from .metrics import (
    compute_interval_metrics,
    compute_point_metrics,
    compute_skill_score,
)
from .models.baselines import (
    LagBaselineForecaster,
    PhysicsRidgeForecaster,
    SplitConformalWrapper,
)
from .splits import generate_rolling_origin_folds
from .synthetic import generate_synthetic_district_heating, get_project_root


def load_benchmark_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def evaluate_horizon(
    df_heating: pd.DataFrame,
    *,
    horizon: int,
    cfg: Dict[str, Any],
    weather_noise_std_c: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run rolling-origin expanding-window CV for one forecast horizon and return:
      1. Aggregated summary metrics per model (including Skill Score vs.
         Seasonal Naive 24h and conformal interval coverage).
      2. Final-fold forecast trajectory DataFrame for visual diagnostics.
    """
    syn = cfg["synthetic"]
    ev = cfg["evaluation"]
    mcfg = cfg["models"]

    X, y, _ = build_causal_features(
        df_heating,
        horizon=horizon,
        base_temperature_c=float(syn["base_temperature_c"]),
        thermal_inertia_hours=float(syn["thermal_inertia_hours"]),
        weather_noise_std_c=weather_noise_std_c,
        noise_seed=int(cfg["seed"]) + horizon * 17,
    )

    folds = generate_rolling_origin_folds(
        X.index,
        n_folds=int(ev["n_rolling_folds"]),
        min_train_size=int(ev["min_train_hours"]),
        test_size=int(ev["fold_test_hours"]),
        gap=horizon,  # Strictly prevents overlap between issue time and forecast target
    )

    model_specs = []
    if horizon == 1:
        model_specs.append(("Persistence (1h)", lambda: LagBaselineForecaster("load_lag_1h")))
    model_specs.extend(
        [
            ("Seasonal Naive (24h)", lambda: LagBaselineForecaster("load_lag_24h")),
            ("Seasonal Naive (168h)", lambda: LagBaselineForecaster("load_lag_168h")),
            (
                "Physics-Informed Ridge",
                lambda: PhysicsRidgeForecaster(alpha=float(mcfg["ridge_alpha"])),
            ),
        ]
    )

    alpha = float(ev["conformal_alpha"])
    calib_frac = float(ev["conformal_calib_fraction"])

    fold_records: List[Dict[str, Any]] = []
    last_fold_trace = pd.DataFrame()

    for fold in folds:
        X_tr, y_tr = X.iloc[fold.train_idx], y.iloc[fold.train_idx]
        X_te, y_te = X.iloc[fold.test_idx], y.iloc[fold.test_idx]

        # Always compute Seasonal Naive 24h first to anchor Skill Score
        sn24 = LagBaselineForecaster("load_lag_24h").fit(X_tr, y_tr)
        sn24_rmse = compute_point_metrics(y_te.to_numpy(), sn24.predict(X_te))["rmse_kwh"]

        for name, factory in model_specs:
            model = factory()
            if name == "Physics-Informed Ridge":
                conformal = SplitConformalWrapper(
                    model, alpha=alpha, calib_fraction=calib_frac
                ).fit(X_tr, y_tr)
                preds, lower, upper = conformal.predict_interval(X_te)
                iv = compute_interval_metrics(y_te.to_numpy(), lower, upper, alpha=alpha)
                if fold.fold_id == folds[-1].fold_id:
                    last_fold_trace = pd.DataFrame(
                        {
                            "timestamp": X_te.index,
                            "actual_kwh": y_te.to_numpy(),
                            "pred_kwh": preds,
                            "lower_90_kwh": lower,
                            "upper_90_kwh": upper,
                            "sn24_kwh": sn24.predict(X_te),
                            "temperature_c": X_te["temp_forecast_c"].to_numpy(),
                        }
                    )
            else:
                model.fit(X_tr, y_tr)
                preds = model.predict(X_te)
                iv = {
                    "empirical_coverage": np.nan,
                    "mean_interval_width_kwh": np.nan,
                    "avg_pinball_loss_kwh": np.nan,
                }

            pm = compute_point_metrics(y_te.to_numpy(), preds)
            fold_records.append(
                {
                    "horizon_h": horizon,
                    "weather_noise_std_c": weather_noise_std_c,
                    "fold_id": fold.fold_id,
                    "model": name,
                    "r2": pm["r2"],
                    "mae_kwh": pm["mae_kwh"],
                    "rmse_kwh": pm["rmse_kwh"],
                    "mape_pct": pm["mape_pct"],
                    "wape_pct": pm["wape_pct"],
                    "skill_vs_sn24": compute_skill_score(pm["rmse_kwh"], sn24_rmse),
                    "coverage_90": iv["empirical_coverage"],
                    "interval_width_kwh": iv["mean_interval_width_kwh"],
                }
            )

    raw_df = pd.DataFrame(fold_records)
    summary_df = (
        raw_df.groupby(["horizon_h", "weather_noise_std_c", "model"], as_index=False, sort=False)
        .agg(
            r2=("r2", "mean"),
            mae_kwh=("mae_kwh", "mean"),
            rmse_kwh=("rmse_kwh", "mean"),
            mape_pct=("mape_pct", "mean"),
            wape_pct=("wape_pct", "mean"),
            skill_vs_sn24=("skill_vs_sn24", "mean"),
            coverage_90=("coverage_90", "mean"),
            interval_width_kwh=("interval_width_kwh", "mean"),
        )
    )
    return summary_df, last_fold_trace


def run_full_benchmark(
    cfg: Dict[str, Any],
    *,
    results_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Execute 1h & 24h rolling-origin CV + NWP weather error sensitivity ablation."""
    syn = cfg["synthetic"]
    df_full = generate_synthetic_district_heating(
        start_date=syn["start_date"],
        end_date=syn["end_date"],
        base_temperature_c=float(syn["base_temperature_c"]),
        thermal_inertia_hours=float(syn["thermal_inertia_hours"]),
        design_peak_load_kw=float(syn["design_peak_load_kw"]),
        base_dhw_load_kw=float(syn["base_dhw_load_kw"]),
        sensor_spike_rate=float(syn["sensor_spike_rate"]),
        seed=int(cfg["seed"]),
    )
    df_heating = filter_heating_season(df_full, heating_months=syn["heating_months"])

    main_summaries = []
    traces: Dict[int, pd.DataFrame] = {}
    for h in cfg["evaluation"]["horizons"]:
        s_df, trace_df = evaluate_horizon(
            df_heating, horizon=int(h), cfg=cfg, weather_noise_std_c=0.0
        )
        main_summaries.append(s_df)
        traces[int(h)] = trace_df

    benchmark_df = pd.concat(main_summaries, ignore_index=True)

    # NWP forecast error ablation for 24h ahead
    nwp_rows = []
    for noise_std in cfg["nwp_sensitivity"]["weather_noise_stds_c"]:
        s_df, _ = evaluate_horizon(
            df_heating, horizon=24, cfg=cfg, weather_noise_std_c=float(noise_std)
        )
        ridge_row = s_df[s_df["model"] == "Physics-Informed Ridge"].iloc[0].to_dict()
        sn_row = s_df[s_df["model"] == "Seasonal Naive (24h)"].iloc[0].to_dict()
        nwp_rows.append(
            {
                "weather_noise_std_c": float(noise_std),
                "ridge_wape_pct": ridge_row["wape_pct"],
                "ridge_rmse_kwh": ridge_row["rmse_kwh"],
                "ridge_r2": ridge_row["r2"],
                "ridge_skill_vs_sn24": ridge_row["skill_vs_sn24"],
                "ridge_coverage_90": ridge_row["coverage_90"],
                "ridge_interval_width_kwh": ridge_row["interval_width_kwh"],
                "sn24_wape_pct": sn_row["wape_pct"],
            }
        )
    nwp_df = pd.DataFrame(nwp_rows)

    if results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=True)
        benchmark_df.to_csv(results_dir / "synthetic_benchmark_summary.csv", index=False)
        nwp_df.to_csv(results_dir / "nwp_sensitivity.csv", index=False)

    return {
        "benchmark": benchmark_df,
        "nwp_sensitivity": nwp_df,
        "trace_24h": traces.get(24, pd.DataFrame()),
        "heating_df": df_heating,
    }


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Run leak-free rolling-origin CV district heating benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs" / "benchmark.yaml",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=root / "results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved benchmark configuration without executing.",
    )
    args = parser.parse_args(argv)

    cfg = load_benchmark_config(args.config)
    if args.dry_run:
        print("Resolved District Heating Benchmark Plan:")
        print(yaml.safe_dump(cfg, sort_keys=False))
        return

    outputs = run_full_benchmark(cfg, results_dir=args.results_dir)
    print("\n=== Leak-Free Rolling-Origin CV Summary (Raw Unsmoothed Target) ===")
    print(outputs["benchmark"].to_string(index=False))
    print("\n=== 24h NWP Weather Forecast Error Sensitivity ===")
    print(outputs["nwp_sensitivity"].to_string(index=False))


if __name__ == "__main__":
    cli_main()
