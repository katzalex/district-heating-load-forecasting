"""
plotting.py — Publication-grade 300-DPI diagnostic figures for the district
heating load forecasting benchmark.

Produces:
  1. ``forecast_trajectory_conformal.png`` : 7-day 24h-ahead forecast vs. raw
     actual load with 90% split conformal prediction intervals + outdoor temp.
  2. ``benchmark_comparison.png``          : Rolling-origin WAPE & Skill Score
     across Persistence, Seasonal Naive, and Physics-Informed Ridge (1h & 24h).
  3. ``physics_and_nwp_sensitivity.png``   : Outdoor temperature vs. heat load
     hysteresis (thermal mass effect) + NWP forecast uncertainty degradation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .benchmark import load_benchmark_config, run_full_benchmark  # noqa: E402
from .synthetic import get_project_root  # noqa: E402


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_forecast_trajectory_conformal(trace_24h: pd.DataFrame, out_path: Path) -> Path:
    # Select a dynamic 7-day (168h) winter window with crisp diurnal & synoptic variation
    window = trace_24h.iloc[:168].copy()
    ts = pd.to_datetime(window["timestamp"])
    covered = (
        (window["actual_kwh"] >= window["lower_90_kwh"])
        & (window["actual_kwh"] <= window["upper_90_kwh"])
    ).mean()

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13.2, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.15]},
    )

    ax1.fill_between(
        ts,
        window["lower_90_kwh"],
        window["upper_90_kwh"],
        color="#3498db",
        alpha=0.22,
        label=f"90% Conformal Interval (empirical={covered:.1%})",
    )
    ax1.plot(
        ts,
        window["actual_kwh"],
        color="#1a1a1a",
        linewidth=1.8,
        label="Actual Heat Load (Raw Unsmoothed)",
    )
    ax1.plot(
        ts,
        window["pred_kwh"],
        color="#c0392b",
        linewidth=1.6,
        linestyle="--",
        label="Physics-Informed Ridge (24h Ahead)",
    )
    ax1.plot(
        ts,
        window["sn24_kwh"],
        color="#7f8c8d",
        linewidth=1.1,
        linestyle=":",
        alpha=0.85,
        label="Seasonal Naive (24h)",
    )
    ax1.set_ylabel("Heating Load (kWh / h)")
    ax1.set_title(
        "24h-Ahead District Heating Forecast with Split Conformal Prediction Intervals (Raw Target)",
        pad=12,
    )
    ax1.legend(loc="upper right", frameon=True, ncol=2)

    ax2.plot(ts, window["temperature_c"], color="#2980b9", linewidth=1.6)
    ax2.axhline(15.0, color="#95a5a6", linestyle="--", linewidth=1.0, label="Heating Base (15°C)")
    ax2.set_ylabel("Outdoor Temp (°C)")
    ax2.set_xlabel("Date (Final Rolling-Origin Test Fold)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_benchmark_comparison(benchmark_df: pd.DataFrame, out_path: Path) -> Path:
    df = benchmark_df.copy()
    df["Horizon"] = df["horizon_h"].map({1: "1h Short-Term", 24: "24h Day-Ahead"})

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    order = [
        "Seasonal Naive (168h)",
        "Seasonal Naive (24h)",
        "Persistence (1h)",
        "Physics-Informed Ridge",
    ]
    present = [m for m in order if m in df["model"].unique()]

    sns.barplot(
        data=df,
        y="model",
        x="wape_pct",
        hue="Horizon",
        order=present,
        palette=["#2980b9", "#e67e22"],
        ax=axes[0],
    )
    axes[0].set_xlabel("WAPE (%) ↓  (Evaluated on Raw Unsmoothed Load)")
    axes[0].set_ylabel("")
    axes[0].set_title("Rolling-Origin CV Error (WAPE)", pad=10)
    axes[0].set_xlim(0, df["wape_pct"].max() * 1.22)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f%%", padding=3, fontsize=9)
    axes[0].legend(title="Horizon", loc="lower right", frameon=True)

    sns.barplot(
        data=df,
        y="model",
        x="skill_vs_sn24",
        hue="Horizon",
        order=present,
        palette=["#2980b9", "#e67e22"],
        ax=axes[1],
    )
    axes[1].axvline(0.0, color="#2c3e50", linewidth=1.0, linestyle="--")
    axes[1].set_xlabel("RMSE Skill Score vs. Seasonal Naive 24h ↑")
    axes[1].set_ylabel("")
    axes[1].set_title("Forecast Skill Over Seasonal-Naive Baseline", pad=10)
    axes[1].set_xlim(min(-1.12, df["skill_vs_sn24"].min() * 1.32), 0.94)
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%+.2f", padding=3, fontsize=9)
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()

    fig.suptitle(
        "Leak-Free Rolling-Origin Benchmark Across 2 Heating Seasons (4 Expanding Folds)",
        y=1.03,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_physics_and_nwp_sensitivity(
    heating_df: pd.DataFrame,
    nwp_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))

    # Left panel: Load vs. outdoor temperature colored by hour of day (diurnal & thermal mass spread)
    sample = heating_df.sample(n=min(3500, len(heating_df)), random_state=42)
    sc = axes[0].scatter(
        sample["temperature_c"],
        sample["heat_load_kwh"],
        c=sample.index.hour,
        cmap="twilight",
        s=10,
        alpha=0.55,
        edgecolors="none",
    )
    axes[0].axvline(15.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Heating Base (15°C)")
    axes[0].set_xlabel("Outdoor Temperature (°C)")
    axes[0].set_ylabel("Hourly Heat Load (kWh)")
    axes[0].set_title("Thermal Signature & Diurnal Load Hysteresis", pad=10)
    axes[0].legend(loc="upper right", frameon=True)
    cbar = fig.colorbar(sc, ax=axes[0], pad=0.02)
    cbar.set_label("Hour of Day")

    # Right panel: 24h NWP weather forecast noise sensitivity (oracle vs. realistic NWP error)
    ax_l = axes[1]
    c_wape = "#c0392b"
    c_width = "#2980b9"

    l1 = ax_l.plot(
        nwp_df["weather_noise_std_c"],
        nwp_df["ridge_wape_pct"],
        marker="o",
        color=c_wape,
        linewidth=2.2,
        label="Physics Ridge WAPE (%) ↓",
    )
    l0 = ax_l.axhline(
        nwp_df["sn24_wape_pct"].iloc[0],
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.5,
        label="Seasonal Naive 24h WAPE (%)",
    )
    ax_l.set_xlabel("Day-Ahead NWP Temperature Forecast Noise σ (°C)")
    ax_l.set_ylabel("24h Forecast WAPE (%)", color=c_wape)
    ax_l.tick_params(axis="y", labelcolor=c_wape)
    ax_l.set_ylim(0, max(nwp_df["sn24_wape_pct"].iloc[0] * 1.18, 12.0))

    ax_r = ax_l.twinx()
    l2 = ax_r.plot(
        nwp_df["weather_noise_std_c"],
        nwp_df["ridge_interval_width_kwh"],
        marker="s",
        color=c_width,
        linestyle="--",
        linewidth=2.2,
        label="90% Conformal Width (kWh)",
    )
    ax_r.set_ylabel("Mean 90% Interval Width (kWh)", color=c_width)
    ax_r.tick_params(axis="y", labelcolor=c_width)
    ax_r.grid(False)

    lines = l1 + [l0] + l2
    labels = [ln.get_label() for ln in lines]
    ax_l.legend(lines, labels, loc="upper left", frameon=True, fontsize=9)
    ax_l.set_title("24h Sensitivity: Oracle Weather (0°C) vs. Realistic NWP Error", pad=10)

    fig.suptitle("Domain Physics & Weather Uncertainty Diagnostics", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    *,
    config_path: Path,
    results_dir: Path,
    out_dir: Path,
) -> List[Path]:
    _configure_style()
    cfg = load_benchmark_config(config_path)
    outputs = run_full_benchmark(cfg, results_dir=results_dir)
    return [
        plot_forecast_trajectory_conformal(
            outputs["trace_24h"], out_dir / "forecast_trajectory_conformal.png"
        ),
        plot_benchmark_comparison(
            outputs["benchmark"], out_dir / "benchmark_comparison.png"
        ),
        plot_physics_and_nwp_sensitivity(
            outputs["heating_df"],
            outputs["nwp_sensitivity"],
            out_dir / "physics_and_nwp_sensitivity.png",
        ),
    ]


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Run benchmark and generate 300-DPI district heating figures."
    )
    parser.add_argument("--config", type=Path, default=root / "configs" / "benchmark.yaml")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--out-dir", type=Path, default=root / "assets")
    args = parser.parse_args(argv)

    paths = generate_all_figures(
        config_path=args.config,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
    )
    for p in paths:
        print(f"Saved figure -> {p}")


if __name__ == "__main__":
    cli_main()
