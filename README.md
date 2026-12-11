# District Heating Load Forecasting — Physics & Deep Learning Benchmark

**Hourly & Day-Ahead Thermal Demand Forecasting for Urban Local Heating Networks**

[![CI](https://github.com/katzalex/district-heating-load-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/katzalex/district-heating-load-forecasting/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Energy-AI](https://img.shields.io/badge/Domain-District%20Heating%20%7C%20Energy%20AI-2E7D32)](configs/benchmark.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Overview:** Based on my B.Sc. thesis with **E.ON Energy Solutions GmbH** on Munich's *Werksviertel* local heating network (Grade **1.50**, May 2023), this repository provides a reproducible forecasting benchmark for hourly (`1h`) and day-ahead (`24h`) urban thermal demand—combining physical building thermal-mass modeling, causal feature engineering, rolling-origin cross-validation, NWP weather uncertainty analysis, split conformal prediction intervals, and PyTorch Causal TCN / LSTM architectures.

---

## 1. Domain Context & B.Sc. Thesis Benchmark (*Munich Werksviertel*)

The building sector accounts for **34.4% of final energy consumption in Germany**. Flexible, demand-driven operation of 3rd- and 4th-generation district heating networks (coordinating heat pumps, CHPs, Power-to-Heat, thermal storage, and peak boilers) requires accurate short-term (`1h`) and day-ahead (`24h`) load forecasts.

- **Thesis Study Site:** Munich *Werksviertel* — 39 ha mixed-use urban quarter (`88,000 m²`, 13 buildings, 1,150 apartments, ~7,000 workplaces) supplied by decentralized groundwater heat pumps, a central waste-heat pump, 2 natural-gas CHPs (*BHKW*), Power-to-Heat, PV, and peak gas boilers.
- **Reproducible Benchmark Dataset:** Because the original operational heat-meter series from the Werksviertel network is proprietary, [`src/heating_forecast/synthetic.py`](src/heating_forecast/synthetic.py) provides a thermodynamically consistent Munich district heating simulator (supporting optional open [`meteostat`](https://meteostat.net/) weather data) so the full benchmark runs out of the box.

### Published Thesis Results on Real Werksviertel Operational Data *(Tables 1 & 2, May 2023)*

| Forecast Horizon | Model | $R^2$ ↑ | MAPE (%) ↓ | MAE (kWh) ↓ | RMSE (kWh) ↓ |
|---|---|---:|---:|---:|---:|
| **1h Short-Term** *(Table 1)* | LSTM | `0.91` | `5.22%` | `65.32` | `99.56` |
| **1h Short-Term** *(Table 1)* | **TCN** | **`0.91`** | **`4.95%`** | **`62.36`** | **`98.98`** |
| **24h Medium-Term** *(Table 2)* | LSTM | `0.90` | `5.62%` | `73.44` | `122.30` |
| **24h Medium-Term** *(Table 2)* | **TCN** | **`0.90`** | **`5.38%`** | **`69.79`** | **`104.33`** |

*Full published table archived in [`results/thesis_werksviertel_results.csv`](results/thesis_werksviertel_results.csv).*

---

## 2. Forecasting Methodology & Experimental Design

- **Causal Features & Raw Target Evaluation ([`features.py`](src/heating_forecast/features.py)):** Combines cyclical `sin`/`cos` calendar encodings, heating degree hours (HDH), a causal RC building thermal-inertia temperature ($T_{\text{eff}}$), and trailing lag/rolling load features ($\ge h$). All models are scored directly on raw, unsmoothed `heat_load_kwh` with realistic demand peaks intact.
- **Heating-Season Continuity & Rolling-Origin CV ([`splits.py`](src/heating_forecast/splits.py)):** Contiguous seasonal segmenting (`Oct–Apr`) ensures sequence windows never bridge summer shutdown gaps. Evaluation uses 4 expanding rolling-origin folds with `gap = horizon`, training-fold-only standardization (`CausalStandardScaler`), and conservative `4.5σ` training-only spike clipping so winter cold snaps are preserved.
- **Baselines, Sequence Models & Probabilistic Intervals ([`models/`](src/heating_forecast/models/), [`metrics.py`](src/heating_forecast/metrics.py)):** Benchmarks 1h persistence, 24h/168h seasonal-naive anchors, Physics-Informed Ridge, PyTorch `CausalTCN` (with verified receptive-field coverage `RF = 61h ≥ 48h`), direct multi-horizon `LSTM`, and optional `LightGBM`/`XGBoost`. Reports **WAPE**, **Skill Score vs. SN24**, and **90% Split Conformal Prediction Intervals**.
- **NWP Weather Uncertainty Analysis ([`synthetic.py`](src/heating_forecast/synthetic.py), [`benchmark.py`](src/heating_forecast/benchmark.py)):** Quantifies day-ahead (`24h`) forecast degradation and conformal interval coverage under temporally correlated AR(1) outdoor-temperature forecast noise ($\sigma \in \{0, 1, 2, 3\}^\circ\text{C}$).

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Physics Simulator / Meteostat<br/>(Munich Weather · RC Thermal Mass ·<br/>Hydronic Q = c_p · V̇ · ΔT)"] --> B["Contiguous Segmenter<br/>(Heating Seasons Oct–Apr;<br/>Zero Apr→Oct Bridging)"]
    B --> C["Strictly Causal Features<br/>(sin/cos Calendar · T_eff · HDH ·<br/>Lags ≥ h · Trailing Rolling Only)"]
    C --> D["Expanding Rolling-Origin CV<br/>(4 Folds · Gap = Horizon ·<br/>Train-Only Scaler)"]
    D --> E["Models & Baselines<br/>(Persistence · Seasonal Naive ·<br/>Physics Ridge · CausalTCN / LSTM / GBM)"]
    E --> F["Split Conformal Wrapper<br/>(90% Calibrated Intervals<br/>on Raw Unsmoothed Target)"]
```

---

## 4. Rolling-Origin Benchmark Results *(Synthetic Munich District, Raw Target)*

Evaluated across **4 expanding rolling-origin folds** (30 days per fold, strict `gap = horizon`, **raw unsmoothed `heat_load_kwh`** with realistic telemetry spikes retained):

| Horizon | Model | $R^2$ ↑ | MAE (kWh) ↓ | RMSE (kWh) ↓ | WAPE (%) ↓ | Skill vs. SN24 ↑ | 90% Coverage | Mean Width (kWh) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1h** | Seasonal Naive (168h) | `-0.556` | `334.18` | `413.13` | `25.34%` | `-0.85` | — | — |
| **1h** | Seasonal Naive (24h) | `0.518` | `178.56` | `225.97` | `12.80%` | `0.00` | — | — |
| **1h** | Persistence (1h) | `0.925` | `65.36` | `86.79` | `4.58%` | `+0.62` | — | — |
| **1h** | **Physics-Informed Ridge** | **`0.967`** | **`43.90`** | **`59.53`** | **`3.18%`** | **`+0.73`** | **`88.4%`** | `176.2` |
| **24h** | Seasonal Naive (168h) | `-0.560` | `337.08` | `415.08` | `25.42%` | `-0.85` | — | — |
| **24h** | Seasonal Naive (24h) | `0.518` | `179.70` | `227.05` | `12.84%` | `0.00` | — | — |
| **24h** | **Physics-Informed Ridge** | **`0.951`** | **`54.22`** | **`72.52`** | **`3.98%`** | **`+0.68`** | **`89.0%`** | `216.8` |

![24h-Ahead Forecast with 90% Split Conformal Prediction Intervals](assets/forecast_trajectory_conformal.png)

![Rolling-Origin Benchmark Comparison](assets/benchmark_comparison.png)

### Day-Ahead NWP Weather Forecast Error Ablation *(24h Horizon)*

Real district heating operators rely on NWP forecasts (e.g., DWD ICON-D2) rather than realized outdoor temperature. Injecting temporally correlated AR(1) weather error quantifies the realistic operating envelope—while demonstrating that **Split Conformal intervals maintain ~89–90% empirical coverage across all noise regimes** by widening automatically:

| NWP Temp Error $\sigma$ (°C) | Scenario | 24h WAPE (%) ↓ | 24h RMSE (kWh) ↓ | $R^2$ ↑ | Skill vs. SN24 ↑ | 90% Coverage | Mean Width (kWh) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.0°C` | Oracle Weather (Upper Bound) | `3.98%` | `72.52` | `0.951` | `+0.68` | `89.0%` | `216.8` |
| `1.0°C` | High-Accuracy NWP (ICON-D2) | `5.45%` | `94.22` | `0.917` | `+0.58` | `88.8%` | `303.1` |
| `2.0°C` | Moderate Day-Ahead Error | `7.03%` | `122.49` | `0.857` | `+0.45` | `89.9%` | `401.2` |
| `3.0°C` | Synoptic Front / Storm Error | `7.98%` | `139.79` | `0.813` | `+0.38` | `89.5%` | `458.4` |

![Domain Physics Hysteresis and NWP Uncertainty Diagnostics](assets/physics_and_nwp_sensitivity.png)

---

## 5. Quickstart

### 1. Install
```bash
# Core install (simulator, causal pipeline, baselines, conformal intervals, figures & tests — instant)
pip install -e ".[dev]"

# Optional extras: PyTorch CausalTCN/LSTM ([dl]), LightGBM/XGBoost ([gbm]), Meteostat ([weather])
pip install -e ".[dl,gbm,dev]"
```

### 2. Run the Full Rolling-Origin Benchmark & Regenerate Figures
```bash
# Preview declarative benchmark config
python scripts/run_benchmark.py --dry-run

# Run 4-fold rolling-origin CV (1h & 24h) + NWP weather sensitivity ablation (~2s)
python scripts/run_benchmark.py --config configs/benchmark.yaml --results-dir results

# Regenerate all 3 publication-grade 300-DPI figures in assets/
python scripts/generate_figures.py

# Export a standalone synthetic Munich heating CSV for external experimentation
python scripts/generate_synthetic_data.py --output outputs/synthetic_munich_heating.csv
```

### 3. Run Automated Tests
```bash
pytest
```

---

## 6. Repository Structure

```text
.
├── configs/
│   └── benchmark.yaml                   # Declarative heating-season, CV, NWP & model config
├── src/heating_forecast/
│   ├── synthetic.py                     # Physics-based Munich simulator (+ optional meteostat)
│   ├── features.py                      # Strictly causal features, RC T_eff, train-only scaler
│   ├── splits.py                        # Expanding rolling-origin CV & segment-safe windowing
│   ├── metrics.py                       # MAE, RMSE, WAPE, sMAPE, R², Skill Score, Pinball & Coverage
│   ├── benchmark.py                     # End-to-end benchmark & NWP sensitivity runner
│   ├── plotting.py                      # 300-DPI trajectory, benchmark & physics/NWP plots
│   └── models/
│       ├── baselines.py                 # Persistence, Seasonal Naive, PhysicsRidge & SplitConformal
│       ├── sequence.py                  # PyTorch CausalTCN (verified RF) & direct multi-horizon LSTM
│       └── gbm.py                       # Optional LightGBM / XGBoost tabular wrapper
├── scripts/                             # Thin CLI entrypoints (generate_synthetic_data, run_benchmark, generate_figures)
├── notebooks/
│   └── demo_district_heating.ipynb      # Self-contained end-to-end walkthrough notebook
├── results/
│   ├── thesis_werksviertel_results.csv  # Published B.Sc. thesis Tables 1 & 2
│   ├── synthetic_benchmark_summary.csv  # Live rolling-origin CV benchmark output
│   └── nwp_sensitivity.csv              # Live NWP forecast error ablation output
├── assets/                              # 300-DPI figures embedded above
├── tests/                               # Unit tests & causal-pipeline verification suite
└── pyproject.toml                       # PEP 621 packaging & console scripts
```

---

## 7. Academic Attribution

Based on the Bachelor's Thesis:

> **A. Katzorke**, *"Entwicklung und Evaluation eines Machine-Learning-Modells zur Vorhersage des heating load in Quartieren innerhalb der E.ON Energy Solutions GmbH,"* B.Sc. Thesis (Grade 1.50), University of Applied Sciences Osnabrück (*Hochschule Osnabrück*), supervised by Prof. Dr. Stefan Guericke and Dr. Thorsten Wolterink, May 2023.
