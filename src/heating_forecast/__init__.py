"""
heating_forecast — Leak-free, physics-informed district heating load forecasting
benchmark for urban local heating networks (1h & 24h horizons, rolling-origin CV,
split conformal prediction intervals, and causal PyTorch TCN/LSTM).
"""

from .features import (
    CausalStandardScaler,
    assign_contiguous_segments,
    build_causal_features,
    filter_heating_season,
)
from .metrics import (
    compute_interval_metrics,
    compute_point_metrics,
    compute_skill_score,
)
from .splits import (
    RollingOriginFold,
    build_segment_safe_windows,
    generate_rolling_origin_folds,
)
from .synthetic import (
    add_nwp_forecast_error,
    generate_synthetic_district_heating,
    get_project_root,
)

__all__ = [
    "CausalStandardScaler",
    "RollingOriginFold",
    "add_nwp_forecast_error",
    "assign_contiguous_segments",
    "build_causal_features",
    "build_segment_safe_windows",
    "compute_interval_metrics",
    "compute_point_metrics",
    "compute_skill_score",
    "filter_heating_season",
    "generate_rolling_origin_folds",
    "generate_synthetic_district_heating",
    "get_project_root",
]
__version__ = "1.0.0"
