"""
splits.py — Rolling-origin expanding-window time-series CV and strictly
segment-safe sequence window construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RollingOriginFold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_rolling_origin_folds(
    index: pd.DatetimeIndex,
    *,
    n_folds: int = 4,
    min_train_size: int = 4800,
    test_size: int = 720,
    gap: int = 0,
) -> List[RollingOriginFold]:
    """
    Generate strictly chronological expanding-window rolling-origin folds.
    Guarantees ``max(train_timestamps) < min(test_timestamps)`` for every fold.
    """
    n = len(index)
    required = min_train_size + gap + test_size
    if n < required:
        raise ValueError(
            f"Series too short ({n}) for min_train_size={min_train_size}, "
            f"gap={gap}, test_size={test_size}."
        )

    available_end = n - test_size
    if n_folds == 1:
        origins = [min_train_size]
    else:
        max_origin = available_end - gap
        if max_origin <= min_train_size:
            origins = [min_train_size]
        else:
            origins = np.linspace(min_train_size, max_origin, num=n_folds, dtype=int).tolist()

    folds: List[RollingOriginFold] = []
    for k, train_end_pos in enumerate(origins, start=1):
        test_start_pos = train_end_pos + gap
        test_end_pos = min(n, test_start_pos + test_size)
        if test_end_pos <= test_start_pos:
            continue
        train_idx = np.arange(0, train_end_pos, dtype=int)
        test_idx = np.arange(test_start_pos, test_end_pos, dtype=int)
        folds.append(
            RollingOriginFold(
                fold_id=k,
                train_idx=train_idx,
                test_idx=test_idx,
                train_start=index[train_idx[0]],
                train_end=index[train_idx[-1]],
                test_start=index[test_idx[0]],
                test_end=index[test_idx[-1]],
            )
        )
    return folds


def build_segment_safe_windows(
    X: np.ndarray,
    y: np.ndarray,
    segments: np.ndarray,
    *,
    lookback: int,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding sequence windows ``(X_seq, y_multi, end_indices)`` *within
    each contiguous segment only*, guaranteeing zero windows bridge across a
    multi-month summer gap or missing-data break.

    Returns:
      - ``X_seq``      : shape ``(N_win, lookback, n_features)``
      - ``y_multi``    : shape ``(N_win, horizon)`` (direct multi-horizon target)
      - ``end_indices``: index of the final target step ``t + horizon - 1``
    """
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be >= 1.")

    X_list, y_list, idx_list = [], [], []
    n = len(X)
    for start in range(0, n - lookback - horizon + 1):
        end_in = start + lookback
        end_out = end_in + horizon
        # Every step in both input window and forecast horizon must share one segment
        seg_slice = segments[start:end_out]
        if np.all(seg_slice == seg_slice[0]):
            X_list.append(X[start:end_in])
            y_list.append(y[end_in:end_out])
            idx_list.append(end_out - 1)

    if not X_list:
        return (
            np.empty((0, lookback, X.shape[1]), dtype=np.float32),
            np.empty((0, horizon), dtype=np.float32),
            np.empty((0,), dtype=int),
        )

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(idx_list, dtype=int),
    )
