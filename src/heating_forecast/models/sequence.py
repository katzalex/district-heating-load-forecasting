"""
sequence.py — Properly architected PyTorch Causal TCN and LSTM direct
multi-horizon forecasters.

Explicitly fixes the B.Sc. notebook TCN architecture bugs:
  - Enforces exact receptive-field verification (``receptive_field >= lookback``)
    instead of applying dilations up to 256 on a 3-step sequence.
  - Uses true left-only causal padding (zero future leakage inside convolutions).
  - Supports direct multi-horizon forecasting (``horizon=24`` outputs all 24
    hourly steps simultaneously rather than a single lagged scalar).
"""

from __future__ import annotations

from typing import Any, Sequence


def compute_tcn_receptive_field(
    kernel_size: int,
    dilations: Sequence[int],
    nb_stacks: int = 1,
) -> int:
    """
    Exact receptive field (in time steps) of a residual Causal TCN where each
    dilated residual block contains two causal Conv1d layers of ``kernel_size``
    and dilation ``d``:
        RF = 1 + 2 * (kernel_size - 1) * nb_stacks * sum(dilations)
    """
    if kernel_size < 2:
        raise ValueError("kernel_size must be >= 2.")
    if not dilations or any(d < 1 for d in dilations):
        raise ValueError("dilations must be a non-empty sequence of positive integers.")
    return 1 + 2 * (kernel_size - 1) * int(nb_stacks) * int(sum(dilations))


def create_causal_tcn_model(
    *,
    num_features: int,
    lookback_hours: int = 48,
    horizon: int = 1,
    channels: Sequence[int] = (32, 32, 32, 32),
    kernel_size: int = 3,
    dilations: Sequence[int] = (1, 2, 4, 8),
    dropout: float = 0.15,
    enforce_receptive_field: bool = True,
) -> Any:
    """
    Build a PyTorch ``CausalTCN`` for direct multi-horizon forecasting.
    Requires ``pip install -e ".[dl]"``.
    """
    if len(channels) != len(dilations):
        raise ValueError("channels and dilations must have the same length.")

    rf = compute_tcn_receptive_field(kernel_size=kernel_size, dilations=dilations, nb_stacks=1)
    if enforce_receptive_field and rf < lookback_hours:
        raise ValueError(
            f"TCN receptive field ({rf}h) is smaller than lookback_hours ({lookback_hours}h). "
            "Increase dilations or kernel_size to cover the full input history."
        )

    import torch
    import torch.nn as nn
    from torch.nn.utils.parametrizations import weight_norm

    class _CausalConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int, drop: float) -> None:
            super().__init__()
            self.pad = (k - 1) * dilation
            self.conv1 = weight_norm(nn.Conv1d(in_ch, out_ch, k, dilation=dilation))
            self.conv2 = weight_norm(nn.Conv1d(out_ch, out_ch, k, dilation=dilation))
            self.act = nn.ReLU()
            self.drop = nn.Dropout(drop)
            self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Strict left-only causal padding (no future frames ever enter kernel)
            h = nn.functional.pad(x, (self.pad, 0))
            h = self.drop(self.act(self.conv1(h)))
            h = nn.functional.pad(h, (self.pad, 0))
            h = self.drop(self.act(self.conv2(h)))
            return self.act(h + self.residual(x))

    class CausalTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.receptive_field = rf
            self.lookback_hours = lookback_hours
            self.horizon = horizon

            blocks = []
            in_ch = num_features
            for out_ch, d in zip(channels, dilations):
                blocks.append(_CausalConvBlock(in_ch, out_ch, kernel_size, d, dropout))
                in_ch = out_ch
            self.network = nn.Sequential(*blocks)
            self.head = nn.Linear(in_ch, horizon)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, lookback, num_features) -> Conv1d expects (batch, num_features, lookback)
            h = self.network(x.transpose(1, 2))
            return self.head(h[:, :, -1])

    return CausalTCN()


def create_lstm_model(
    *,
    num_features: int,
    horizon: int = 1,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
) -> Any:
    """Build a PyTorch multi-layer LSTM direct multi-horizon forecaster."""
    import torch
    import torch.nn as nn

    class LSTMForecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_size, horizon)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return LSTMForecaster()
