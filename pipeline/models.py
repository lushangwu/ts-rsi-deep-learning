"""Model architecture: DLinear + InputNormalizer(none/nlinear/revin_no_affine) + ResidualMLP (02 §2)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverageDecomposition(nn.Module):
    """Odd-kernel moving average with replication padding on both sides of the time axis.

    Implemented as a fixed banded linear operator so it is deterministic on CUDA (cumsum/avg_pool kernels
    have no deterministic CUDA implementation under torch.use_deterministic_algorithms(True)).
    """

    def __init__(self, kernel_size: int, seq_len: int = 96):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"moving_avg must be a positive odd integer, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.pad = (self.kernel_size - 1) // 2
        self.seq_len = int(seq_len)
        mat = torch.zeros(self.seq_len, self.seq_len, dtype=torch.float64)
        k = self.kernel_size
        for i in range(self.seq_len):
            for p in range(i, i + k):
                orig = min(max(p - self.pad, 0), self.seq_len - 1)  # replication padding index
                mat[i, orig] += 1.0 / float(k)
        self.register_buffer("ma_matrix", mat.to(torch.float32), persistent=True)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: [B, L, C]; out[b, i, c] = sum_j ma_matrix[i, j] * z[b, j, c]
        z_t = z.transpose(1, 2)  # [B, C, L]
        trend = torch.matmul(z_t, self.ma_matrix.transpose(0, 1)).transpose(1, 2)
        seasonal = z - trend
        return trend, seasonal


class InputNormalizer(nn.Module):
    """Sample-local input normalization and matching inverse (02 §2.3)."""

    VALID_MODES = ("none", "nlinear", "revin_no_affine")

    def __init__(self, mode: str):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"unknown norm_mode: {mode}")
        self.mode = mode

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any] | None]:
        # x: [B, L, C]
        if self.mode == "none":
            return x, None
        if self.mode == "nlinear":
            last = x[:, -1:, :]  # [B, 1, C], statistics from the same sample's own window only
            return x - last, {"last": last}
        # revin_no_affine: statistics over time dimension dim=1, per sample per variable
        mu = x.mean(dim=1, keepdim=True)
        var = torch.var(x, dim=1, keepdim=True, correction=0)
        sigma = torch.sqrt(var + 1e-5)
        return (x - mu) / sigma, {"mu": mu, "sigma": sigma}

    def inverse(self, forecast_z: torch.Tensor, ctx: dict[str, Any] | None) -> torch.Tensor:
        if self.mode == "none":
            return forecast_z
        assert ctx is not None
        if self.mode == "nlinear":
            return forecast_z + ctx["last"]
        return forecast_z * ctx["sigma"] + ctx["mu"]


class LinearBranch(nn.Module):
    """DLinear trend/seasonal branch: per-variable Linear(L -> H), shared or individual weights."""

    def __init__(self, seq_len: int, pred_len: int, n_vars: int, individual: bool):
        super().__init__()
        self.individual = bool(individual)
        self.n_vars = int(n_vars)
        if self.individual:
            self.layers = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_vars)])
        else:
            self.shared = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C] -> [B, H, C]
        if self.individual:
            outs = [layer(x[:, :, i]) for i, layer in enumerate(self.layers)]
            return torch.stack(outs, dim=2)
        return self.shared(x.transpose(1, 2)).transpose(1, 2)


class ResidualMLP(nn.Module):
    """Shallow residual MLP on the seasonal component, shared across variables (02 §2.4)."""

    def __init__(self, seq_len: int, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, seq_len)
        # zero-init last layer so the initial residual output is exactly zero
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, seasonal: torch.Tensor) -> torch.Tensor:
        # seasonal: [B, L, C] -> [B, C, L] -> MLP per variable -> [B, L, C]
        h = self.act(self.fc1(seasonal.transpose(1, 2)))
        h = self.drop(h)
        out = self.fc2(h)
        return out.transpose(1, 2)


class ForecastModel(nn.Module):
    """Unified forward order: normalize -> decomposition -> three branches -> single inverse."""

    def __init__(self, config: Any, seq_len: int = 96, pred_len: int = 96, n_vars: int = 7):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.n_vars = int(n_vars)
        self.moving_avg = int(config.moving_avg)
        self.individual = bool(config.individual)
        self.norm_mode = str(config.norm_mode)
        self.residual_mlp_hidden = int(config.residual_mlp_hidden)

        self.normalizer = InputNormalizer(self.norm_mode)
        self.decomposition = MovingAverageDecomposition(self.moving_avg, self.seq_len)
        self.trend_branch = LinearBranch(self.seq_len, self.pred_len, self.n_vars, self.individual)
        self.seasonal_branch = LinearBranch(self.seq_len, self.pred_len, self.n_vars, self.individual)
        self.residual_mlp: nn.Module | None = None
        if self.residual_mlp_hidden > 0:
            self.residual_mlp = ResidualMLP(self.seq_len, self.residual_mlp_hidden, float(config.residual_mlp_dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 96, 7] in global Train StandardScaler space
        z, ctx = self.normalizer(x)
        trend_z, seasonal_z = self.decomposition(z)
        forecast_z = self.trend_branch(trend_z) + self.seasonal_branch(seasonal_z)
        if self.residual_mlp is not None:
            forecast_z = forecast_z + self.residual_mlp(seasonal_z)
        return self.normalizer.inverse(forecast_z, ctx)


def build_model(config: Any, seq_len: int = 96, pred_len: int = 96, n_vars: int = 7) -> nn.Module:
    return ForecastModel(config, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
