"""Metrics computed in the global Train StandardScaler space."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

HORIZON_GROUPS: dict[str, tuple[int, int]] = {
    "h01_24": (0, 24),
    "h25_48": (24, 48),
    "h49_72": (48, 72),
    "h73_96": (72, 96),
}
HORIZON_ORDER = ["h01_24", "h25_48", "h49_72", "h73_96"]
VARIABLE_NAMES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
DISTRIBUTION_FIELDS = [
    "pred_mean",
    "pred_std",
    "target_mean",
    "target_std",
    "std_ratio",
    "mean_bias",
    "residual_std",
]
SEQ_LEN = 96
PRED_LEN = 96


class NonFiniteOutputError(ValueError):
    """Raised when model predictions contain NaN/Inf."""


@dataclass
class RunMetrics:
    mse: float
    mae: float
    horizon_groups: dict[str, dict[str, float]]
    variables: dict[str, dict[str, float]]
    forecast_distribution: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_run_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    variable_names: list[str] | None = None,
) -> RunMetrics:
    """Compute 01 §4 metrics from pred/target shaped [N, 96, 7] in standardized space."""
    var_names = list(variable_names) if variable_names is not None else list(VARIABLE_NAMES)
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")
    if pred.ndim != 3 or pred.shape[1:] != (PRED_LEN, len(var_names)):
        raise ValueError(f"expected [N,{PRED_LEN},{len(var_names)}], got {pred.shape}")
    if pred.shape[0] == 0:
        raise ValueError("empty prediction set")
    if not np.all(np.isfinite(pred)):
        raise NonFiniteOutputError("prediction contains NaN/Inf")
    if not np.all(np.isfinite(target)):
        raise ValueError("target contains NaN/Inf")

    diff = pred - target
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))

    horizon_groups: dict[str, dict[str, float]] = {}
    for key in HORIZON_ORDER:
        lo, hi = HORIZON_GROUPS[key]
        d = diff[:, lo:hi, :]
        horizon_groups[key] = {
            "mse": float(np.mean(d**2)),
            "mae": float(np.mean(np.abs(d))),
        }

    variables: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(var_names):
        d = diff[:, :, idx]
        variables[name] = {
            "mse": float(np.mean(d**2)),
            "mae": float(np.mean(np.abs(d))),
        }

    p = pred.reshape(-1)
    t = target.reshape(-1)
    r = diff.reshape(-1)
    pred_mean = float(np.mean(p))
    pred_std = float(np.std(p, ddof=0))
    target_mean = float(np.mean(t))
    target_std = float(np.std(t, ddof=0))
    forecast_distribution = {
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "target_mean": target_mean,
        "target_std": target_std,
        "std_ratio": float(pred_std / (target_std + 1e-8)),
        "mean_bias": float(np.mean(r)),
        "residual_std": float(np.std(r, ddof=0)),
    }

    return RunMetrics(
        mse=mse,
        mae=mae,
        horizon_groups=horizon_groups,
        variables=variables,
        forecast_distribution=forecast_distribution,
    )


def _average_metric_dict(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = list(dicts[0].keys())
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def average_metrics(metrics_list: list[RunMetrics]) -> RunMetrics:
    """Arithmetic mean of every metric field across three seeds."""
    if not metrics_list:
        raise ValueError("average_metrics requires at least one RunMetrics")
    hg = {k: _average_metric_dict([m.horizon_groups[k] for m in metrics_list]) for k in HORIZON_ORDER}
    vars_ = {
        v: _average_metric_dict([m.variables[v] for m in metrics_list]) for v in metrics_list[0].variables.keys()
    }
    fd = _average_metric_dict([m.forecast_distribution for m in metrics_list])
    return RunMetrics(
        mse=float(np.mean([m.mse for m in metrics_list])),
        mae=float(np.mean([m.mae for m in metrics_list])),
        horizon_groups=hg,
        variables=vars_,
        forecast_distribution=fd,
    )


def build_diagnostics(metrics: RunMetrics) -> dict:
    """Aggregated Diagnostics JSON structure used in Proposer/Meta context (03 §5.1)."""
    return {
        "mse": float(metrics.mse),
        "mae": float(metrics.mae),
        "horizon_groups": {
            g: {"mse": float(metrics.horizon_groups[g]["mse"]), "mae": float(metrics.horizon_groups[g]["mae"])}
            for g in HORIZON_ORDER
        },
        "variables": {
            v: {"mse": float(metrics.variables[v]["mse"]), "mae": float(metrics.variables[v]["mae"])}
            for v in VARIABLE_NAMES
            if v in metrics.variables
        },
        "forecast_distribution": {
            k: float(metrics.forecast_distribution[k]) for k in DISTRIBUTION_FIELDS
        },
    }


def metrics_from_dict(d: dict[str, Any]) -> RunMetrics:
    return RunMetrics(
        mse=float(d["mse"]),
        mae=float(d["mae"]),
        horizon_groups={k: {kk: float(vv) for kk, vv in v.items()} for k, v in d["horizon_groups"].items()},
        variables={k: {kk: float(vv) for kk, vv in v.items()} for k, v in d["variables"].items()},
        forecast_distribution={k: float(v) for k, v in d["forecast_distribution"].items()},
    )
