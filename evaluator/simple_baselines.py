"""Untrained simple baselines (Last Value, Seasonal Naive 24h) and raw-scale report metrics (01 §4.1-4.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from evaluator.data import DatasetArtifacts, dataset_arrays
from evaluator.metrics import RunMetrics, compute_run_metrics

SIMPLE_BASELINE_NAMES = ("last_value", "seasonal_naive_24")
SEASONAL_PERIOD = 24
SEQ_LEN = 96
PRED_LEN = 96


@dataclass
class SimpleBaselineResult:
    name: str
    split: str
    metrics: RunMetrics
    raw_metrics: dict


def predict_simple_baseline(name: str, input_window: np.ndarray) -> np.ndarray:
    """Single-window formula (01 §4.1). Accepts only [96,7] and returns [96,7]."""
    x = np.asarray(input_window)
    if x.ndim != 2 or x.shape != (SEQ_LEN, 7):
        raise ValueError(f"predict_simple_baseline expects a single [96,7] window, got {x.shape}")
    return predict_simple_baseline_array(name, x[None, :, :])[0]


def predict_simple_baseline_array(name: str, X: np.ndarray) -> np.ndarray:
    """Batch formulas: last_value repeats X[95]; seasonal_naive_24 tiles X[72:96] four times."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (SEQ_LEN, 7):
        raise ValueError(f"predict_simple_baseline_array expects [N,96,7], got {X.shape}")
    if name == "last_value":
        return np.repeat(X[:, 95:96, :], PRED_LEN, axis=1).astype(np.float64)
    if name == "seasonal_naive_24":
        idx = 72 + (np.arange(PRED_LEN) % SEASONAL_PERIOD)
        return X[:, idx, :].astype(np.float64)
    raise ValueError(f"unknown simple baseline: {name}")


def evaluate_simple_baseline(name: str, split: str, scaler: Any, artifacts: DatasetArtifacts) -> SimpleBaselineResult:
    """Evaluate an untrained baseline on a split in global Train StandardScaler space."""
    if split not in ("search", "model_audit", "test"):
        raise ValueError("simple baselines are reported only on search/model_audit/test splits")
    X, Y = dataset_arrays(artifacts, split)
    pred = predict_simple_baseline_array(name, X)
    metrics = compute_run_metrics(pred, Y, artifacts.variable_names)
    raw = compute_raw_scale_metrics(pred, Y, scaler, variable_names=artifacts.variable_names)
    return SimpleBaselineResult(name=name, split=split, metrics=metrics, raw_metrics=raw)


def compute_raw_scale_metrics(
    pred_scaled: np.ndarray,
    target_scaled: np.ndarray,
    scaler: Any,
    variable_names: list[str] | None = None,
) -> dict:
    """Inverse-transform predictions/targets and compute original-scale MSE/MAE (report only)."""
    pred_scaled = np.asarray(pred_scaled, dtype=np.float64)
    target_scaled = np.asarray(target_scaled, dtype=np.float64)
    if pred_scaled.shape != target_scaled.shape or pred_scaled.ndim != 3:
        raise ValueError("pred_scaled and target_scaled must have identical [N,96,7] shapes")
    n, h, c = pred_scaled.shape
    if c != len(scaler.mean_):
        raise ValueError("feature dimension mismatch with scaler")
    names = list(variable_names) if variable_names is not None else ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    if len(names) != c:
        raise ValueError("variable_names length mismatch")
    pred_raw = scaler.inverse_transform(pred_scaled.reshape(-1, c)).reshape(n, h, c)
    target_raw = scaler.inverse_transform(target_scaled.reshape(-1, c)).reshape(n, h, c)
    diff = pred_raw - target_raw
    out = {
        "raw_mse": float(np.mean(diff**2)),
        "raw_mae": float(np.mean(np.abs(diff))),
        "variables": {},
    }
    for idx, name in enumerate(names):
        d = diff[:, :, idx]
        out["variables"][name] = {
            "raw_mse": float(np.mean(d**2)),
            "raw_mae": float(np.mean(np.abs(d))),
        }
    return out
