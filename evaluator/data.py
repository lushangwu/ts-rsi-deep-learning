"""ETTh1 data validation, split windows, scaler and calibration artifacts (01 §1-§3)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common.fs import REPO_ROOT, atomic_write_json, env_info, git_info, read_json, sha256_file, update_snapshot, utc_now_iso
from evaluator.config import ExperimentConfig

TARGET_SPLITS = ["train", "search", "meta_validation", "meta_audit", "model_audit", "test"]
EMBARGO_SPLITS = ["embargo_1", "embargo_2", "embargo_3"]
EXPECTED_WINDOW_COUNTS = {
    "train": 8449,
    "search": 1105,
    "meta_validation": 385,
    "meta_audit": 97,
    "model_audit": 625,
    "test": 2785,
}


@dataclass
class DatasetArtifacts:
    raw_values: np.ndarray          # [14400, 7] float64 original scale
    scaled_values: np.ndarray       # [14400, 7] float64 global scaler space
    scaler: Any                     # fitted StandardScaler
    windows: dict[str, np.ndarray]  # split -> target start indices t
    data_info: dict
    splits: dict[str, list[int]]
    variable_names: list[str] = field(default_factory=lambda: ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"])
    seq_len: int = 96
    pred_len: int = 96
    target_cols: list[str] = field(default_factory=list)


def expected_window_count(a: int, b: int, seq_len: int, pred_len: int) -> int:
    return max(0, (b - pred_len) - max(a, seq_len) + 1)


def build_split_windows(
    splits: dict[str, list[int]], seq_len: int = 96, pred_len: int = 96, use_rows: int = 14400
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Build target start indices and verify split/embargo contracts."""
    target_splits = [s for s in TARGET_SPLITS if s in splits]
    embargoes = [tuple(splits[e]) for e in EMBARGO_SPLITS if e in splits]
    windows: dict[str, np.ndarray] = {}
    embargo_checks: list[dict] = []
    for name in target_splits:
        a, b = int(splits[name][0]), int(splits[name][1])
        if a < 0 or b > use_rows or b <= a:
            raise ValueError(f"invalid split range {name}: [{a},{b})")
        start = max(a, seq_len)
        stop = b - pred_len + 1
        t = np.arange(start, stop, dtype=np.int64) if stop > start else np.zeros((0,), dtype=np.int64)
        # target interval [t, t+pred_len) must stay inside [a, b)
        if len(t) and (t.min() < a or (t + pred_len).max() > b):
            raise ValueError(f"split {name} windows out of range")
        # Embargo only constrains target intervals
        for (ea, eb) in embargoes:
            overlap = (t < eb) & (t + pred_len > ea)
            if np.any(overlap):
                raise ValueError(f"split {name} target intersects embargo [{ea},{eb})")
        windows[name] = t
        embargo_checks.append(
            {
                "split": name,
                "target_range": [a, b],
                "window_count": int(len(t)),
                "expected_window_count": int(expected_window_count(a, b, seq_len, pred_len)),
                "first_target_start": int(t[0]) if len(t) else None,
                "last_target_start": int(t[-1]) if len(t) else None,
                "targets_disjoint_from_embargo": True,
            }
        )
    return windows, embargo_checks


def _read_and_validate_csv(csv_path: Path, task: Any) -> tuple[np.ndarray, dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"data file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    expected_cols = [task.time_col] + list(task.target_cols)
    if list(df.columns) != expected_cols:
        raise ValueError(f"CSV columns mismatch: expected {expected_cols}, got {list(df.columns)}")
    total_rows_in_file = int(len(df))
    use_rows = int(task.use_rows)
    if total_rows_in_file < use_rows:
        raise ValueError(f"CSV has {total_rows_in_file} rows, need at least {use_rows}")
    df = df.iloc[:use_rows].copy()

    # timestamps: hourly increasing, unique
    try:
        ts = pd.to_datetime(df[task.time_col], errors="raise")
    except Exception as exc:
        raise ValueError(f"time column not parseable: {exc}") from exc
    if ts.isna().any():
        raise ValueError("time column contains missing values")
    if not ts.is_unique:
        raise ValueError("time column contains duplicate timestamps")
    diffs = ts.diff().dropna()
    if len(diffs) and not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("time column is not strictly increasing by 1 hour")
    if not ts.is_monotonic_increasing:
        raise ValueError("time column is not monotonic increasing")

    cols_values = {}
    for col in task.target_cols:
        s = df[col]
        if s.isna().any():
            raise ValueError(f"column {col} contains missing values (NaN/empty)")
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"column {col} contains non-numeric values")
        arr = numeric.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"column {col} contains non-finite values")
        cols_values[col] = arr
    values = np.stack([cols_values[c] for c in task.target_cols], axis=1)

    stat = os.stat(csv_path)
    download_date = pd.Timestamp(stat.st_mtime, unit="s").strftime("%Y-%m-%d")
    data_info = {
        "dataset": task.dataset,
        "source": "ETTh1.csv local snapshot (ETT-small hourly benchmark, Zhou et al. 2021)",
        "file": str(csv_path.relative_to(REPO_ROOT)).replace("\\", "/") if csv_path.is_relative_to(REPO_ROOT) else str(csv_path),
        "sha256": sha256_file(csv_path),
        "file_size_bytes": int(stat.st_size),
        "total_rows_in_file": total_rows_in_file,
        "rows_used": use_rows,
        "download_date": download_date,
        "columns": expected_cols,
        "time_start": str(ts.iloc[0]),
        "time_end": str(ts.iloc[-1]),
    }
    return values, data_info


def fit_scaler(raw_values: np.ndarray, fit_range: list[int] | tuple[int, int]) -> StandardScaler:
    a, b = int(fit_range[0]), int(fit_range[1])
    scaler = StandardScaler()
    scaler.fit(raw_values[a:b])
    return scaler


def validate_data_and_build_windows(
    config: ExperimentConfig,
    repo_root: str | Path = REPO_ROOT,
    write_snapshot: bool = True,
) -> DatasetArtifacts:
    """Complete 01 §1 checks, build split windows, fit formal scaler, persist snapshot fields."""
    repo_root = Path(repo_root)
    task = config.task
    csv_path = Path(config.paths.data_file)
    if not csv_path.is_absolute():
        csv_path = repo_root / csv_path
    raw_values, data_info = _read_and_validate_csv(csv_path, task)

    splits = {k: [int(v[0]), int(v[1])] for k, v in config.raw["splits"].items()}
    seq_len = int(task.seq_len)
    pred_len = int(task.pred_len)
    use_rows = int(task.use_rows)
    windows, embargo_checks = build_split_windows(splits, seq_len, pred_len, use_rows)
    for name, expected in EXPECTED_WINDOW_COUNTS.items():
        if name in windows and len(windows[name]) != expected:
            raise ValueError(f"window count mismatch for {name}: {len(windows[name])} != {expected}")

    fit_range = [int(config.scaler.fit_range[0]), int(config.scaler.fit_range[1])]
    scaler = fit_scaler(raw_values, fit_range)
    scaled_values = scaler.transform(raw_values).astype(np.float64)

    artifacts = DatasetArtifacts(
        raw_values=raw_values,
        scaled_values=scaled_values,
        scaler=scaler,
        windows=windows,
        data_info=data_info,
        splits=splits,
        variable_names=list(task.target_cols),
        seq_len=seq_len,
        pred_len=pred_len,
        target_cols=list(task.target_cols),
    )
    if write_snapshot:
        archive_dir = repo_root / config.paths.archive
        archive_dir.mkdir(parents=True, exist_ok=True)
        windows_path = archive_dir / "windows.json"
        atomic_write_json(
            windows_path,
            {
                "seq_len": seq_len,
                "pred_len": pred_len,
                "stride": int(task.stride),
                "splits": {k: {"target_range": v} for k, v in splits.items()},
                "windows": {name: [int(x) for x in arr] for name, arr in windows.items()},
                "counts": {name: int(len(arr)) for name, arr in windows.items()},
                "generated_at": utc_now_iso(),
            },
        )
        existing = read_json(archive_dir / "experiment_snapshot.json", default={}) or {}
        updates = {
            "schema_version": config.schema_version,
            "config": config.to_dict(),
            "config_source": "configs/experiment.yaml",
            "created_at": existing.get("created_at", utc_now_iso()),
            "updated_at": utc_now_iso(),
            "git": git_info(repo_root),
            "environment": env_info("ts-rsi"),
            "data": data_info,
            "splits": splits,
            "windows": {
                "file": "archive/windows.json",
                "file_sha256": sha256_file(windows_path),
                "counts": {name: int(len(arr)) for name, arr in windows.items()},
                "embargo_checks": embargo_checks,
            },
            "scaler": {
                "type": config.scaler.type,
                "fit_range": fit_range,
                "mean": [float(x) for x in scaler.mean_],
                "scale": [float(x) for x in scaler.scale_],
                "n_features": int(scaler.n_features_in_),
            },
        }
        update_snapshot(archive_dir, updates)
    return artifacts


def load_formal_artifacts(config: ExperimentConfig, repo_root: str | Path = REPO_ROOT) -> DatasetArtifacts:
    """Rebuild deterministic formal artifacts without re-writing the snapshot."""
    return validate_data_and_build_windows(config, repo_root=repo_root, write_snapshot=False)


def build_calibration_artifacts(config: ExperimentConfig, artifacts: DatasetArtifacts) -> DatasetArtifacts:
    """LR calibration artifacts: scaler fit on [0,7776), train_fit and calibration windows (01 §3)."""
    fit_a, fit_b = int(config.lr_calibration.fit_range[0]), int(config.lr_calibration.fit_range[1])
    cal_a, cal_b = int(config.lr_calibration.calibration_range[0]), int(config.lr_calibration.calibration_range[1])
    if fit_b != cal_a:
        raise ValueError("calibration ranges must be adjacent")
    scaler = fit_scaler(artifacts.raw_values, [fit_a, fit_b])
    scaled = scaler.transform(artifacts.raw_values).astype(np.float64)
    seq_len, pred_len = artifacts.seq_len, artifacts.pred_len
    # train_fit windows: targets fully inside [0, fit_b): t >= seq_len and t + pred_len <= fit_b
    tf_start = max(0, seq_len)
    tf_stop = fit_b - pred_len + 1
    train_fit = np.arange(tf_start, tf_stop, dtype=np.int64)
    cal_start = cal_a
    cal_stop = cal_b - pred_len + 1
    calibration = np.arange(cal_start, cal_stop, dtype=np.int64)
    if len(train_fit) == 0 or len(calibration) == 0:
        raise ValueError("empty calibration windows")
    return DatasetArtifacts(
        raw_values=artifacts.raw_values,
        scaled_values=scaled,
        scaler=scaler,
        windows={"train": train_fit, "calibration": calibration},
        data_info=dict(artifacts.data_info),
        splits={"train": [0, fit_b], "calibration": [cal_a, cal_b]},
        variable_names=list(artifacts.variable_names),
        seq_len=seq_len,
        pred_len=pred_len,
        target_cols=list(artifacts.target_cols),
    )


def dataset_arrays(artifacts: DatasetArtifacts, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return scaled (X, Y) arrays [N, 96, 7] for a split."""
    if split not in artifacts.windows:
        raise KeyError(f"unknown split: {split}")
    t = artifacts.windows[split]
    scaled = artifacts.scaled_values
    X = np.stack([scaled[i - artifacts.seq_len : i] for i in t], axis=0)
    Y = np.stack([scaled[i : i + artifacts.pred_len] for i in t], axis=0)
    return X, Y
