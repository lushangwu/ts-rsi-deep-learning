"""Data validation, split/Embargo, scaler and metric contract tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluator.data import (
    EXPECTED_WINDOW_COUNTS,
    build_calibration_artifacts,
    build_split_windows,
    dataset_arrays,
    fit_scaler,
)
from evaluator.metrics import (
    DISTRIBUTION_FIELDS,
    HORIZON_ORDER,
    VARIABLE_NAMES,
    NonFiniteOutputError,
    build_diagnostics,
    compute_run_metrics,
)
from tests.helpers import ROOT


def test_windows_counts_and_embargo_contract(cfg, artifacts):
    assert {k: len(v) for k, v in artifacts.windows.items()} == EXPECTED_WINDOW_COUNTS
    splits = artifacts.splits
    emb = [splits["embargo_1"], splits["embargo_2"], splits["embargo_3"]]
    for name, t in artifacts.windows.items():
        assert t.min() - 96 >= 0
        assert t.min() >= splits[name][0]
        assert (t + 96).max() <= splits[name][1]
        for ea, eb in emb:
            overlap = (t < eb) & (t + 96 > ea)
            assert not np.any(overlap), f"{name} target overlaps embargo"
    # Meta-Validation first input window may include historical values from Embargo-1 (allowed by spec)
    mv_first_t = int(artifacts.windows["meta_validation"][0])
    assert mv_first_t == 9936
    assert mv_first_t - 96 < 9936 and mv_first_t - 96 < splits["embargo_1"][1]
    # formula check for every target split
    for name in EXPECTED_WINDOW_COUNTS:
        a, b = splits[name]
        expected = max(0, (b - 96) - max(a, 96) + 1)
        assert len(artifacts.windows[name]) == expected


def test_windows_builder_rejects_embargo_conflict():
    splits = {
        "train": [0, 144],
        "search": [144, 336],
        "embargo_1": [240, 336],
        "meta_validation": [336, 528],
    }
    with pytest.raises(ValueError):
        build_split_windows(splits, 96, 96, 600)


def test_data_columns_time_missing_are_checked(tmp_path, cfg):
    import copy

    from evaluator.config import load_experiment_config
    from evaluator.data import validate_data_and_build_windows

    src = pd.read_csv(ROOT / "data_private" / "ETTh1.csv").iloc[:400].copy()
    base = tmp_path / "ok.csv"
    src.to_csv(base, index=False)
    cfg2 = copy.deepcopy(cfg)
    cfg2.task = copy.deepcopy(cfg.task)
    cfg2.task.use_rows = 400
    cfg2.paths = copy.deepcopy(cfg.paths)
    cfg2.paths.data_file = str(base)

    # bad columns
    bad = src.rename(columns={"OT": "OT2"})
    p = tmp_path / "badcol.csv"
    bad.to_csv(p, index=False)
    cfg3 = copy.deepcopy(cfg2)
    cfg3.paths.data_file = str(p)
    with pytest.raises(ValueError, match="columns"):
        validate_data_and_build_windows(cfg3, write_snapshot=False)

    # missing value
    bad = src.copy()
    bad.loc[10, "OT"] = np.nan
    p = tmp_path / "nan.csv"
    bad.to_csv(p, index=False)
    cfg4 = copy.deepcopy(cfg2)
    cfg4.paths.data_file = str(p)
    with pytest.raises(ValueError, match="missing"):
        validate_data_and_build_windows(cfg4, write_snapshot=False)

    # duplicate timestamp
    bad = src.copy()
    bad.loc[11, "date"] = bad.loc[10, "date"]
    p = tmp_path / "dup.csv"
    bad.to_csv(p, index=False)
    cfg5 = copy.deepcopy(cfg2)
    cfg5.paths.data_file = str(p)
    with pytest.raises(ValueError):
        validate_data_and_build_windows(cfg5, write_snapshot=False)


def test_scaler_fit_only_on_train_8640(cfg, artifacts):
    raw = artifacts.raw_values
    scaler = artifacts.scaler
    np.testing.assert_allclose(scaler.mean_, raw[:8640].mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.scale_, raw[:8640].std(axis=0, ddof=0), rtol=1e-12, atol=1e-12)
    # replacing validation/test values never changes mean/scale
    raw_mod = raw.copy()
    raw_mod[8640:] = raw_mod[8640:] * 3.0 + 100.0
    scaler2 = fit_scaler(raw_mod, [0, 8640])
    np.testing.assert_allclose(scaler2.mean_, scaler.mean_, rtol=0, atol=0)
    np.testing.assert_allclose(scaler2.scale_, scaler.scale_, rtol=0, atol=0)
    # different fit range would change stats, confirming range matters
    scaler3 = fit_scaler(raw, [0, 14400])
    assert not np.allclose(scaler3.mean_, scaler.mean_)
    # scaled values are global transform
    np.testing.assert_allclose(artifacts.scaled_values[:8640], scaler.transform(raw[:8640]), rtol=1e-12, atol=1e-12)


def test_calibration_artifacts_ranges(cfg, artifacts):
    cal = build_calibration_artifacts(cfg, artifacts)
    assert len(cal.windows["train"]) == 7585
    assert len(cal.windows["calibration"]) == 769
    assert int(cal.windows["train"][0]) == 96 and int(cal.windows["train"][-1]) == 7680
    assert int(cal.windows["calibration"][0]) == 7776 and int(cal.windows["calibration"][-1]) == 8544
    raw = artifacts.raw_values
    np.testing.assert_allclose(cal.scaler.mean_, raw[:7776].mean(axis=0), rtol=1e-12, atol=1e-12)
    # calibration targets do not leak into train_fit
    assert (cal.windows["train"] + 96).max() <= 7776


def test_metrics_formulas_and_distribution():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(3, 96, 7))
    target = rng.normal(size=(3, 96, 7))
    m = compute_run_metrics(pred, target)
    diff = pred - target
    assert m.mse == pytest.approx(float(np.mean(diff**2)), rel=1e-12)
    assert m.mae == pytest.approx(float(np.mean(np.abs(diff))), rel=1e-12)
    assert list(m.horizon_groups.keys()) == HORIZON_ORDER
    for key, (lo, hi) in {"h01_24": (0, 24), "h25_48": (24, 48), "h49_72": (48, 72), "h73_96": (72, 96)}.items():
        assert m.horizon_groups[key]["mse"] == pytest.approx(float(np.mean(diff[:, lo:hi, :] ** 2)))
        assert m.horizon_groups[key]["mae"] == pytest.approx(float(np.mean(np.abs(diff[:, lo:hi, :]))))
    assert list(m.variables.keys()) == VARIABLE_NAMES
    for idx, v in enumerate(VARIABLE_NAMES):
        assert m.variables[v]["mse"] == pytest.approx(float(np.mean(diff[:, :, idx] ** 2)))
    fd = m.forecast_distribution
    assert list(fd.keys()) == DISTRIBUTION_FIELDS
    p = pred.reshape(-1)
    t = target.reshape(-1)
    r = diff.reshape(-1)
    assert fd["pred_std"] == pytest.approx(float(np.std(p, ddof=0)))
    assert fd["target_std"] == pytest.approx(float(np.std(t, ddof=0)))
    assert fd["residual_std"] == pytest.approx(float(np.std(r, ddof=0)))
    assert fd["std_ratio"] == pytest.approx(fd["pred_std"] / (fd["target_std"] + 1e-8))
    assert fd["mean_bias"] == pytest.approx(float(np.mean(r)))
    # diagnostics schema
    diag = build_diagnostics(m)
    assert set(diag.keys()) == {"mse", "mae", "horizon_groups", "variables", "forecast_distribution"}
    assert list(diag["horizon_groups"].keys()) == HORIZON_ORDER
    assert list(diag["variables"].keys()) == VARIABLE_NAMES
    assert list(diag["forecast_distribution"].keys()) == DISTRIBUTION_FIELDS


def test_non_finite_prediction_rejected():
    pred = np.zeros((2, 96, 7))
    pred[0, 0, 0] = np.nan
    target = np.zeros((2, 96, 7))
    with pytest.raises(NonFiniteOutputError):
        compute_run_metrics(pred, target)


def test_dataset_arrays_shapes(artifacts):
    X, Y = dataset_arrays(artifacts, "search")
    assert X.shape == (1105, 96, 7) and Y.shape == (1105, 96, 7)
    t = int(artifacts.windows["search"][0])
    np.testing.assert_allclose(X[0], artifacts.scaled_values[t - 96 : t])
    np.testing.assert_allclose(Y[0], artifacts.scaled_values[t : t + 96])
