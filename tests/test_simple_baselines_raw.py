"""Simple baselines (Last Value, Seasonal Naive 24h), raw-scale metrics and data-boundary tests."""
from __future__ import annotations

import numpy as np
import pytest

from evaluator.data import dataset_arrays
from evaluator.simple_baselines import (
    compute_raw_scale_metrics,
    evaluate_simple_baseline,
    predict_simple_baseline,
    predict_simple_baseline_array,
)
from tests.helpers import ROOT


def test_simple_baseline_formulas_exact():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 96, 7))
    last = predict_simple_baseline_array("last_value", X)
    assert last.shape == (3, 96, 7)
    for j in range(96):
        np.testing.assert_array_equal(last[:, j, :], X[:, 95, :])
    seas = predict_simple_baseline_array("seasonal_naive_24", X)
    for j in range(96):
        np.testing.assert_array_equal(seas[:, j, :], X[:, 72 + (j % 24), :])
    # single window API matches and rejects batch
    np.testing.assert_array_equal(predict_simple_baseline("last_value", X[0]), last[0])
    np.testing.assert_array_equal(predict_simple_baseline("seasonal_naive_24", X[0]), seas[0])
    with pytest.raises(ValueError):
        predict_simple_baseline("last_value", X)
    with pytest.raises(ValueError):
        predict_simple_baseline("seasonal_naive_24", X[0, :, :6])
    with pytest.raises(ValueError):
        predict_simple_baseline("unknown", X[0])


def test_simple_baseline_evaluation_and_json_log_isolation(cfg, artifacts, tmp_path):
    res = evaluate_simple_baseline("last_value", "search", artifacts.scaler, artifacts)
    assert res.name == "last_value" and res.split == "search"
    X, Y = dataset_arrays(artifacts, "search")
    P = predict_simple_baseline_array("last_value", X)
    assert res.metrics.mse == pytest.approx(float(np.mean((P - Y) ** 2)), rel=1e-12)
    assert "raw_mse" in res.raw_metrics and "variables" in res.raw_metrics
    res2 = evaluate_simple_baseline("seasonal_naive_24", "search", artifacts.scaler, artifacts)
    assert res2.metrics.mse != res.metrics.mse
    # simple baselines only reported on search/model_audit/test
    with pytest.raises(ValueError):
        evaluate_simple_baseline("last_value", "meta_validation", artifacts.scaler, artifacts)


def test_raw_scale_metrics_manual_equivalence(cfg, artifacts):
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(4, 96, 7))
    target = rng.normal(size=(4, 96, 7))
    scaler = artifacts.scaler
    out = compute_raw_scale_metrics(pred, target, scaler, variable_names=artifacts.variable_names)
    p_raw = scaler.inverse_transform(pred.reshape(-1, 7)).reshape(4, 96, 7)
    t_raw = scaler.inverse_transform(target.reshape(-1, 7)).reshape(4, 96, 7)
    diff = p_raw - t_raw
    assert out["raw_mse"] == pytest.approx(float(np.mean(diff**2)), rel=1e-12)
    assert out["raw_mae"] == pytest.approx(float(np.mean(np.abs(diff))), rel=1e-12)
    for idx, name in enumerate(artifacts.variable_names):
        d = diff[:, :, idx]
        assert out["variables"][name]["raw_mse"] == pytest.approx(float(np.mean(d**2)), rel=1e-12)
        assert out["variables"][name]["raw_mae"] == pytest.approx(float(np.mean(np.abs(d))), rel=1e-12)


def test_raw_metrics_never_in_evidence_or_context(cfg, tmp_path):
    from evaluator.metrics import build_diagnostics
    from loop.config_space import make_config
    from loop.policy import build_policy_context
    from meta_rsi.agent_store import ensure_agent_v0000
    from tests.helpers import make_metrics

    versions = tmp_path / "versions"
    archive = tmp_path / "archive"
    agent = ensure_agent_v0000(versions_dir=versions, archive_dir=archive, config=cfg, repo_root=ROOT)
    shortlist = [make_config(9, False, "none", 0)]
    context = build_policy_context(
        agent,
        best_diagnostics=build_diagnostics(make_metrics(0.5)),
        last_diagnostics=None,
        memory_events=[],
        shortlist=shortlist,
        budget_remaining={"llm_calls_remaining": 100},
        split_name="search",
    )
    allowed_prefixes = (
        "best.search_",
        "best.horizon_groups.",
        "best.variables.",
        "best.forecast_distribution.",
        "last.",
    )
    for key in context["evidence_values"].keys():
        assert key.startswith(allowed_prefixes), key
        assert "raw" not in key and "naive" not in key
    dumped = str(context).lower()
    assert "last_value" not in dumped and "seasonal_naive" not in dumped
    assert "raw_mse" not in dumped and "raw_scale" not in dumped


def test_simple_baselines_not_in_config_space(cfg):
    from loop.config_space import all_model_configs

    ids = {c.config_id for c in all_model_configs(cfg)}
    assert "last_value" not in ids and "seasonal_naive_24" not in ids
    assert len(ids) == 72
