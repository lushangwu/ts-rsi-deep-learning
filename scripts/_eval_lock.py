"""Shared locked-model evaluation helpers for Model Audit and single-run Test."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from evaluator.metrics import average_metrics, metrics_from_dict
from evaluator.simple_baselines import compute_raw_scale_metrics, evaluate_simple_baseline


def _mean_raw(raw_list: list[dict]) -> dict:
    out = {
        "raw_mse": float(np.mean([r["raw_mse"] for r in raw_list])),
        "raw_mae": float(np.mean([r["raw_mae"] for r in raw_list])),
        "variables": {},
    }
    for v in raw_list[0]["variables"].keys():
        out["variables"][v] = {
            "raw_mse": float(np.mean([r["variables"][v]["raw_mse"] for r in raw_list])),
            "raw_mae": float(np.mean([r["variables"][v]["raw_mae"] for r in raw_list])),
        }
    return out


def evaluate_locked_models(lock: dict, split: str, artifacts: Any, evaluator: Any) -> dict:
    """Evaluate Baseline and A/B/C locked seed-0/1/2 checkpoints on a split (standardized + raw report metrics)."""
    cache: dict[tuple[str, int], dict] = {}
    target = evaluator.split_arrays(split)[1]

    def eval_one(ckpt_path: str, config_hash: str, seed: int) -> dict:
        key = (ckpt_path, int(seed))
        if key in cache:
            return cache[key]
        ckpt_obj = SimpleNamespace(config_hash=config_hash, seed=int(seed), checkpoint_path=ckpt_path)
        metrics, pred, info = evaluator.evaluate_checkpoint_with_predictions(ckpt_obj, split)
        raw = compute_raw_scale_metrics(pred, target, artifacts.scaler, variable_names=artifacts.variable_names)
        res = {
            "checkpoint_path": ckpt_path,
            "seed": int(seed),
            "standardized": metrics.to_dict(),
            "raw": raw,
            "eval_seconds": float(info.get("eval_seconds", 0.0)),
        }
        cache[key] = res
        return res

    def build_entry(config_id: str, config_hash: str, checkpoints: dict, sources: list[str]) -> dict:
        seeds = {}
        metrics_list = []
        raw_list = []
        for seed_key in ("0", "1", "2"):
            path = checkpoints.get(seed_key) or checkpoints.get(int(seed_key))
            r = eval_one(path, config_hash, int(seed_key))
            seeds[seed_key] = r
            metrics_list.append(metrics_from_dict(r["standardized"]))
            raw_list.append(r["raw"])
        mean_m = average_metrics(metrics_list)
        return {
            "config_id": config_id,
            "config_hash": config_hash,
            "sources": sources,
            "seeds": seeds,
            "mean_standardized": mean_m.to_dict(),
            "mean_raw": _mean_raw(raw_list),
        }

    models: dict[str, dict] = {}
    baseline = lock["baseline"]
    models["baseline"] = build_entry(baseline["config_id"], baseline["config_hash"], baseline["checkpoints"], ["baseline"])
    for g in ("A", "B", "C"):
        gd = lock["groups"][g]
        models[g] = build_entry(gd["best_config_id"], gd["best_config_hash"], gd["checkpoints"], [g])
        models[g]["model_promoted"] = bool(gd["model_promoted"])
        models[g]["best_source"] = gd["best_source"]

    simple = {}
    for name in ("last_value", "seasonal_naive_24"):
        r = evaluate_simple_baseline(name, split, artifacts.scaler, artifacts)
        simple[name] = {"metrics": r.metrics.to_dict(), "raw_metrics": r.raw_metrics}
    return {
        "split": split,
        "models": models,
        "simple_baselines": simple,
        "unique_checkpoints_evaluated": len(cache),
        "dedup_note": "Identical checkpoints shared across entries are evaluated once and reused for annotations.",
    }


def format_overall_line(label: str, metrics: dict) -> str:
    return f"{label}: MSE={metrics['mse']:.6f} MAE={metrics['mae']:.6f}"
