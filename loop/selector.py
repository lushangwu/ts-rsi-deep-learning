"""Seed-0 screening and three-seed promotion selector (02 §4). Uses Decimal for exact thresholds."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from evaluator.metrics import RunMetrics

DEC_ZERO = Decimal("0")
DEC_ONE = Decimal("1")
DEC_100 = Decimal("100")
MSE_TIE_EPS = Decimal("1e-6")


def _d(x: float) -> Decimal:
    return Decimal(str(float(x)))


def _pct_threshold(pct_value: float) -> Decimal:
    return Decimal(str(float(pct_value))) / DEC_100


def screening_decision(cand_seed0: RunMetrics, best_seed0: RunMetrics, config: Any) -> dict:
    """02 §4.1 seed-0 screening relative to the current Best's seed 0."""
    min_gain = _pct_threshold(config.selector.seed0.min_mse_gain_pct)
    max_mae_reg = _pct_threshold(config.selector.seed0.max_mae_regression_pct)
    best_mse = _d(best_seed0.mse)
    cand_mse = _d(cand_seed0.mse)
    best_mae = _d(best_seed0.mae)
    cand_mae = _d(cand_seed0.mae)
    gain = (best_mse - cand_mse) / max(best_mse, Decimal("1e-12"))
    mae_reg = (cand_mae - best_mae) / max(best_mae, Decimal("1e-12"))
    cond_gain = gain >= min_gain
    cond_mae = mae_reg <= max_mae_reg
    passed = bool(cond_gain and cond_mae)
    reasons = []
    if not cond_gain:
        reasons.append("mse_gain_below_threshold")
    if not cond_mae:
        reasons.append("mae_regression_above_threshold")
    return {
        "mse_gain": float(gain),
        "mae_regression": float(mae_reg),
        "mse_gain_pct": float(gain * DEC_100),
        "mae_regression_pct": float(mae_reg * DEC_100),
        "min_mse_gain_pct": float(config.selector.seed0.min_mse_gain_pct),
        "max_mae_regression_pct": float(config.selector.seed0.max_mae_regression_pct),
        "cond_mse_gain": bool(cond_gain),
        "cond_mae_regression": bool(cond_mae),
        "passed": passed,
        "reason": None if passed else ";".join(reasons),
    }


def promotion_decision(
    cand_per_seed: dict[int, RunMetrics],
    cand_mean: RunMetrics,
    best_per_seed: dict[int, RunMetrics],
    best_mean: RunMetrics,
    config: Any,
) -> dict:
    """02 §4.2 three-seed promotion vs the current Best."""
    sel = config.selector.promotion
    min_gain = _pct_threshold(sel.min_mean_mse_gain_pct)
    max_mae_reg = _pct_threshold(sel.max_mean_mae_regression_pct)
    max_group_reg = _pct_threshold(sel.max_horizon_group_regression_pct)
    min_wins = int(sel.min_same_seed_mse_wins)

    best_mse = _d(best_mean.mse)
    cand_mse = _d(cand_mean.mse)
    best_mae = _d(best_mean.mae)
    cand_mae = _d(cand_mean.mae)
    mean_gain = (best_mse - cand_mse) / max(best_mse, Decimal("1e-12"))
    mean_mae_reg = (cand_mae - best_mae) / max(best_mae, Decimal("1e-12"))

    # same-seed pairing (strictly better MSE)
    seeds = sorted(set(cand_per_seed.keys()) & set(best_per_seed.keys()))
    wins = 0
    per_seed_wins: dict[str, bool] = {}
    for s in seeds:
        win = _d(cand_per_seed[s].mse) < _d(best_per_seed[s].mse)
        per_seed_wins[str(s)] = bool(win)
        if win:
            wins += 1

    # horizon-group regression on 3-seed mean MSE
    group_reg: dict[str, float] = {}
    group_ok: dict[str, bool] = {}
    for g in ["h01_24", "h25_48", "h49_72", "h73_96"]:
        bm = _d(best_mean.horizon_groups[g]["mse"])
        cm = _d(cand_mean.horizon_groups[g]["mse"])
        reg = (cm - bm) / max(bm, Decimal("1e-12"))
        group_reg[g] = float(reg)
        group_ok[g] = bool(reg <= max_group_reg)

    conds = {
        "mean_mse_gain": bool(mean_gain >= min_gain),
        "mean_mae_regression": bool(mean_mae_reg <= max_mae_reg),
        "same_seed_wins": bool(wins >= min_wins),
        "horizon_groups": bool(all(group_ok.values())),
    }
    passed = all(conds.values())
    reasons = [k for k, v in conds.items() if not v]
    return {
        "passed": passed,
        "conditions": conds,
        "reason": "keep_current_best" if not passed else None,
        "failed_conditions": reasons,
        "mean_mse_gain": float(mean_gain),
        "mean_mae_regression": float(mean_mae_reg),
        "mean_mse_gain_pct": float(mean_gain * DEC_100),
        "mean_mae_regression_pct": float(mean_mae_reg * DEC_100),
        "same_seed_mse_wins": int(wins),
        "min_same_seed_mse_wins": min_wins,
        "per_seed_wins": per_seed_wins,
        "horizon_group_regression": group_reg,
        "horizon_group_ok": group_ok,
    }


def lr_tie_break(results: list[dict], tol: float = 1e-6) -> dict:
    """LR calibration selection: lowest MSE, ties within 1e-6 -> lower MAE -> smaller LR."""
    if not results:
        raise ValueError("no calibration results")
    min_mse = min(float(r["mse"]) for r in results)
    tied = [r for r in results if abs(float(r["mse"]) - min_mse) <= tol]
    min_mae = min(float(r["mae"]) for r in tied)
    tied = [r for r in tied if abs(float(r["mae"]) - min_mae) <= tol]
    return min(tied, key=lambda r: float(r["lr"]))
