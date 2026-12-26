"""`make baseline`: train Baseline (seeds 0/1/2), record metrics/profiling and snapshot blocks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import atomic_write_json, read_json, sha256_file, update_snapshot, utc_now_iso
from evaluator.config import load_default_config
from evaluator.data import load_formal_artifacts
from evaluator.evaluator import Evaluator
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools, config_pools_to_dict
from loop.events import EventLogger
from loop.search import RealTrainer, run_baseline
from scripts._common import frozen_file_hashes


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    out_path = adir / "baseline.json"
    if out_path.exists():
        print("baseline.json already exists (skipping)")
        return 0
    lr_path = adir / "lr_calibration.json"
    if not lr_path.exists():
        print("missing archive/lr_calibration.json; run make calibrate-lr first")
        return 1
    lr = float(read_json(lr_path)["selected_lr"])
    artifacts = load_formal_artifacts(cfg)
    pools = build_config_pools(cfg)
    budget = BudgetTracker(cfg, adir)
    events = EventLogger(adir)
    evaluator = Evaluator(artifacts)
    trainer = RealTrainer(cfg.training, cfg.determinism)
    profiling: list[dict] = []
    best = run_baseline(
        cfg,
        artifacts,
        lr,
        trainer=trainer,
        evaluator=evaluator,
        budget=budget,
        events=events,
        archive_dir=adir,
        pools=pools,
        profiling_out=profiling,
    )
    print(f"baseline {best.config.config_id}: mean search MSE={best.mean_metrics.mse:.6f} MAE={best.mean_metrics.mae:.6f}")
    for s in sorted(best.per_seed_metrics):
        m = best.per_seed_metrics[s]
        print(f"  seed {s}: MSE={m.mse:.6f} MAE={m.mae:.6f}")

    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    epoch_seconds_all = [x for p in profiling for x in p["epoch_seconds"]]
    avg_epoch = sum(epoch_seconds_all) / len(epoch_seconds_all) if epoch_seconds_all else None
    avg_eval = sum(p["eval_seconds"] for p in profiling) / len(profiling) if profiling else None
    peak_mem = max((p["peak_gpu_memory_mb"] for p in profiling), default=0.0)
    n_params = profiling[0]["n_params"] if profiling else None
    total_fits = int(cfg.budget.max_total_model_fits)
    est_total_minutes = (avg_epoch * float(cfg.training.epochs) * total_fits / 60.0) if avg_epoch else None
    profiling_summary = {
        "device": device,
        "epoch_seconds_mean": avg_epoch,
        "training_wall_seconds_per_fit_mean": (
            sum(p["wall_seconds"] for p in profiling) / len(profiling) if profiling else None
        ),
        "peak_gpu_memory_mb": peak_mem,
        "n_params": n_params,
        "search_inference_seconds_mean": avg_eval,
        "search_inference_windows": len(artifacts.windows["search"]),
        "planned_total_fits": total_fits,
        "estimated_total_train_minutes": est_total_minutes,
        "budget_llm_calls": int(cfg.budget.max_llm_calls),
        "per_fit": profiling,
        "recorded_at": utc_now_iso(),
    }
    baseline_out = {
        "config": best.config.to_log_dict(),
        "lr": lr,
        "seeds": [int(s) for s in sorted(best.per_seed_metrics)],
        "per_seed": {
            str(s): {
                "metrics": best.per_seed_metrics[s].to_dict(),
                "checkpoint_path": best.checkpoints[s],
                "run_id": f"baseline_{best.config.config_id}__seed{s}__{best.config.config_hash[:12]}",
            }
            for s in sorted(best.per_seed_metrics)
        },
        "mean_metrics": best.mean_metrics.to_dict(),
        "profiling": profiling_summary,
        "created_at": utc_now_iso(),
    }
    atomic_write_json(out_path, baseline_out)

    # Snapshot: pools, all 72 config hashes, frozen files, determinism, seeds, budget, profiling
    all_entries = [{"config_id": c.config_id, "config_hash": c.config_hash} for c in pools.all_configs]
    update_snapshot(
        adir,
        {
            "updated_at": utc_now_iso(),
            "lr": lr,
            "training_seeds": [int(s) for s in cfg.training.seeds],
            "determinism": cfg.training and dict(cfg.determinism.__dict__),
            "budget": dict(cfg.budget.__dict__),
            "frozen_files": frozen_file_hashes(),
            "config_space": {
                "total": len(pools.all_configs),
                "baseline": {"config_id": pools.baseline.config_id, "config_hash": pools.baseline.config_hash},
                "all_configs": all_entries,
                "pools": {
                    "meta_validation": [c.config_id for c in pools.meta_validation],
                    "meta_audit": [c.config_id for c in pools.meta_audit],
                    "search_pool": [c.config_id for c in pools.search_pool],
                },
                "bank_seed": pools.bank_seed,
            },
            "baseline": {
                "config_id": best.config.config_id,
                "config_hash": best.config.config_hash,
                "checkpoints": {str(k): v for k, v in sorted(best.checkpoints.items())},
                "mean_search_metrics": {
                    "mse": best.mean_metrics.mse,
                    "mae": best.mean_metrics.mae,
                    "horizon_groups": best.mean_metrics.horizon_groups,
                    "variables": best.mean_metrics.variables,
                    "forecast_distribution": best.mean_metrics.forecast_distribution,
                },
                "file": "archive/baseline.json",
                "file_sha256": sha256_file(out_path),
            },
            "profiling": profiling_summary,
        },
    )
    print(f"profiling: device={device} avg_epoch={avg_epoch:.3f}s peak_mem={peak_mem:.1f}MB n_params={n_params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
