"""`make prepare-meta-bank`: build 12/6/53 pools, train 12 Meta-Validation seed0 runs and seal metrics."""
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
from pipeline.train import load_model_from_checkpoint, predict_array
from evaluator.metrics import compute_run_metrics


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    bank_path = adir / "meta_bank.json"
    if bank_path.exists():
        bank = read_json(bank_path)
        if all(e.get("seed0_metrics") for e in bank.get("meta_validation", [])) and bank.get(
            "baseline_benchmark_metrics", {}
        ).get("meta_validation"):
            print("meta_bank.json already prepared (skipping)")
            return 0
    lr_path = adir / "lr_calibration.json"
    baseline_path = adir / "baseline.json"
    if not lr_path.exists() or not baseline_path.exists():
        print("missing lr_calibration.json or baseline.json; run calibrate-lr and baseline first")
        return 1
    lr = float(read_json(lr_path)["selected_lr"])
    baseline_json = read_json(baseline_path)
    artifacts = load_formal_artifacts(cfg)
    pools = build_config_pools(cfg)
    budget = BudgetTracker(cfg, adir)
    events = EventLogger(adir)
    evaluator = Evaluator(artifacts)

    bank = config_pools_to_dict(pools)
    bank["meta_validation"] = [
        {**e, "seed0_metrics": None, "checkpoint_path": None, "run_id": None, "sealed_at": None} for e in bank["meta_validation"]
    ]
    bank["meta_audit"] = [
        {**e, "seed0_metrics": None, "checkpoint_path": None, "run_id": None, "sealed_at": None} for e in bank["meta_audit"]
    ]
    bank["baseline_benchmark_metrics"] = {"meta_validation": None, "meta_audit": None}
    bank["created_at"] = utc_now_iso()

    # Baseline seed0 evaluated on meta_validation (no fit; reuses baseline checkpoint)
    base_ckpt_path = baseline_json["per_seed"]["0"]["checkpoint_path"]
    base_model, base_meta = load_model_from_checkpoint(base_ckpt_path, expected_hash=baseline_json["config"]["config_hash"], expected_seed=0)
    X, Y = artifacts.windows, artifacts.scaled_values
    from evaluator.data import dataset_arrays

    X_mv, Y_mv = dataset_arrays(artifacts, "meta_validation")
    pred = predict_array(base_model, X_mv)
    base_mv_metrics = compute_run_metrics(pred, Y_mv, artifacts.variable_names)
    bank["baseline_benchmark_metrics"]["meta_validation"] = base_mv_metrics.to_dict()
    print(f"baseline seed0 on meta_validation: MSE={base_mv_metrics.mse:.6f} MAE={base_mv_metrics.mae:.6f} (no fit)")

    ckpt_dir = adir / "checkpoints"
    for entry in bank["meta_validation"]:
        if entry.get("seed0_metrics"):
            continue
        from loop.config_space import make_config
        from pipeline.train import train_model

        config = make_config(int(entry["moving_avg"]), bool(entry["individual"]), str(entry["norm_mode"]), int(entry["residual_mlp_hidden"]))
        budget.reserve_fit("meta_validation")
        ckpt = train_model(
            config, 0, lr, artifacts, training=cfg.training, determinism=cfg.determinism, checkpoint_dir=ckpt_dir
        )
        run_id = f"metaval_{config.config_id}__seed0__{config.config_hash[:12]}"
        try:
            metrics, _pred, info = evaluator.evaluate_checkpoint_with_predictions(ckpt, "meta_validation")
        except Exception as exc:
            print(f"ERROR evaluating {config.config_id}: {exc}")
            raise
        entry.update(
            {
                "seed0_metrics": metrics.to_dict(),
                "checkpoint_path": ckpt.checkpoint_path,
                "run_id": run_id,
                "wall_seconds": ckpt.wall_seconds,
                "n_params": ckpt.n_params,
                "sealed_at": utc_now_iso(),
            }
        )
        events.run_event(
            run_id=run_id,
            candidate_id=None,
            group=None,
            config_id=config.config_id,
            config_hash=config.config_hash,
            seed=0,
            split="meta_validation",
            status="success",
            metrics=metrics,
            wall_seconds=ckpt.wall_seconds,
            n_params=ckpt.n_params,
            checkpoint_path=ckpt.checkpoint_path,
            eval_seconds=float(info.get("eval_seconds", 0.0)),
        )
        action = "promote" if metrics.mse < base_mv_metrics.mse else "reject"
        print(f"meta_validation {config.config_id}: MSE={metrics.mse:.6f} MAE={metrics.mae:.6f} (vs baseline seed0 {action})")
        atomic_write_json(bank_path, bank)

    atomic_write_json(bank_path, bank)
    update_snapshot(
        adir,
        {
            "updated_at": utc_now_iso(),
            "meta_bank": {
                "file": "archive/meta_bank.json",
                "file_sha256": sha256_file(bank_path),
                "counts": bank["counts"],
                "meta_validation_sealed": 12,
                "meta_audit_sealed": 0,
                "baseline_meta_validation_mse": base_mv_metrics.mse,
            },
            "pools": {
                "meta_validation": [c.config_id for c in pools.meta_validation],
                "meta_audit": [c.config_id for c in pools.meta_audit],
                "search_pool_count": len(pools.search_pool),
                "baseline": pools.baseline.config_id,
            },
        },
    )
    print(f"meta_bank prepared: 12 meta_validation sealed, 6 meta_audit reserved, 53 search pool")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
