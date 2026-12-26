"""`make calibrate-lr`: independent LR calibration on train_fit/calibration windows (01 §3)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import atomic_write_json, read_json, update_snapshot, utc_now_iso
from evaluator.config import load_default_config
from evaluator.data import build_calibration_artifacts, load_formal_artifacts
from evaluator.evaluator import Evaluator
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools
from loop.selector import lr_tie_break
from pipeline.train import TrainedCheckpoint, train_model


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    out_path = adir / "lr_calibration.json"
    if out_path.exists():
        data = read_json(out_path)
        print(f"lr calibration already exists; selected_lr={data.get('selected_lr')} (skipping)")
        return 0
    artifacts = load_formal_artifacts(cfg)
    cal_art = build_calibration_artifacts(cfg, artifacts)
    pools = build_config_pools(cfg)
    budget = BudgetTracker(cfg, adir)
    print(
        f"calibration: train_fit windows={len(cal_art.windows['train'])} "
        f"calibration windows={len(cal_art.windows['calibration'])} seed={cfg.lr_calibration.seed}"
    )
    evaluator = Evaluator(cal_art)
    results = []
    for lr in cfg.lr_calibration.candidates:
        budget.reserve_fit("lr_calibration")
        t0 = time.perf_counter()
        ckpt = train_model(
            pools.baseline,
            int(cfg.lr_calibration.seed),
            float(lr),
            cal_art,
            training=cfg.training,
            determinism=cfg.determinism,
            checkpoint_dir=adir / "checkpoints" / "lr_calibration",
            checkpoint_name=f"calib_{pools.baseline.config_id}__seed{cfg.lr_calibration.seed}__lr{lr}.pt",
        )
        metrics = evaluator.evaluate_checkpoint(ckpt, "calibration")
        results.append(
            {
                "lr": float(lr),
                "mse": float(metrics.mse),
                "mae": float(metrics.mae),
                "wall_seconds": float(ckpt.wall_seconds),
                "checkpoint_path": ckpt.checkpoint_path,
                "n_params": int(ckpt.n_params),
                "epoch_seconds": ckpt.epoch_seconds,
            }
        )
        print(f"lr={lr}: calibration MSE={metrics.mse:.6f} MAE={metrics.mae:.6f} wall={ckpt.wall_seconds:.2f}s")
    selected = lr_tie_break(results)
    out = {
        "seed": int(cfg.lr_calibration.seed),
        "candidates": [float(x) for x in cfg.lr_calibration.candidates],
        "fit_range": list(cfg.lr_calibration.fit_range),
        "calibration_range": list(cfg.lr_calibration.calibration_range),
        "model_config_id": pools.baseline.config_id,
        "results": results,
        "selected_lr": float(selected["lr"]),
        "selection_rule": "lowest calibration MSE; |MSE diff| <= 1e-6 tie -> lower MAE; further tie -> smaller LR",
        "created_at": utc_now_iso(),
    }
    atomic_write_json(out_path, out)
    update_snapshot(
        adir,
        {
            "selected_lr": float(selected["lr"]),
            "lr_calibration": {
                "file": "archive/lr_calibration.json",
                "selected_lr": float(selected["lr"]),
                "results": [
                    {"lr": r["lr"], "mse": r["mse"], "mae": r["mae"], "wall_seconds": r["wall_seconds"]} for r in results
                ],
                "window_counts": {
                    "train_fit": int(len(cal_art.windows["train"])),
                    "calibration": int(len(cal_art.windows["calibration"])),
                },
            },
            "updated_at": utc_now_iso(),
        },
    )
    print(f"selected_lr={selected['lr']} written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
