"""`make final`: single-run Test evaluation after protocol/model lock (never feeds back into selection)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import atomic_write_json, read_json, sha256_file, utc_now_iso
from evaluator.config import load_default_config
from evaluator.data import load_formal_artifacts
from evaluator.evaluator import Evaluator
from scripts._eval_lock import evaluate_locked_models


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    lock_path = adir / "final_lock.json"
    out_path = adir / "test_results.json"
    if out_path.exists():
        print("REFUSING TO RERUN: archive/test_results.json already exists; Test is evaluated exactly once after lock.")
        return 1
    if not lock_path.exists():
        print("missing archive/final_lock.json; run make search first")
        return 1
    snapshot = read_json(adir / "experiment_snapshot.json", default={}) or {}
    if not snapshot.get("frozen"):
        print("snapshot is not frozen; run make search first")
        return 1
    if not (adir / "model_audit.json").exists():
        print("missing archive/model_audit.json; run make audit first")
        return 1
    lock = read_json(lock_path)
    artifacts = load_formal_artifacts(cfg)
    evaluator = Evaluator(artifacts)

    result = evaluate_locked_models(lock, "test", artifacts, evaluator)
    result.update(
        {
            "note": (
                "Single Test evaluation after final lock; results are report-only and never feed back into any "
                "selector, search, prompt or policy decision."
            ),
            "final_lock_sha256": sha256_file(lock_path),
            "locked_at": lock.get("locked_at"),
            "evaluated_at": utc_now_iso(),
        }
    )
    atomic_write_json(out_path, result)

    sb_path = adir / "simple_baselines.json"
    sb = read_json(sb_path, default={}) or {}
    sb["test"] = result["simple_baselines"]
    sb["test_evaluated_at"] = result["evaluated_at"]
    atomic_write_json(sb_path, sb)

    print(f"[final] single Test evaluation complete (unique checkpoints evaluated={result['unique_checkpoints_evaluated']})")
    for key in ("baseline", "A", "B", "C"):
        m = result["models"][key]["mean_standardized"]
        r = result["models"][key]["mean_raw"]
        print(f"  {key}: {result['models'][key]['config_id']} std MSE={m['mse']:.6f} MAE={m['mae']:.6f} | raw MSE={r['raw_mse']:.4f} MAE={r['raw_mae']:.4f}")
    for name, v in result["simple_baselines"].items():
        print(f"  simple {name}: std MSE={v['metrics']['mse']:.6f} MAE={v['metrics']['mae']:.6f} | raw MSE={v['raw_metrics']['raw_mse']:.4f}")
    print("[final] Test results do not modify final_lock.json or any BestState.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
