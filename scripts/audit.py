"""`make audit`: Model Audit after final lock (does not change Best) + Simple baselines for search/model_audit."""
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
from evaluator.simple_baselines import evaluate_simple_baseline
from scripts._eval_lock import evaluate_locked_models


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    lock_path = adir / "final_lock.json"
    if not lock_path.exists():
        print("missing archive/final_lock.json; run make search first")
        return 1
    out_path = adir / "model_audit.json"
    if out_path.exists():
        print("model_audit.json already exists (skipping)")
        return 0
    lock = read_json(lock_path)
    artifacts = load_formal_artifacts(cfg)
    evaluator = Evaluator(artifacts)

    result = evaluate_locked_models(lock, "model_audit", artifacts, evaluator)
    result.update(
        {
            "note": "Model Audit is a reserved post-lock check; it does not change any BestState or final_lock.json.",
            "final_lock_sha256": sha256_file(lock_path),
            "created_at": utc_now_iso(),
        }
    )
    atomic_write_json(out_path, result)

    # Simple baselines: search + model_audit now (test only after final lock is evaluated by make final)
    sb_path = adir / "simple_baselines.json"
    sb = read_json(sb_path, default={}) or {}
    search_simple = {}
    audit_simple = {}
    for name in ("last_value", "seasonal_naive_24"):
        r_search = evaluate_simple_baseline(name, "search", artifacts.scaler, artifacts)
        search_simple[name] = {"metrics": r_search.metrics.to_dict(), "raw_metrics": r_search.raw_metrics}
        r_audit = evaluate_simple_baseline(name, "model_audit", artifacts.scaler, artifacts)
        audit_simple[name] = {"metrics": r_audit.metrics.to_dict(), "raw_metrics": r_audit.raw_metrics}
    sb["search"] = search_simple
    sb["model_audit"] = audit_simple
    sb.setdefault("test", None)
    sb["note"] = (
        "last_value / seasonal_naive_24 are untrained reference baselines; not part of the 72-config space, "
        "not in any pool/BestState/Selector, consume no fit budget, and are not written to search_events.jsonl."
    )
    sb["updated_at"] = utc_now_iso()
    atomic_write_json(sb_path, sb)

    print(f"[audit] Model Audit on split=model_audit (unique checkpoints evaluated={result['unique_checkpoints_evaluated']})")
    for key in ("baseline", "A", "B", "C"):
        m = result["models"][key]["mean_standardized"]
        r = result["models"][key]["mean_raw"]
        print(f"  {key}: {result['models'][key]['config_id']} std MSE={m['mse']:.6f} MAE={m['mae']:.6f} | raw MSE={r['raw_mse']:.4f} MAE={r['raw_mae']:.4f}")
    for name, v in result["simple_baselines"].items():
        print(f"  simple {name}: std MSE={v['metrics']['mse']:.6f} MAE={v['metrics']['mae']:.6f} | raw MSE={v['raw_metrics']['raw_mse']:.4f}")
    print("[audit] BestState and final_lock.json were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
