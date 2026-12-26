"""`make meta-audit`: single-use Meta-Audit only when a child was promoted and locked (04 §7)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import atomic_write_json, read_json, sha256_file, utc_now_iso
from evaluator.config import load_default_config
from evaluator.data import dataset_arrays, load_formal_artifacts
from evaluator.evaluator import Evaluator
from evaluator.metrics import compute_run_metrics
from llm.provider import provider_from_config
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools
from loop.events import EventLogger
from meta_rsi.agent_store import AGENT_V0000_ID, get_active_agent, load_agent_version
from meta_rsi.tournament import load_benchmark, meta_audit_gate, run_meta_audit
from pipeline.train import load_model_from_checkpoint, predict_array, train_model

META_AUDIT_BANK_KEYS = ("meta_audit",)


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    versions_dir = ROOT / cfg.paths.agent_versions
    out_path = adir / "meta_audit.json"
    if out_path.exists():
        data = read_json(out_path)
        print(f"meta_audit.json already exists: status={data.get('status')} (skipping)")
        return 0
    lock_path = adir / "final_lock.json"
    if not lock_path.exists():
        print("missing archive/final_lock.json; run make search first")
        return 1
    lock = read_json(lock_path)
    coord_state = lock.get("coordinator_state", {})
    should_run, gate_reason = meta_audit_gate(coord_state)
    events = EventLogger(adir)
    if not should_run:
        out = {
            "status": gate_reason,
            "reason": f"child promotion outcome={coord_state.get('revision_outcome')}; no child promoted/locked",
            "new_fits_consumed": 0,
            "reward_note": "Meta-Audit skipped without reading or training the 6-config bank.",
            "created_at": utc_now_iso(),
        }
        atomic_write_json(out_path, out)
        events.agent_event(
            event_type="meta_audit",
            agent_version_id=lock.get("final_c_agent_version_id"),
            parent_version_id=AGENT_V0000_ID,
            agent_version_hash=lock.get("final_c_agent_version_hash"),
            result=gate_reason,
            extra={"new_fits_consumed": 0},
        )
        print(f"Meta-Audit skipped: {gate_reason} (0 fits consumed)")
        return 0

    lr = float(read_json(adir / "lr_calibration.json")["selected_lr"])
    baseline_json = read_json(adir / "baseline.json")
    pools = build_config_pools(cfg)
    artifacts = load_formal_artifacts(cfg)
    budget = BudgetTracker(cfg, adir)
    evaluator = Evaluator(artifacts)
    provider = provider_from_config(cfg, ROOT)
    bank_path = adir / "meta_bank.json"
    bank = read_json(bank_path)
    entries = bank.get("meta_audit", [])

    if not bank.get("baseline_benchmark_metrics", {}).get("meta_audit"):
        # Baseline seed0 evaluated on meta_audit split (no fit)
        base_ckpt = baseline_json["per_seed"]["0"]["checkpoint_path"]
        base_model, _ = load_model_from_checkpoint(base_ckpt, expected_hash=baseline_json["config"]["config_hash"], expected_seed=0)
        X, Y = dataset_arrays(artifacts, "meta_audit")
        pred = predict_array(base_model, X)
        base_metrics = compute_run_metrics(pred, Y, artifacts.variable_names)
        bank.setdefault("baseline_benchmark_metrics", {})["meta_audit"] = base_metrics.to_dict()
        atomic_write_json(bank_path, bank)
        print(f"baseline seed0 on meta_audit: MSE={base_metrics.mse:.6f} (no fit)")

    ckpt_dir = adir / "checkpoints"
    from loop.config_space import make_config

    for entry in entries:
        if entry.get("seed0_metrics"):
            continue
        config = make_config(int(entry["moving_avg"]), bool(entry["individual"]), str(entry["norm_mode"]), int(entry["residual_mlp_hidden"]))
        budget.reserve_fit("meta_audit")
        ckpt = train_model(config, 0, lr, artifacts, training=cfg.training, determinism=cfg.determinism, checkpoint_dir=ckpt_dir)
        run_id = f"metaaudit_{config.config_id}__seed0__{config.config_hash[:12]}"
        metrics, _pred, info = evaluator.evaluate_checkpoint_with_predictions(ckpt, "meta_audit")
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
            split="meta_audit",
            status="success",
            metrics=metrics,
            wall_seconds=ckpt.wall_seconds,
            n_params=ckpt.n_params,
            checkpoint_path=ckpt.checkpoint_path,
            eval_seconds=float(info.get("eval_seconds", 0.0)),
        )
        print(f"meta_audit sealed {config.config_id}: MSE={metrics.mse:.6f} MAE={metrics.mae:.6f}")
        atomic_write_json(bank_path, bank)

    atomic_write_json(bank_path, bank)
    parent = load_agent_version(AGENT_V0000_ID, versions_dir=versions_dir, config=cfg)
    final_agent = get_active_agent(versions_dir=versions_dir, archive_dir=adir, config=cfg)
    benchmark = load_benchmark("meta_audit", pools=pools, archive_dir=adir)
    from common.fs import read_jsonl

    c_memory = [e for e in read_jsonl(adir / "strategy_memory.jsonl") if e.get("group") == "C"]
    out = run_meta_audit(
        parent,
        final_agent,
        benchmark,
        c_memory,
        provider=provider,
        archive_dir=adir,
        budget=budget,
        config=cfg,
        events=events,
        repo_root=ROOT,
    )
    out["new_fits_consumed"] = 6
    out["created_at"] = utc_now_iso()
    out["meta_bank_sha256"] = sha256_file(bank_path)
    out["reward_note"] = "Results are report-only; never fed back to any agent and do not change active_agent.json."
    atomic_write_json(out_path, out)
    print(f"[meta-audit] status={out['status']} final_agent={final_agent.agent_version_id}")
    for role, res in out["versions"].items():
        print(f"  {role} ({res['agent_version_id']}): valid={res['valid_choices']} final_best_mse={res['final_best_mse']:.6f} tokens={res['tokens']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
