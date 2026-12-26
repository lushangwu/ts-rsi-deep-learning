"""`make search`: freeze snapshot, run formal A/B/C search with real training + real LLM, lock final models."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import (
    atomic_write_json,
    code_fingerprint,
    git_info,
    read_json,
    sha256_file,
    update_snapshot,
    utc_now_iso,
)
from evaluator.config import load_default_config
from evaluator.data import load_formal_artifacts
from evaluator.evaluator import Evaluator
from evaluator.metrics import metrics_from_dict
from llm.provider import provider_from_config
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools, make_config
from loop.events import EventLogger
from loop.search import AgentStoreAdapter, RealTrainer, SearchRuntime, run_search_group
from loop.types import BestState
from meta_rsi.agent_store import AGENT_V0000_ID, ensure_agent_v0000, get_active_agent
from meta_rsi.coordinator import MetaRSICoordinator
from scripts._common import frozen_file_hashes


def reconstruct_baseline(cfg, pools, baseline_json) -> BestState:
    cfgd = baseline_json["config"]
    config = make_config(int(cfgd["moving_avg"]), bool(cfgd["individual"]), str(cfgd["norm_mode"]), int(cfgd["residual_mlp_hidden"]))
    checkpoints = {int(k): v["checkpoint_path"] for k, v in baseline_json["per_seed"].items()}
    per_seed = {int(k): metrics_from_dict(v["metrics"]) for k, v in baseline_json["per_seed"].items()}
    mean = metrics_from_dict(baseline_json["mean_metrics"])
    return BestState(config=config, checkpoints=checkpoints, per_seed_metrics=per_seed, mean_metrics=mean, source="baseline")


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    versions_dir = ROOT / cfg.paths.agent_versions
    snap_path = adir / "experiment_snapshot.json"
    snapshot = read_json(snap_path, default={}) or {}
    for required in ("lr_calibration.json", "baseline.json", "meta_bank.json"):
        if not (adir / required).exists():
            print(f"missing archive/{required}; complete earlier stages first")
            return 1
    baseline_json = read_json(adir / "baseline.json")
    lr = float(read_json(adir / "lr_calibration.json")["selected_lr"])
    pools = build_config_pools(cfg)
    artifacts = load_formal_artifacts(cfg)
    baseline_best = reconstruct_baseline(cfg, pools, baseline_json)

    # Freeze experiment snapshot before any formal search fit/LLM call
    current_hashes = frozen_file_hashes()
    if snapshot.get("frozen"):
        recorded = snapshot.get("frozen_files") or {}
        for rel, h in current_hashes.items():
            if recorded.get(rel) and recorded[rel] != h:
                print(f"ERROR: frozen file changed after snapshot freeze: {rel}")
                return 1
    else:
        recorded = snapshot.get("frozen_files") or {}
        for rel, h in current_hashes.items():
            if recorded.get(rel) and recorded[rel] != h:
                print(f"ERROR: frozen file hash changed vs snapshot: {rel}")
                return 1
        update_snapshot(
            adir,
            {
                "frozen": True,
                "frozen_at": utc_now_iso(),
                "config": cfg.to_dict(),
                "config_sha256": sha256_file(ROOT / "configs" / "experiment.yaml"),
                "frozen_files": current_hashes,
                "code_fingerprint": code_fingerprint(ROOT),
                "git_at_freeze": git_info(ROOT),
                "environment_at_freeze": __import__("common.fs", fromlist=["env_info"]).env_info("ts-rsi"),
                "llm_adapter": {
                    "provider": cfg.llm.provider,
                    "temperature": float(cfg.llm.temperature),
                    "max_output_tokens": int(cfg.llm.max_output_tokens),
                    "timeout_seconds": float(cfg.llm.timeout_seconds),
                    "enable_thinking": bool(getattr(cfg.llm, "enable_thinking", False)),
                    "max_repair_retries": int(cfg.llm.max_repair_retries),
                    "max_network_retries": int(cfg.llm.max_network_retries),
                    "chat_template_kwargs": (
                        {} if bool(getattr(cfg.llm, "enable_thinking", False)) else {"enable_thinking": False}
                    ),
                    "note": (
                        "OpenAI-compatible DeepSeek reasoning model with thinking enabled; reasoning tokens count "
                        "toward max_tokens. A 128K output budget and a 1800s request timeout keep long reasoning from "
                        "truncating the JSON answer; identical for all formal LLM calls."
                    ),
                },
            },
        )
        snapshot = read_json(snap_path)

    budget = BudgetTracker(cfg, adir)
    events = EventLogger(adir)
    provider = provider_from_config(cfg, ROOT)
    ensure_agent_v0000(repo_root=ROOT, versions_dir=versions_dir, archive_dir=adir, config=cfg)
    coordinator = MetaRSICoordinator(
        config=cfg,
        archive_dir=adir,
        provider=provider,
        budget=budget,
        events=events,
        versions_dir=versions_dir,
        pools=pools,
        repo_root=ROOT,
    )
    evaluator = Evaluator(artifacts)
    trainer = RealTrainer(cfg.training, cfg.determinism)

    summaries = {}
    for group in [str(g) for g in cfg.search.groups]:
        runtime = SearchRuntime(
            experiment=cfg,
            pools=pools,
            baseline=baseline_best,
            trainer=trainer,
            evaluator=evaluator,
            events=events,
            memory=events,
            budget=budget,
            provider=None if group == "A" else provider,
            agent_store=None if group == "A" else AgentStoreAdapter(versions_dir=versions_dir, archive_dir=adir, config=cfg),
            meta_coordinator=coordinator if group == "C" else None,
            artifacts=artifacts,
            lr=lr,
            archive_dir=adir,
            versions_dir=versions_dir,
            resume=True,
            verify_checkpoint_metadata=True,
            repo_root=ROOT,
        )
        summary = run_search_group(group, runtime)
        summaries[group] = summary
        print(
            f"[search] group {group}: valid={summary.valid_candidate_count} attempts={summary.candidate_attempt_count} "
            f"failed_run={summary.failed_candidate_count} failed_promotion={summary.failed_promotion_count} "
            f"invalid_terminals={summary.invalid_proposal_count} stop={summary.stop_reason} "
            f"best={summary.best_state.config.config_id} source={summary.best_state.source} "
            f"mean_mse={summary.best_state.mean_metrics.mse:.6f} mean_mae={summary.best_state.mean_metrics.mae:.6f}"
        )
        if group == "C":
            state = read_json(adir / "state" / "group_C.json", default={}) or {}
            if not state.get("meta_triggered") and not coordinator.state.get("revision_attempted"):
                coordinator.record_revision_skipped(
                    reason=(
                        f"stopped_before_{int(cfg.meta_rsi.d_trigger_after_valid_candidates)}_valid_candidates:"
                        f"{summary.stop_reason}"
                    )
                )

    active = get_active_agent(versions_dir=versions_dir, archive_dir=adir, config=cfg)
    print(f"[search] active agent version={active.agent_version_id} hash={active.agent_version_hash}")
    print(f"[search] coordinator revision outcome={coordinator.state.get('revision_outcome')}")

    groups_lock = {}
    for g, summary in summaries.items():
        best = summary.best_state
        groups_lock[g] = {
            "group": g,
            "best_config_id": best.config.config_id,
            "best_config_hash": best.config.config_hash,
            "best_source": best.source,
            "model_promoted": bool(best.source != "baseline"),
            "checkpoints": {str(k): v for k, v in sorted(best.checkpoints.items())},
            "mean_metrics": {"mse": best.mean_metrics.mse, "mae": best.mean_metrics.mae},
            "valid_candidate_count": summary.valid_candidate_count,
            "candidate_attempt_count": summary.candidate_attempt_count,
            "failed_candidate_count": summary.failed_candidate_count,
            "failed_promotion_count": summary.failed_promotion_count,
            "invalid_proposal_count": summary.invalid_proposal_count,
            "stop_reason": summary.stop_reason,
        }
    lock = {
        "locked_at": utc_now_iso(),
        "git": git_info(ROOT),
        "config_file": "configs/experiment.yaml",
        "config_sha256": sha256_file(ROOT / "configs" / "experiment.yaml"),
        "snapshot_file": "archive/experiment_snapshot.json",
        "snapshot_sha256": sha256_file(snap_path),
        "baseline": {
            "config_id": baseline_best.config.config_id,
            "config_hash": baseline_best.config.config_hash,
            "checkpoints": {str(k): v for k, v in sorted(baseline_best.checkpoints.items())},
            "mean_metrics": {"mse": baseline_best.mean_metrics.mse, "mae": baseline_best.mean_metrics.mae},
        },
        "groups": groups_lock,
        "initial_agent_version_id": AGENT_V0000_ID,
        "final_c_agent_version_id": active.agent_version_id,
        "final_c_agent_version_hash": active.agent_version_hash,
        "child_version_id": coordinator.state.get("child_version_id"),
        "child_promoted": coordinator.state.get("revision_outcome") == "promoted",
        "coordinator_state": coordinator.state,
        "test_evaluated": False,
    }
    atomic_write_json(adir / "final_lock.json", lock)
    print(f"[search] final lock written: archive/final_lock.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
