"""A/B/C search loop: state machine, counts, best-so-far, budget and resume (02 §4-§5, 03 §1-§4)."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.fs import REPO_ROOT, atomic_write_json, read_json, utc_now_iso
from evaluator.metrics import NonFiniteOutputError, RunMetrics, build_diagnostics
from loop.budget import BudgetExhausted, BudgetTracker
from loop.config_space import ConfigPools, ModelConfig, make_config
from loop.events import EventLogger, candidate_id_for, memory_event_id_for
from loop.policy import (
    build_policy_context,
    build_shortlist,
    derive_search_seed,
    search_seed_payload,
)
from loop.proposer import ProposalCallOutcome, call_proposer, extract_config_lenient
from loop.selector import promotion_decision, screening_decision
from loop.types import BestState, RunResult, SearchSummary, build_best_state
from pipeline.train import TrainedCheckpoint, load_checkpoint_metadata, train_model

MAX_MEANINGFUL_TEXT = 500


@dataclass
class RealTrainer:
    training_cfg: Any = None
    determinism_cfg: Any = None

    def train(self, config: ModelConfig, seed: int, lr: float, artifacts: Any, *, archive_dir: str | Path) -> TrainedCheckpoint:
        return train_model(
            config,
            seed,
            lr,
            artifacts,
            training=self.training_cfg,
            determinism=self.determinism_cfg,
            checkpoint_dir=Path(archive_dir) / "checkpoints",
        )


class AgentStoreAdapter:
    """Adapter exposing the active/current Agent Versions to the search runtime."""

    def __init__(self, *, versions_dir: str | Path | None = None, archive_dir: str | Path | None = None, config: Any = None):
        self.versions_dir = versions_dir
        self.archive_dir = archive_dir
        self.config = config

    def load_version(self, version_id: str):
        from meta_rsi.agent_store import load_agent_version

        return load_agent_version(version_id, versions_dir=self.versions_dir, config=self.config)

    def get_active(self):
        from meta_rsi.agent_store import get_active_agent

        return get_active_agent(versions_dir=self.versions_dir, archive_dir=self.archive_dir, config=self.config)


@dataclass
class SearchRuntime:
    experiment: Any
    pools: ConfigPools
    baseline: BestState
    trainer: Any
    evaluator: Any
    events: EventLogger
    memory: EventLogger
    budget: BudgetTracker
    provider: Any
    agent_store: Any
    meta_coordinator: Any = None
    artifacts: Any = None
    lr: float = 0.0
    archive_dir: Path = REPO_ROOT / "archive"
    versions_dir: Path | None = None
    resume: bool = True
    verify_checkpoint_metadata: bool = True
    repo_root: Path = REPO_ROOT
    run_events_enabled: bool = True
    profiling_out: list | None = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _state_path(runtime: SearchRuntime, group: str) -> Path:
    return Path(runtime.archive_dir) / "state" / f"group_{group}.json"


def _run_dir(runtime: SearchRuntime, run_id: str) -> Path:
    return Path(runtime.archive_dir) / "runs" / run_id


def _emit_candidate(runtime: SearchRuntime, **kwargs) -> dict:
    if not runtime.run_events_enabled:
        return {}
    return runtime.events.candidate_event(**kwargs)


def _emit_status(runtime: SearchRuntime, **kwargs) -> dict:
    if not runtime.run_events_enabled:
        return {}
    return runtime.events.status_event(**kwargs)


def _emit_run(runtime: SearchRuntime, **kwargs) -> dict:
    if not runtime.run_events_enabled:
        return {}
    return runtime.events.run_event(**kwargs)


def _emit_memory(runtime: SearchRuntime, **kwargs) -> dict:
    return runtime.memory.memory_event(**kwargs)


def _metrics_all_finite(metrics: RunMetrics) -> bool:
    vals = [metrics.mse, metrics.mae]
    for g in metrics.horizon_groups.values():
        vals.extend(g.values())
    for v in metrics.variables.values():
        vals.extend(v.values())
    vals.extend(metrics.forecast_distribution.values())
    return all(np.isfinite(float(x)) for x in vals)


def _evaluate_checkpoint(runtime: SearchRuntime, checkpoint: Any, split: str) -> tuple[RunMetrics, dict]:
    ev = runtime.evaluator
    if hasattr(ev, "evaluate_checkpoint_with_predictions"):
        res = ev.evaluate_checkpoint_with_predictions(checkpoint, split)
        if isinstance(res, tuple):
            if len(res) >= 3:
                metrics, _pred, info = res
            else:
                metrics, info = res[0], {}
        else:
            metrics, info = res, {}
    else:
        metrics = ev.evaluate_checkpoint(checkpoint, split)
        info = {}
    if not isinstance(metrics, RunMetrics):
        # allow dict from lightweight fakes
        if isinstance(metrics, dict):
            from evaluator.metrics import metrics_from_dict

            metrics = metrics_from_dict(metrics)
        else:
            raise TypeError("evaluator returned invalid metrics type")
    if not _metrics_all_finite(metrics):
        raise NonFiniteOutputError("non-finite metrics")
    return metrics, dict(info or {})


def _check_predict_one(runtime: SearchRuntime, checkpoint: Any) -> None:
    if hasattr(runtime.evaluator, "check_predict_one"):
        runtime.evaluator.check_predict_one(checkpoint, "train")


def _trainer_train(runtime: SearchRuntime, config: ModelConfig, seed: int, lr: float, archive_dir: Path) -> TrainedCheckpoint:
    trainer = runtime.trainer
    if hasattr(trainer, "train"):
        return trainer.train(config, seed, lr, runtime.artifacts, archive_dir=archive_dir)
    # plain callable fallback
    return trainer(config, seed, lr, runtime.artifacts, archive_dir=archive_dir)


def _try_reuse_result(runtime: SearchRuntime, *, group: str, config: ModelConfig, seed: int, agent_version_id: str | None, agent_version_hash: str | None) -> tuple[RunResult, dict] | None:
    if not runtime.resume:
        return None
    run_id = f"{group.lower()}_{config.config_id}__seed{seed}__{config.config_hash[:12]}"
    path = _run_dir(runtime, run_id) / "result.json"
    data = read_json(path)
    if not isinstance(data, dict):
        return None
    try:
        rr = RunResult.from_dict(data)
    except Exception:
        return None
    if (
        rr.split != "search"
        or rr.config_hash != config.config_hash
        or int(rr.seed) != int(seed)
        or rr.agent_version_hash != agent_version_hash
        or rr.agent_version_id != agent_version_id
    ):
        return None
    ckpt = Path(rr.checkpoint_path)
    if not ckpt.is_file():
        return None
    if runtime.verify_checkpoint_metadata:
        try:
            meta = load_checkpoint_metadata(ckpt)
            if meta.get("config_hash") != config.config_hash or int(meta.get("seed", -1)) != int(seed):
                return None
        except Exception:
            return None
    info = {"eval_seconds": rr.eval_seconds, "n_params": rr.n_params, "reused": True}
    return rr, info


def _run_one_seed(
    runtime: SearchRuntime,
    *,
    group: str,
    state: dict,
    candidate_id: str,
    config: ModelConfig,
    seed: int,
    agent_version_id: str | None,
    agent_version_hash: str | None,
    is_baseline: bool = False,
) -> tuple[RunResult | None, str | None, str | None, bool]:
    """Train/evaluate one seed. Returns (RunResult|None, failure_reason, failure_detail, reused)."""
    archive_dir = Path(runtime.archive_dir)
    run_id = f"{group.lower()}_{config.config_id}__seed{seed}__{config.config_hash[:12]}"
    reused = _try_reuse_result(
        runtime, group=group, config=config, seed=seed, agent_version_id=agent_version_id, agent_version_hash=agent_version_hash
    )
    if reused is not None:
        rr, _info = reused
        return rr, None, None, True

    # Budget must be reserved before launching a new fit
    try:
        if group == "A" or is_baseline:
            runtime.budget.reserve_fit("baseline" if is_baseline else "search")
        else:
            runtime.budget.reserve_fit("search")
    except BudgetExhausted as exc:
        raise exc

    checkpoint: TrainedCheckpoint | None = None
    try:
        checkpoint = _trainer_train(runtime, config, seed, runtime.lr, archive_dir)
    except Exception as exc:
        _emit_run(
            runtime,
            run_id=run_id,
            candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group,
            config_id=config.config_id,
            config_hash=config.config_hash,
            seed=seed,
            split="search",
            status="failed",
            failure_reason="training_exception",
            agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash,
        )
        return None, "training_exception", f"{type(exc).__name__}: {exc}"[:MAX_MEANINGFUL_TEXT], False

    # checkpoint validation
    try:
        ckpt_path = Path(checkpoint.checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError("checkpoint file missing")
        if int(checkpoint.n_params) > int(runtime.experiment.training.max_params):
            raise ValueError("n_params exceeds max_params")
        if runtime.verify_checkpoint_metadata:
            meta = load_checkpoint_metadata(ckpt_path)
            if meta.get("config_hash") != config.config_hash:
                raise ValueError("checkpoint config_hash mismatch")
            if int(meta.get("seed", -1)) != int(seed):
                raise ValueError("checkpoint seed mismatch")
    except Exception as exc:
        _emit_run(
            runtime,
            run_id=run_id,
            candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group,
            config_id=config.config_id,
            config_hash=config.config_hash,
            seed=seed,
            split="search",
            status="failed",
            failure_reason="checkpoint_invalid",
            agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash,
            checkpoint_path=None if checkpoint is None else checkpoint.checkpoint_path,
        )
        return None, "checkpoint_invalid", f"{type(exc).__name__}: {exc}"[:MAX_MEANINGFUL_TEXT], False

    try:
        metrics, info = _evaluate_checkpoint(runtime, checkpoint, "search")
    except NonFiniteOutputError as exc:
        _emit_run(
            runtime, run_id=run_id, candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group, config_id=config.config_id, config_hash=config.config_hash,
            seed=seed, split="search", status="failed", failure_reason="non_finite_output",
            agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            checkpoint_path=checkpoint.checkpoint_path,
        )
        return None, "non_finite_output", str(exc)[:MAX_MEANINGFUL_TEXT], False
    except Exception as exc:
        _emit_run(
            runtime, run_id=run_id, candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group, config_id=config.config_id, config_hash=config.config_hash,
            seed=seed, split="search", status="failed", failure_reason="evaluation_exception",
            agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            checkpoint_path=checkpoint.checkpoint_path,
        )
        return None, "evaluation_exception", f"{type(exc).__name__}: {exc}"[:MAX_MEANINGFUL_TEXT], False

    try:
        _check_predict_one(runtime, checkpoint)
    except NonFiniteOutputError as exc:
        _emit_run(
            runtime, run_id=run_id, candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group, config_id=config.config_id, config_hash=config.config_hash,
            seed=seed, split="search", status="failed", failure_reason="non_finite_output",
            agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            checkpoint_path=checkpoint.checkpoint_path,
        )
        return None, "non_finite_output", str(exc)[:MAX_MEANINGFUL_TEXT], False
    except Exception as exc:
        _emit_run(
            runtime, run_id=run_id, candidate_id=None if is_baseline else candidate_id,
            group=None if is_baseline else group, config_id=config.config_id, config_hash=config.config_hash,
            seed=seed, split="search", status="failed", failure_reason="evaluation_exception",
            agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            checkpoint_path=checkpoint.checkpoint_path,
        )
        return None, "evaluation_exception", f"{type(exc).__name__}: {exc}"[:MAX_MEANINGFUL_TEXT], False

    eval_seconds = float(info.get("eval_seconds", 0.0) or 0.0)
    if runtime.profiling_out is not None and not reused:
        runtime.profiling_out.append(
            {
                "config_id": config.config_id,
                "seed": int(seed),
                "wall_seconds": float(checkpoint.wall_seconds),
                "epoch_seconds": list(getattr(checkpoint, "epoch_seconds", []) or []),
                "peak_gpu_memory_mb": float(getattr(checkpoint, "peak_gpu_memory_mb", 0.0) or 0.0),
                "n_params": int(checkpoint.n_params),
                "device": str(getattr(checkpoint, "device", "")),
                "eval_seconds": eval_seconds,
            }
        )
    rr = RunResult(
        run_id=run_id,
        config_id=config.config_id,
        config_hash=config.config_hash,
        seed=int(seed),
        split="search",
        metrics=metrics,
        checkpoint_path=str(checkpoint.checkpoint_path),
        wall_seconds=float(checkpoint.wall_seconds),
        n_params=int(checkpoint.n_params),
        agent_version_id=agent_version_id,
        agent_version_hash=agent_version_hash,
        eval_seconds=eval_seconds,
    )
    _emit_run(
        runtime,
        run_id=run_id,
        candidate_id=None if is_baseline else candidate_id,
        group=None if is_baseline else group,
        config_id=config.config_id,
        config_hash=config.config_hash,
        seed=seed,
        split="search",
        status="success",
        metrics=metrics,
        wall_seconds=rr.wall_seconds,
        n_params=rr.n_params,
        agent_version_id=agent_version_id,
        agent_version_hash=agent_version_hash,
        checkpoint_path=rr.checkpoint_path,
        eval_seconds=eval_seconds,
    )
    # persist run result for resume / audit
    try:
        atomic_write_json(_run_dir(runtime, run_id) / "result.json", {**rr.to_dict(), "group": group, "eval_seconds": eval_seconds})
    except OSError:
        pass
    return rr, None, None, False


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
def run_baseline(
    config: Any,
    artifacts: Any,
    lr: float,
    *,
    trainer: Any,
    evaluator: Any,
    budget: BudgetTracker,
    events: EventLogger,
    archive_dir: str | Path,
    pools: ConfigPools,
    lr_window_splits: bool = False,
    profiling_out: list | None = None,
) -> BestState:
    """Train Baseline seeds 0/1/2 on full Train and evaluate on Search (budget stage baseline)."""
    runtime = SearchRuntime(
        experiment=config,
        pools=pools,
        baseline=BestState(config=pools.baseline, checkpoints={}, per_seed_metrics={}, mean_metrics=None),  # type: ignore[arg-type]
        trainer=trainer,
        evaluator=evaluator,
        events=events,
        memory=events,
        budget=budget,
        provider=None,
        agent_store=None,
        artifacts=artifacts,
        lr=lr,
        archive_dir=Path(archive_dir),
        resume=False,
        profiling_out=profiling_out,
    )
    baseline = pools.baseline
    checkpoints: dict[int, str] = {}
    per_seed: dict[int, RunMetrics] = {}
    for seed in [int(s) for s in config.training.seeds]:
        rr, reason, detail, _ = _run_one_seed(
            runtime,
            group="baseline",
            state={},
            candidate_id="baseline",
            config=baseline,
            seed=seed,
            agent_version_id=None,
            agent_version_hash=None,
            is_baseline=True,
        )
        if rr is None:
            raise RuntimeError(f"baseline training failed for seed {seed}: {reason} {detail}")
        checkpoints[seed] = rr.checkpoint_path
        per_seed[seed] = rr.metrics
    return build_best_state(baseline, checkpoints, per_seed, source="baseline")


# ---------------------------------------------------------------------------
# Search group state machine
# ---------------------------------------------------------------------------
def _init_state(group: str, baseline: BestState) -> dict:
    return {
        "group": group,
        "initialized": True,
        "attempts": 0,
        "valid": 0,
        "failed_run": 0,
        "failed_promotion": 0,
        "invalid_terminals": 0,
        "invalid_proposal_only": 0,
        "duplicate_proposal_only": 0,
        "attempted_hashes": [],
        "attempted_config_ids": [],
        "candidate_seq": 0,
        "memory_seq": 0,
        "proposal_index": 0,
        "meta_triggered": False,
        "stopped": False,
        "stop_reason": None,
        "best_state": baseline.to_dict(),
        "last_valid_seed0_metrics": None,
        "last_valid_candidate_id": None,
        "last_valid_diagnostics": None,
        "candidates": [],
    }


def _load_or_init_state(runtime: SearchRuntime, group: str) -> dict:
    path = _state_path(runtime, group)
    if runtime.resume and path.exists():
        state = read_json(path)
        if isinstance(state, dict) and state.get("group") == group:
            return state
    return _init_state(group, runtime.baseline)


def _persist_state(runtime: SearchRuntime, group: str, state: dict) -> None:
    atomic_write_json(_state_path(runtime, group), state)


def _best_from_state(state: dict) -> BestState:
    return BestState.from_dict(state["best_state"])


def _stop_reason(state: dict, config: Any, group: str) -> str | None:
    target_valid = int(config.search.target_valid_candidates)
    max_attempts = int(config.search.max_attempts_per_group)
    if int(state["valid"]) >= target_valid:
        return "target_valid_candidates_reached"
    if int(state["attempts"]) >= max_attempts:
        return "max_attempts_reached"
    if group in ("B", "C") and int(state["invalid_terminals"]) >= int(config.search.max_final_invalid_proposals_per_group):
        return "max_final_invalid_proposals_reached"
    return None


def _summary_from_state(runtime: SearchRuntime, group: str, state: dict) -> SearchSummary:
    best = _best_from_state(state)
    return SearchSummary(
        group=group,
        valid_candidate_count=int(state["valid"]),
        candidate_attempt_count=int(state["attempts"]),
        failed_candidate_count=int(state["failed_run"]),
        failed_promotion_count=int(state["failed_promotion"]),
        invalid_proposal_count=int(state["invalid_terminals"]),
        best_state=best,
        candidates=list(state.get("candidates", [])),
        stop_reason=str(state.get("stop_reason") or ""),
        duplicate_proposal_count=int(state.get("duplicate_proposal_only", 0)),
    )


def _group_history_for_meta(state: dict) -> list[dict]:
    out = []
    for c in list(state.get("candidates", []))[-8:]:
        out.append(
            {
                "candidate_id": c.get("candidate_id"),
                "event_id": c.get("memory_event_id"),
                "status": c.get("status"),
                "config_id": c.get("config_id"),
                "config_hash": c.get("config_hash"),
                "config": c.get("config"),
                "search_mse": c.get("search_mse"),
                "search_mae": c.get("search_mae"),
                "seed0_mse": c.get("seed0_mse"),
                "seed0_mae": c.get("seed0_mae"),
                "hypothesis": c.get("hypothesis"),
                "evidence": c.get("evidence"),
                "failure_reason": c.get("failure_reason"),
                "agent_version_id": c.get("agent_version_id"),
            }
        )
    return out


def _agent_metrics_for_meta(runtime: SearchRuntime, state: dict) -> dict:
    llm_rows = []
    try:
        from common.fs import read_jsonl

        for row in read_jsonl(Path(runtime.archive_dir) / "llm_calls.jsonl"):
            if row.get("group") == "C" and str(row.get("purpose", "")).startswith("proposer"):
                llm_rows.append(row)
    except Exception:
        llm_rows = []
    pt = [r["prompt_tokens"] for r in llm_rows if r.get("prompt_tokens") is not None]
    ct = [r["completion_tokens"] for r in llm_rows if r.get("completion_tokens") is not None]
    tt = [r["total_tokens"] for r in llm_rows if r.get("total_tokens") is not None]
    lat = [r["latency_ms"] for r in llm_rows if r.get("latency_ms") is not None]
    best = _best_from_state(state)
    baseline_mean_mse = runtime.baseline.mean_metrics.mse
    improvement_pct = (baseline_mean_mse - best.mean_metrics.mse) / max(baseline_mean_mse, 1e-12) * 100.0
    attempts = max(int(state["attempts"]), 1)
    return {
        "valid_candidate_count": int(state["valid"]),
        "candidate_attempt_count": int(state["attempts"]),
        "failed_run_count": int(state["failed_run"]),
        "failed_promotion_count": int(state["failed_promotion"]),
        "invalid_proposal_count": int(state["invalid_terminals"]),
        "duplicate_proposal_count": int(state.get("duplicate_proposal_only", 0)),
        "invalid_proposal_rate": float(int(state["invalid_terminals"]) / attempts),
        "duplicate_proposal_rate": float(int(state.get("duplicate_proposal_only", 0)) / attempts),
        "best_so_far_search_mse": float(best.mean_metrics.mse),
        "baseline_search_mse": float(baseline_mean_mse),
        "best_so_far_improvement_pct": float(improvement_pct),
        "mean_prompt_tokens": float(sum(pt) / len(pt)) if pt else 0.0,
        "mean_completion_tokens": float(sum(ct) / len(ct)) if ct else 0.0,
        "mean_total_tokens": float(sum(tt) / len(tt)) if tt else 0.0,
        "mean_latency_ms": float(sum(lat) / len(lat)) if lat else 0.0,
        "llm_calls_group_d": len(llm_rows),
    }


def _json_metrics_for_candidate(metrics: RunMetrics) -> dict:
    return {
        "mse": float(metrics.mse),
        "mae": float(metrics.mae),
        "horizon_groups": metrics.horizon_groups,
        "variables": metrics.variables,
        "forecast_distribution": metrics.forecast_distribution,
    }


def run_search_group(group: str, runtime: SearchRuntime) -> SearchSummary:
    """Run (or resume) one search group A/B/C to its stopping condition."""
    config = runtime.experiment
    state = _load_or_init_state(runtime, group)
    best = _best_from_state(state)

    # deterministic A order
    a_order: list[ModelConfig] = []
    if group == "A":
        a_order = sorted(runtime.pools.search_pool, key=lambda c: c.config_id)
        random.Random(int(config.search.random_search_seed)).shuffle(a_order)

    def persist() -> None:
        _persist_state(runtime, group, state)

    def finish(reason: str) -> SearchSummary:
        state["stopped"] = True
        state["stop_reason"] = reason
        persist()
        summary = _summary_from_state(runtime, group, state)
        atomic_write_json(Path(runtime.archive_dir) / f"search_summary_{group}.json", summary.to_dict())
        return summary

    if state.get("stopped"):
        summary = _summary_from_state(runtime, group, state)
        atomic_write_json(Path(runtime.archive_dir) / f"search_summary_{group}.json", summary.to_dict())
        return summary

    while True:
        reason = _stop_reason(state, config, group)
        if reason is not None:
            return finish(reason)
        parent_best_config_id = best.config.config_id

        # ------------------ obtain next proposal / config ------------------
        agent_version = None
        proposal_index = None
        validated = None
        outcome: ProposalCallOutcome | None = None

        if group == "A":
            attempted = set(state["attempted_hashes"])
            next_cfg = next((c for c in a_order if c.config_hash not in attempted), None)
            if next_cfg is None:
                return finish("search_pool_exhausted")
            config_to_try = next_cfg
        else:
            attempted_hashes = set(state["attempted_hashes"])
            remaining = sorted(
                [c for c in runtime.pools.search_pool if c.config_hash not in attempted_hashes], key=lambda c: c.config_id
            )
            if not remaining:
                return finish("search_pool_exhausted")
            if group == "B":
                agent_version = runtime.agent_store.load_version("agent_v0000")
            else:
                agent_version = runtime.agent_store.get_active()
            policy = agent_version.strategy_policy
            proposal_index = int(state["proposal_index"])
            base_seed = derive_search_seed(group, int(config.search.run_seed), proposal_index, agent_version.agent_version_hash)
            shortlist_res = build_shortlist(
                remaining,
                base_seed=base_seed,
                pool_size=min(int(config.search.candidate_shortlist_size), len(remaining)),
                mode=policy.candidate_pool.mode,
                exploration_ratio=policy.candidate_pool.exploration_ratio,
                reference_configs=_attempted_configs(runtime, state),
                best_config=best.config,
            )
            if runtime.run_events_enabled:
                runtime.events.pool_manifest_event(
                    group=group,
                    benchmark_id=None,
                    proposal_index=proposal_index,
                    seed_payload=search_seed_payload(group, int(config.search.run_seed), proposal_index, agent_version.agent_version_hash),
                    base_seed=base_seed,
                    agent_version_hash=agent_version.agent_version_hash,
                    mode=policy.candidate_pool.mode,
                    exploration_ratio=policy.candidate_pool.exploration_ratio,
                    shortlist_config_ids=[c.config_id for c in shortlist_res.configs],
                )
            best_diag = build_diagnostics(best.mean_metrics)
            last_diag = state.get("last_valid_diagnostics")
            group_memory = [e for e in runtime.events.read_memory() if e.get("group") == group]
            context = build_policy_context(
                agent_version,
                best_diagnostics=best_diag,
                last_diagnostics=last_diag,
                memory_events=group_memory,
                shortlist=shortlist_res.configs,
                budget_remaining=runtime.budget.remaining(),
                split_name="search",
            )
            context["proposal_index"] = proposal_index
            candidate_id_pending = candidate_id_for(group, int(state["candidate_seq"]) + 1)

            # Call proposer; transport failures keep proposal_index/shortlist seed and retry within budget
            while True:
                if not runtime.budget.can_call_llm():
                    return finish("budget_exhausted_llm")
                outcome = call_proposer(
                    runtime.provider,
                    agent_version,
                    context,
                    archive_dir=Path(runtime.archive_dir),
                    budget=runtime.budget,
                    group=group,
                    candidate_id=candidate_id_pending,
                    proposal_index=proposal_index,
                    repo_root=runtime.repo_root,
                )
                if outcome.status == "transport_failure":
                    if not runtime.budget.can_call_llm():
                        return finish("budget_exhausted_llm")
                    continue  # same proposal_index and same shortlist seed
                break

            if outcome.status == "budget_exhausted":
                return finish("budget_exhausted_llm")

            if outcome.status in ("success", "invalid"):
                state["candidate_seq"] = int(state["candidate_seq"]) + 1
                state["proposal_index"] = int(state["proposal_index"]) + 1
                candidate_id = candidate_id_pending
            else:  # pragma: no cover
                return finish("unknown_proposer_status")

            if outcome.status == "invalid" or outcome.validated is None:
                cfg_guess = extract_config_lenient(outcome.raw_payload)
                attempted = set(state["attempted_hashes"])
                is_duplicate = cfg_guess is not None and cfg_guess.config_hash in attempted
                final_status = "duplicate_proposal" if is_duplicate else "invalid_proposal"
                state["invalid_terminals"] = int(state["invalid_terminals"]) + 1
                if is_duplicate:
                    state["duplicate_proposal_only"] = int(state.get("duplicate_proposal_only", 0)) + 1
                else:
                    state["invalid_proposal_only"] = int(state.get("invalid_proposal_only", 0)) + 1
                _emit_candidate(
                    runtime,
                    candidate_id=candidate_id,
                    group=group,
                    config_id=cfg_guess.config_id if cfg_guess else None,
                    config_hash=cfg_guess.config_hash if cfg_guess else None,
                    agent_version_id=agent_version.agent_version_id,
                    agent_version_hash=agent_version.agent_version_hash,
                    parent_best_id=parent_best_config_id,
                    hypothesis=None,
                    evidence=None,
                    memory_refs=None,
                    status=final_status,
                )
                _emit_status(
                    runtime,
                    candidate_id=candidate_id,
                    group=group,
                    config_id=cfg_guess.config_id if cfg_guess else None,
                    config_hash=cfg_guess.config_hash if cfg_guess else None,
                    agent_version_id=agent_version.agent_version_id,
                    agent_version_hash=agent_version.agent_version_hash,
                    status=final_status,
                    failure_reason=None,
                )
                state["candidates"].append(
                    {
                        "candidate_id": candidate_id,
                        "status": final_status,
                        "config_id": cfg_guess.config_id if cfg_guess else None,
                        "config_hash": cfg_guess.config_hash if cfg_guess else None,
                        "error_codes": list(outcome.error_codes),
                        "agent_version_id": agent_version.agent_version_id,
                    }
                )
                persist()
                continue

            validated = outcome.validated
            config_to_try = validated.config
            if config_to_try.config_hash in set(state["attempted_hashes"]):
                # defensive duplicate guard
                final_status = "duplicate_proposal"
                state["invalid_terminals"] = int(state["invalid_terminals"]) + 1
                state["duplicate_proposal_only"] = int(state.get("duplicate_proposal_only", 0)) + 1
                _emit_candidate(
                    runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                    config_hash=config_to_try.config_hash, agent_version_id=agent_version.agent_version_id,
                    agent_version_hash=agent_version.agent_version_hash, parent_best_id=parent_best_config_id,
                    hypothesis=validated.hypothesis, evidence=validated.evidence, memory_refs=validated.memory_refs,
                    status=final_status,
                )
                _emit_status(
                    runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                    config_hash=config_to_try.config_hash, agent_version_id=agent_version.agent_version_id,
                    agent_version_hash=agent_version.agent_version_hash, status=final_status,
                )
                persist()
                continue

        # ------------------ candidate launch ------------------
        fit_ok, _fit_reason = runtime.budget.can_reserve_fit("search")
        if not fit_ok:
            return finish("budget_exhausted_fit")

        if group == "A":
            # allocate candidate id for A attempt
            state["candidate_seq"] = int(state["candidate_seq"]) + 1
            candidate_id = candidate_id_for(group, int(state["candidate_seq"]))

        agent_version_id = None if group == "A" else agent_version.agent_version_id
        agent_version_hash = None if group == "A" else agent_version.agent_version_hash
        hypothesis = None if group == "A" else validated.hypothesis
        evidence = None if group == "A" else list(validated.evidence)
        memory_refs = None if group == "A" else list(validated.memory_refs)

        state["attempts"] = int(state["attempts"]) + 1
        state["attempted_hashes"].append(config_to_try.config_hash)
        state["attempted_config_ids"].append(config_to_try.config_id)
        _emit_candidate(
            runtime,
            candidate_id=candidate_id,
            group=group,
            config_id=config_to_try.config_id,
            config_hash=config_to_try.config_hash,
            agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash,
            parent_best_id=parent_best_config_id,
            hypothesis=hypothesis,
            evidence=evidence,
            memory_refs=memory_refs,
            status="proposed",
        )
        _emit_status(
            runtime,
            candidate_id=candidate_id,
            group=group,
            config_id=config_to_try.config_id,
            config_hash=config_to_try.config_hash,
            agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash,
            status="training_seed0",
        )
        persist()

        # ------------------ seed 0 ------------------
        rr0, failure_reason, failure_detail, reused0 = _run_one_seed(
            runtime,
            group=group,
            state=state,
            candidate_id=candidate_id,
            config=config_to_try,
            seed=0,
            agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash,
        )
        if rr0 is None:
            state["failed_run"] = int(state["failed_run"]) + 1
            state["memory_seq"] = int(state["memory_seq"]) + 1
            mem_id = memory_event_id_for(group, int(state["memory_seq"]))
            _emit_memory(
                runtime,
                event_id=mem_id,
                candidate_id=candidate_id,
                group=group,
                config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash,
                agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash,
                status="failed_run",
                search_mse_gain_pct=None,
                search_mae_regression_pct=None,
                failure_reason=failure_reason,
                promoted=False,
            )
            _emit_status(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, status="failed_run", failure_reason=failure_reason,
            )
            _emit_candidate(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, parent_best_id=parent_best_config_id,
                hypothesis=hypothesis, evidence=evidence, memory_refs=memory_refs, status="failed_run",
            )
            state["candidates"].append(
                {
                    "candidate_id": candidate_id,
                    "memory_event_id": mem_id,
                    "status": "failed_run",
                    "config_id": config_to_try.config_id,
                    "config_hash": config_to_try.config_hash,
                    "config": config_to_try.four_fields(),
                    "failure_reason": failure_reason,
                    "failure_detail": failure_detail,
                    "hypothesis": hypothesis,
                    "evidence": evidence,
                    "memory_refs": memory_refs,
                    "agent_version_id": agent_version_id,
                    "promoted": False,
                }
            )
            persist()
            continue

        # seed0 valid
        state["valid"] = int(state["valid"]) + 1
        state["last_valid_seed0_metrics"] = rr0.metrics.to_dict()
        state["last_valid_candidate_id"] = candidate_id
        state["last_valid_diagnostics"] = build_diagnostics(rr0.metrics)
        cand_seed0 = rr0.metrics
        best_seed0 = best.per_seed_metrics[0]
        screen = screening_decision(cand_seed0, best_seed0, config)

        if not screen["passed"]:
            state["memory_seq"] = int(state["memory_seq"]) + 1
            mem_id = memory_event_id_for(group, int(state["memory_seq"]))
            _emit_memory(
                runtime, event_id=mem_id, candidate_id=candidate_id, group=group,
                config_id=config_to_try.config_id, config_hash=config_to_try.config_hash,
                agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
                status="rejected_screening", search_mse_gain_pct=screen["mse_gain_pct"],
                search_mae_regression_pct=screen["mae_regression_pct"], failure_reason=None, promoted=False,
            )
            _emit_status(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, status="rejected_screening",
            )
            _emit_candidate(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, parent_best_id=parent_best_config_id,
                hypothesis=hypothesis, evidence=evidence, memory_refs=memory_refs, status="rejected_screening",
            )
            state["candidates"].append(
                {
                    "candidate_id": candidate_id,
                    "memory_event_id": mem_id,
                    "status": "rejected_screening",
                    "config_id": config_to_try.config_id,
                    "config_hash": config_to_try.config_hash,
                    "config": config_to_try.four_fields(),
                    "seed0_mse": float(rr0.metrics.mse),
                    "seed0_mae": float(rr0.metrics.mae),
                    "search_mse": float(rr0.metrics.mse),
                    "search_mae": float(rr0.metrics.mae),
                    "screening": screen,
                    "hypothesis": hypothesis,
                    "evidence": evidence,
                    "memory_refs": memory_refs,
                    "agent_version_id": agent_version_id,
                    "promoted": False,
                }
            )
            # C-group meta trigger also applies when a valid candidate is rejected at screening
            if group == "C" and int(state["valid"]) == int(config.meta_rsi.d_trigger_after_valid_candidates) and not state["meta_triggered"]:
                state["meta_triggered"] = True
                persist()
                _trigger_meta(runtime, state)
            persist()
            continue

        # screening passed -> train seeds 1,2
        _emit_status(
            runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
            config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash, status="training_seed1_2",
        )
        persist()
        cand_per_seed: dict[int, RunMetrics] = {0: rr0.metrics}
        checkpoints: dict[int, str] = {0: rr0.checkpoint_path}
        promotion_failed_reason: str | None = None
        promotion_failed_detail: str | None = None
        for seed in [1, 2]:
            fit_ok_seed, _ = runtime.budget.can_reserve_fit("search")
            if not fit_ok_seed:
                promotion_failed_reason = "training_exception"
                promotion_failed_detail = f"budget_exhausted_before_seed{seed}"
                break
            rr_s, f_reason, f_detail, _ = _run_one_seed(
                runtime, group=group, state=state, candidate_id=candidate_id, config=config_to_try,
                seed=seed, agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            )
            if rr_s is None:
                promotion_failed_reason = f_reason or "training_exception"
                promotion_failed_detail = f_detail
                break
            cand_per_seed[seed] = rr_s.metrics
            checkpoints[seed] = rr_s.checkpoint_path

        if promotion_failed_reason is not None:
            state["failed_promotion"] = int(state["failed_promotion"]) + 1
            state["memory_seq"] = int(state["memory_seq"]) + 1
            mem_id = memory_event_id_for(group, int(state["memory_seq"]))
            _emit_memory(
                runtime, event_id=mem_id, candidate_id=candidate_id, group=group,
                config_id=config_to_try.config_id, config_hash=config_to_try.config_hash,
                agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
                status="failed_promotion_run", search_mse_gain_pct=screen["mse_gain_pct"],
                search_mae_regression_pct=screen["mae_regression_pct"],
                failure_reason=promotion_failed_reason, promoted=False,
            )
            _emit_status(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, status="failed_promotion_run",
                failure_reason=promotion_failed_reason,
            )
            _emit_candidate(
                runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
                config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
                agent_version_hash=agent_version_hash, parent_best_id=parent_best_config_id,
                hypothesis=hypothesis, evidence=evidence, memory_refs=memory_refs, status="failed_promotion_run",
            )
            state["candidates"].append(
                {
                    "candidate_id": candidate_id,
                    "memory_event_id": mem_id,
                    "status": "failed_promotion_run",
                    "config_id": config_to_try.config_id,
                    "config_hash": config_to_try.config_hash,
                    "config": config_to_try.four_fields(),
                    "seed0_mse": float(rr0.metrics.mse),
                    "seed0_mae": float(rr0.metrics.mae),
                    "search_mse": float(rr0.metrics.mse),
                    "search_mae": float(rr0.metrics.mae),
                    "screening": screen,
                    "failure_reason": promotion_failed_reason,
                    "failure_detail": promotion_failed_detail,
                    "hypothesis": hypothesis,
                    "evidence": evidence,
                    "memory_refs": memory_refs,
                    "agent_version_id": agent_version_id,
                    "promoted": False,
                }
            )
            if group == "C" and int(state["valid"]) == int(config.meta_rsi.d_trigger_after_valid_candidates) and not state["meta_triggered"]:
                state["meta_triggered"] = True
                persist()
                _trigger_meta(runtime, state)
            persist()
            continue

        from evaluator.metrics import average_metrics

        cand_mean = average_metrics([cand_per_seed[s] for s in sorted(cand_per_seed.keys())])
        promo = promotion_decision(cand_per_seed, cand_mean, best.per_seed_metrics, best.mean_metrics, config)
        final_status = "promoted" if promo["passed"] else "rejected_promotion"
        if promo["passed"]:
            new_best = build_best_state(config_to_try, checkpoints, cand_per_seed, source=candidate_id)
            best = new_best
            state["best_state"] = new_best.to_dict()

        state["memory_seq"] = int(state["memory_seq"]) + 1
        mem_id = memory_event_id_for(group, int(state["memory_seq"]))
        _emit_memory(
            runtime, event_id=mem_id, candidate_id=candidate_id, group=group,
            config_id=config_to_try.config_id, config_hash=config_to_try.config_hash,
            agent_version_id=agent_version_id, agent_version_hash=agent_version_hash,
            status=final_status, search_mse_gain_pct=screen["mse_gain_pct"],
            search_mae_regression_pct=screen["mae_regression_pct"], failure_reason=None,
            promoted=bool(promo["passed"]),
        )
        _emit_status(
            runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
            config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash, status=final_status,
        )
        _emit_candidate(
            runtime, candidate_id=candidate_id, group=group, config_id=config_to_try.config_id,
            config_hash=config_to_try.config_hash, agent_version_id=agent_version_id,
            agent_version_hash=agent_version_hash, parent_best_id=parent_best_config_id,
            hypothesis=hypothesis, evidence=evidence, memory_refs=memory_refs, status=final_status,
        )
        state["candidates"].append(
            {
                "candidate_id": candidate_id,
                "memory_event_id": mem_id,
                "status": final_status,
                "config_id": config_to_try.config_id,
                "config_hash": config_to_try.config_hash,
                "config": config_to_try.four_fields(),
                "seed0_mse": float(rr0.metrics.mse),
                "seed0_mae": float(rr0.metrics.mae),
                "search_mse": float(cand_mean.mse),
                "search_mae": float(cand_mean.mae),
                "per_seed_mse": {str(s): float(cand_per_seed[s].mse) for s in sorted(cand_per_seed)},
                "per_seed_mae": {str(s): float(cand_per_seed[s].mae) for s in sorted(cand_per_seed)},
                "screening": screen,
                "promotion": promo,
                "hypothesis": hypothesis,
                "evidence": evidence,
                "memory_refs": memory_refs,
                "agent_version_id": agent_version_id,
                "promoted": bool(promo["passed"]),
            }
        )
        if group == "C" and int(state["valid"]) == int(config.meta_rsi.d_trigger_after_valid_candidates) and not state["meta_triggered"]:
            state["meta_triggered"] = True
            persist()
            _trigger_meta(runtime, state)
        persist()


def _attempted_configs(runtime: SearchRuntime, state: dict) -> list[ModelConfig]:
    by_id = {c.config_id: c for c in runtime.pools.search_pool}
    out = []
    for cid in state.get("attempted_config_ids", []):
        if cid in by_id:
            out.append(by_id[cid])
    return out


def _trigger_meta(runtime: SearchRuntime, state: dict) -> None:
    if runtime.meta_coordinator is None:
        return
    snapshot = {
        "d_history": _group_history_for_meta(state),
        "memory_events": [e for e in runtime.events.read_memory() if e.get("group") == "C"],
        "agent_metrics": _agent_metrics_for_meta(runtime, state),
    }
    runtime.meta_coordinator.on_valid_candidates(group="C", valid_count=int(state["valid"]), snapshot=snapshot)
