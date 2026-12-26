"""Sealed Meta-Validation / Meta-Audit benchmarks, paired Tournament and Meta-Audit (04 §6-§7)."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from common.fs import REPO_ROOT, read_json
from evaluator.metrics import RunMetrics, build_diagnostics, metrics_from_dict
from loop.config_space import ConfigPools, ModelConfig, make_config
from loop.policy import (
    build_policy_context,
    build_shortlist,
    derive_paired_seed,
    paired_seed_payload,
    policy_to_dict,
)
from loop.proposer import call_proposer
from loop.types import TournamentResult


class BenchmarkError(RuntimeError):
    pass


class RevealViolationError(RuntimeError):
    pass


@dataclass
class BenchmarkEntry:
    config: ModelConfig
    metrics: RunMetrics
    checkpoint_path: str | None = None


@dataclass
class SealedBenchmark:
    benchmark_id: str  # meta_validation | meta_audit
    entries: dict[str, BenchmarkEntry]
    baseline_config: ModelConfig
    baseline_metrics: RunMetrics
    revealed_ids: set = field(default_factory=set)

    def configs(self) -> list[ModelConfig]:
        return sorted((e.config for e in self.entries.values()), key=lambda c: c.config_id)

    def reveal(self, config_id: str) -> RunMetrics:
        """Reveal aggregated metrics only for the chosen configuration."""
        if config_id not in self.entries:
            raise RevealViolationError(f"config_id not in sealed benchmark: {config_id}")
        self.revealed_ids.add(config_id)
        return self.entries[config_id].metrics


# Backwards-compatible aliases used in the spec
MetaValidationBenchmark = SealedBenchmark
MetaAuditBenchmark = SealedBenchmark


def _entry_from_bank(e: dict) -> BenchmarkEntry:
    cfg = make_config(int(e["moving_avg"]), bool(e["individual"]), str(e["norm_mode"]), int(e["residual_mlp_hidden"]))
    if cfg.config_id != e.get("config_id"):
        raise BenchmarkError(f"meta_bank config_id mismatch: {cfg.config_id} != {e.get('config_id')}")
    if not e.get("seed0_metrics"):
        raise BenchmarkError(f"benchmark metrics missing for {cfg.config_id}; run make prepare-meta-bank / make meta-audit")
    return BenchmarkEntry(
        config=cfg,
        metrics=metrics_from_dict(e["seed0_metrics"]),
        checkpoint_path=e.get("checkpoint_path"),
    )


def load_benchmark(
    benchmark_id: str, *, pools: ConfigPools, archive_dir: str | Path = REPO_ROOT / "archive"
) -> SealedBenchmark:
    if benchmark_id not in ("meta_validation", "meta_audit"):
        raise BenchmarkError(f"invalid benchmark_id: {benchmark_id}")
    bank = read_json(Path(archive_dir) / "meta_bank.json")
    if not isinstance(bank, dict) or benchmark_id not in bank:
        raise BenchmarkError("archive/meta_bank.json missing; run make prepare-meta-bank first")
    entries: dict[str, BenchmarkEntry] = {}
    for e in bank[benchmark_id]:
        entry = _entry_from_bank(e)
        entries[entry.config.config_id] = entry
    base_all = bank.get("baseline_benchmark_metrics", {})
    base_metrics = base_all.get(benchmark_id)
    if not base_metrics:
        raise BenchmarkError(f"baseline {benchmark_id} metrics missing; run the corresponding prepare stage")
    return SealedBenchmark(
        benchmark_id=benchmark_id,
        entries=entries,
        baseline_config=pools.baseline,
        baseline_metrics=metrics_from_dict(base_metrics),
    )


def _run_episode_for_version(
    *,
    role: str,
    version: Any,
    benchmark: SealedBenchmark,
    benchmark_id: str,
    split_name: str,
    episode_seed: int,
    n_choices: int,
    config: Any,
    frozen_memory: list[dict],
    provider: Any,
    archive_dir: str | Path,
    budget: Any,
    events: Any,
    purposes: tuple[str, str],
    repo_root: str | Path,
) -> dict:
    """Run one independent episode for one Agent Version; only reveal chosen config metrics."""
    baseline_diag = build_diagnostics(benchmark.baseline_metrics)
    best_mse = float(benchmark.baseline_metrics.mse)
    best_diag = baseline_diag
    last_diag: dict | None = None
    selected: list[ModelConfig] = []
    choices_log: list[dict] = []
    tokens = 0
    latency_ms = 0.0
    valid_choices = 0
    invalid_choices = 0
    aborted_reason: str | None = None
    shortlist_size = int(config.search.candidate_shortlist_size)

    for choice_index in range(int(n_choices)):
        remaining = [c for c in benchmark.configs() if c.config_id not in {s.config_id for s in selected}]
        if not remaining:
            break
        base_seed = derive_paired_seed(benchmark_id, episode_seed, choice_index)
        policy = version.strategy_policy
        pool_size = min(shortlist_size, len(remaining))
        sl = build_shortlist(
            remaining,
            base_seed=base_seed,
            pool_size=pool_size,
            mode=policy.candidate_pool.mode,
            exploration_ratio=policy.candidate_pool.exploration_ratio,
            reference_configs=list(selected),
            best_config=benchmark.baseline_config,
        )
        sl_ids = [c.config_id for c in sl.configs]
        events.pool_manifest_event(
            group=None,
            benchmark_id=benchmark_id,
            proposal_index=choice_index,
            seed_payload=paired_seed_payload(benchmark_id, episode_seed, choice_index),
            base_seed=base_seed,
            agent_version_hash=version.agent_version_hash,
            mode=policy.candidate_pool.mode,
            exploration_ratio=policy.candidate_pool.exploration_ratio,
            shortlist_config_ids=sl_ids,
        )
        context = build_policy_context(
            version,
            best_diagnostics=best_diag,
            last_diagnostics=last_diag,
            memory_events=frozen_memory,
            shortlist=sl.configs,
            budget_remaining=budget.remaining(),
            split_name=split_name,
        )
        outcome = call_proposer(
            provider,
            version,
            context,
            archive_dir=archive_dir,
            budget=budget,
            group="C",
            candidate_id=None,
            proposal_index=choice_index,
            purposes=purposes,
            repo_root=repo_root,
        )
        tokens += int(outcome.total_tokens)
        latency_ms += float(outcome.latency_ms)

        if outcome.status == "budget_exhausted":
            aborted_reason = "budget_exhausted"
            choices_log.append(
                {
                    "choice_index": choice_index,
                    "shortlist_config_ids": sl_ids,
                    "valid": False,
                    "aborted": "budget_exhausted",
                    "error_codes": list(outcome.error_codes),
                    "tokens": outcome.total_tokens,
                    "latency_ms": outcome.latency_ms,
                }
            )
            break
        if outcome.status == "transport_failure":
            aborted_reason = "provider_failure"
            choices_log.append(
                {
                    "choice_index": choice_index,
                    "shortlist_config_ids": sl_ids,
                    "valid": False,
                    "aborted": outcome.last_outcome or "provider_failure",
                    "error_codes": list(outcome.error_codes),
                    "tokens": outcome.total_tokens,
                    "latency_ms": outcome.latency_ms,
                }
            )
            break
        if outcome.status == "invalid" or outcome.validated is None:
            invalid_choices += 1
            choices_log.append(
                {
                    "choice_index": choice_index,
                    "shortlist_config_ids": sl_ids,
                    "valid": False,
                    "aborted": "invalid_choices",
                    "error_codes": list(outcome.error_codes),
                    "tokens": outcome.total_tokens,
                    "latency_ms": outcome.latency_ms,
                }
            )
            break  # episode early terminates on invalid selection

        validated = outcome.validated
        chosen = validated.config
        if chosen.config_id not in sl_ids:
            # defensive: validator already guarantees membership
            raise RevealViolationError("chosen config outside shortlist")
        revealed_metrics = benchmark.reveal(chosen.config_id)
        diag = build_diagnostics(revealed_metrics)
        selected.append(chosen)
        last_diag = diag
        improved = float(revealed_metrics.mse) < best_mse
        if improved:
            best_mse = float(revealed_metrics.mse)
            best_diag = diag
        valid_choices += 1
        choices_log.append(
            {
                "choice_index": choice_index,
                "shortlist_config_ids": sl_ids,
                "valid": True,
                "chosen_config_id": chosen.config_id,
                "chosen_config_hash": chosen.config_hash,
                "revealed_metrics": diag,
                "best_so_far_after_choice": best_mse,
                "improved_best": bool(improved),
                "hypothesis": validated.hypothesis,
                "evidence": list(validated.evidence),
                "memory_refs": list(validated.memory_refs),
                "tokens": int(outcome.total_tokens),
                "latency_ms": float(outcome.latency_ms),
            }
        )

    return {
        "role": role,
        "agent_version_id": version.agent_version_id,
        "agent_version_hash": version.agent_version_hash,
        "episode_seed": int(episode_seed),
        "baseline_mse": float(benchmark.baseline_metrics.mse),
        "final_best_mse": float(best_mse),
        "valid_choices": int(valid_choices),
        "invalid_choices": int(invalid_choices),
        "aborted_reason": aborted_reason,
        "choices": choices_log,
        "tokens": int(tokens),
        "latency_ms": float(latency_ms),
    }


def evaluate_tournament_decision(
    *,
    per_episode_parent: list[float],
    per_episode_child: list[float],
    parent_valid_choices: int,
    child_valid_choices: int,
    parent_tokens: int,
    child_tokens: int,
    n_episodes: int,
    n_choices: int,
    config: Any,
    invalid_details: list[dict],
    abort_reasons: set[str],
) -> tuple[str, float, str]:
    """Pure promotion decision logic for Tournament (04 §6.3), boundary-exact via Decimal."""
    p_mean = sum(per_episode_parent) / len(per_episode_parent)
    c_mean = sum(per_episode_child) / len(per_episode_child)
    p_mean_d = Decimal(str(p_mean))
    c_mean_d = Decimal(str(c_mean))
    improve = (p_mean_d - c_mean_d) / max(p_mean_d, Decimal("1e-12"))
    improve_pct = float(improve * Decimal("100"))

    prom = config.meta_rsi.promotion
    min_gain = Decimal(str(float(prom.min_mean_mse_gain_pct)))
    max_ep_reg = Decimal(str(float(prom.max_single_episode_regression_pct)))
    max_tok_ratio = Decimal(str(float(prom.max_token_ratio)))

    expected_choices = n_episodes * n_choices
    # Actual invalid Agent choices are evidenced by invalid_details (outputs rejected after repair).
    # Incomplete episodes caused solely by a provider/budget abort are NOT attributed to the agent.
    if abort_reasons:
        reasons = sorted(abort_reasons)
        if invalid_details:
            reasons.append("invalid_choices")
            reasons.append(f"invalid_choice_count={len(invalid_details)}")
        return "inconclusive", improve_pct, ";".join(reasons)
    has_invalid_choices = (
        int(parent_valid_choices) < expected_choices
        or int(child_valid_choices) < expected_choices
        or bool(invalid_details)
    )
    if has_invalid_choices:
        reasons = [
            "invalid_choices",
            f"parent_valid_choices={parent_valid_choices}",
            f"child_valid_choices={child_valid_choices}",
        ]
        if invalid_details:
            reasons.append(f"violation_categories={sorted({str(x['error_codes']) for x in invalid_details})}")
        return "rejected", improve_pct, ";".join(reasons)

    failed: list[str] = []
    if not (improve * Decimal("100") >= min_gain):
        failed.append(f"improvement_below_threshold({improve_pct:.4f}%<{float(min_gain)}%)")
    for p_ep, c_ep in zip(per_episode_parent, per_episode_child):
        p_d = Decimal(str(p_ep))
        c_d = Decimal(str(c_ep))
        reg = (c_d - p_d) / max(p_d, Decimal("1e-12"))
        if reg * Decimal("100") > max_ep_reg:
            failed.append(f"episode_regression_above_limit({float(reg * 100):.4f}%>{float(max_ep_reg)}%)")
    p_tok_d = Decimal(int(parent_tokens))
    c_tok_d = Decimal(int(child_tokens))
    if p_tok_d == 0:
        tok_ok = c_tok_d == 0
    else:
        tok_ok = c_tok_d <= max_tok_ratio * p_tok_d
    if not tok_ok:
        failed.append(f"token_ratio_above_limit(child={child_tokens},parent={parent_tokens})")
    if not failed:
        return "promoted", improve_pct, "all_promotion_conditions_met"
    return "rejected", improve_pct, ";".join(failed)


def meta_audit_gate(coordinator_state: dict) -> tuple[bool, str]:
    """Meta-Audit runs only after a promoted child is the locked final D agent (04 §7)."""
    if (
        coordinator_state.get("revision_outcome") == "promoted"
        and coordinator_state.get("final_active_agent_id") == coordinator_state.get("child_version_id")
        and coordinator_state.get("child_version_id")
    ):
        return True, "child_promoted"
    return False, "not_applicable_no_promoted_child"


def run_tournament(
    parent: Any,
    child: Any,
    benchmark: SealedBenchmark,
    frozen_d_memory: list[dict],
    *,
    provider: Any,
    archive_dir: str | Path,
    budget: Any,
    config: Any,
    events: Any,
    repo_root: str | Path = REPO_ROOT,
) -> TournamentResult:
    """3 episodes x 3 sequential choices on the same 12-config Meta-Validation bank."""
    if benchmark.benchmark_id != "meta_validation":
        raise BenchmarkError("run_tournament requires meta_validation benchmark")
    mv_cfg = config.meta_rsi.meta_validation
    n_episodes = int(mv_cfg.episodes)
    n_choices = int(mv_cfg.choices_per_episode)
    episode_seeds = [int(s) for s in mv_cfg.episode_seeds]
    if len(episode_seeds) != n_episodes:
        raise BenchmarkError("episode_seeds length must equal episodes")

    frozen_ids = [e.get("event_id") for e in frozen_d_memory]
    version_results: dict[str, dict] = {}
    global_abort: str | None = None

    for role, version in (("parent", parent), ("child", child)):
        episodes = []
        tokens_total = 0
        latency_total = 0.0
        valid_total = 0
        for ep_seed in episode_seeds:
            if global_abort is not None:
                episodes.append(
                    {
                        "role": role,
                        "agent_version_id": version.agent_version_id,
                        "agent_version_hash": version.agent_version_hash,
                        "episode_seed": ep_seed,
                        "baseline_mse": float(benchmark.baseline_metrics.mse),
                        "final_best_mse": float(benchmark.baseline_metrics.mse),
                        "valid_choices": 0,
                        "invalid_choices": 0,
                        "aborted_reason": "not_run_after_abort",
                        "choices": [],
                        "tokens": 0,
                        "latency_ms": 0.0,
                    }
                )
                continue
            ep = _run_episode_for_version(
                role=role,
                version=version,
                benchmark=benchmark,
                benchmark_id="meta_validation",
                split_name="meta_validation",
                episode_seed=ep_seed,
                n_choices=n_choices,
                config=config,
                frozen_memory=frozen_d_memory,
                provider=provider,
                archive_dir=archive_dir,
                budget=budget,
                events=events,
                purposes=("tournament_proposer", "tournament_repair"),
                repo_root=repo_root,
            )
            episodes.append(ep)
            tokens_total += ep["tokens"]
            latency_total += ep["latency_ms"]
            valid_total += ep["valid_choices"]
            if ep["aborted_reason"] in ("budget_exhausted", "provider_failure"):
                global_abort = ep["aborted_reason"]
        version_results[role] = {
            "agent_version_id": version.agent_version_id,
            "agent_version_hash": version.agent_version_hash,
            "strategy_policy": policy_to_dict(version.strategy_policy),
            "episodes": episodes,
            "tokens": int(tokens_total),
            "latency_ms": float(latency_total),
            "valid_choices": int(valid_total),
        }

    parent_res = version_results["parent"]
    child_res = version_results["child"]
    per_ep_parent = [float(e["final_best_mse"]) for e in parent_res["episodes"]]
    per_ep_child = [float(e["final_best_mse"]) for e in child_res["episodes"]]
    parent_mean = float(sum(per_ep_parent) / len(per_ep_parent))
    child_mean = float(sum(per_ep_child) / len(per_ep_child))
    parent_tokens = int(parent_res["tokens"])
    child_tokens = int(child_res["tokens"])

    parent_invalid = int(parent_res["valid_choices"]) < n_episodes * n_choices
    child_invalid = int(child_res["valid_choices"]) < n_episodes * n_choices
    invalid_details = []
    for role, res in (("parent", parent_res), ("child", child_res)):
        for ep in res["episodes"]:
            if ep["valid_choices"] < n_choices:
                for c in ep["choices"]:
                    if not c.get("valid") and c.get("aborted") == "invalid_choices":
                        invalid_details.append({"role": role, "episode_seed": ep["episode_seed"], "error_codes": c.get("error_codes")})
    abort_reasons = set()
    for res in (parent_res, child_res):
        for ep in res["episodes"]:
            if ep["aborted_reason"] in ("budget_exhausted", "provider_failure"):
                abort_reasons.add(ep["aborted_reason"])
    if global_abort in ("budget_exhausted", "provider_failure"):
        abort_reasons.add(global_abort)

    decision, improve_pct, reason_str = evaluate_tournament_decision(
        per_episode_parent=per_ep_parent,
        per_episode_child=per_ep_child,
        parent_valid_choices=int(parent_res["valid_choices"]),
        child_valid_choices=int(child_res["valid_choices"]),
        parent_tokens=parent_tokens,
        child_tokens=child_tokens,
        n_episodes=n_episodes,
        n_choices=n_choices,
        config=config,
        invalid_details=invalid_details,
        abort_reasons=abort_reasons,
    )
    if parent.agent_version_hash and child.agent_version_hash and decision == "promoted":
        pass  # hashes already verified by load_agent_version before the tournament

    result = TournamentResult(
        decision=decision,
        parent_mean_best_mse=float(parent_mean),
        child_mean_best_mse=float(child_mean),
        improve_pct=float(improve_pct),
        per_episode_parent=per_ep_parent,
        per_episode_child=per_ep_child,
        parent_valid_choices=int(parent_res["valid_choices"]),
        child_valid_choices=int(child_res["valid_choices"]),
        parent_tokens=parent_tokens,
        child_tokens=child_tokens,
        reason=reason_str,
    )
    events.agent_event(
        event_type="tournament",
        agent_version_id=child.agent_version_id,
        parent_version_id=parent.agent_version_id,
        agent_version_hash=child.agent_version_hash,
        result=decision,
        extra={
            "benchmark_id": "meta_validation",
            "parent": parent_res,
            "child": child_res,
            "tournament_result": result.to_dict(),
            "frozen_d_memory_event_ids": frozen_ids,
        },
    )
    return result


def run_meta_audit(
    parent: Any,
    final_agent: Any,
    benchmark: SealedBenchmark,
    frozen_d_memory: list[dict],
    *,
    provider: Any,
    archive_dir: str | Path,
    budget: Any,
    config: Any,
    events: Any,
    repo_root: str | Path = REPO_ROOT,
) -> dict:
    """Single-use sanity check on the 6-config Meta-Audit bank; never changes active pointer."""
    if benchmark.benchmark_id != "meta_audit":
        raise BenchmarkError("run_meta_audit requires meta_audit benchmark")
    ma_cfg = config.meta_rsi.meta_audit
    episode_seed = int(ma_cfg.episode_seed)
    n_choices = int(ma_cfg.choices)

    versions_out: dict[str, dict] = {}
    global_abort: str | None = None
    for role, version in (("parent_template", parent), ("final_c_agent", final_agent)):
        if global_abort is not None:
            versions_out[role] = {
                "role": role,
                "agent_version_id": version.agent_version_id,
                "agent_version_hash": version.agent_version_hash,
                "baseline_mse": float(benchmark.baseline_metrics.mse),
                "final_best_mse": float(benchmark.baseline_metrics.mse),
                "valid_choices": 0,
                "invalid_choices": 0,
                "aborted_reason": "not_run_after_abort",
                "choices": [],
                "tokens": 0,
                "latency_ms": 0.0,
            }
            continue
        ep = _run_episode_for_version(
            role=role,
            version=version,
            benchmark=benchmark,
            benchmark_id="meta_audit",
            split_name="meta_audit",
            episode_seed=episode_seed,
            n_choices=n_choices,
            config=config,
            frozen_memory=frozen_d_memory,
            provider=provider,
            archive_dir=archive_dir,
            budget=budget,
            events=events,
            purposes=("meta_audit_proposer", "meta_audit_repair"),
            repo_root=repo_root,
        )
        versions_out[role] = ep
        if ep["aborted_reason"] in ("budget_exhausted", "provider_failure"):
            global_abort = ep["aborted_reason"]

    out = {
        "status": "completed" if global_abort is None else f"inconclusive:{global_abort}",
        "benchmark_id": "meta_audit",
        "episode_seed": episode_seed,
        "choices_per_version": n_choices,
        "baseline_mse": float(benchmark.baseline_metrics.mse),
        "parent_version_id": parent.agent_version_id,
        "final_agent_version_id": final_agent.agent_version_id,
        "final_agent_version_hash": final_agent.agent_version_hash,
        "versions": versions_out,
        "note": "Single-use post-lock sanity check; results are never fed back to any agent and do not change active_agent.json.",
        "frozen_d_memory_event_ids": [e.get("event_id") for e in frozen_d_memory],
    }
    events.agent_event(
        event_type="meta_audit",
        agent_version_id=final_agent.agent_version_id,
        parent_version_id=parent.agent_version_id,
        agent_version_hash=final_agent.agent_version_hash,
        result=out["status"],
        extra={"meta_audit": out},
    )
    return out
