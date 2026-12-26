"""Meta-RSI coordinator: one revision after D's 2nd valid candidate, static validation, Tournament, activation (04 §8, 05 §2.3)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common.fs import REPO_ROOT, atomic_write_json, read_json, utc_now_iso
from loop.config_space import ConfigPools, build_config_pools
from loop.events import EventLogger
from loop.policy import policy_to_dict
from meta_rsi.agent_store import (
    AGENT_V0000_ID,
    activate_agent,
    create_agent_version,
    get_active_agent,
    load_agent_version,
)
from meta_rsi.meta_agent import (
    build_meta_context,
    call_meta_agent,
    validate_meta_proposal,
)
from meta_rsi.tournament import load_benchmark, run_tournament

CHILD_VERSION_ID = "agent_v0001"


class MetaRSICoordinator:
    def __init__(
        self,
        *,
        config: Any,
        archive_dir: str | Path,
        provider: Any,
        budget: Any,
        events: EventLogger | None = None,
        versions_dir: str | Path | None = None,
        pools: ConfigPools | None = None,
        repo_root: str | Path = REPO_ROOT,
    ):
        self.config = config
        self.archive_dir = Path(archive_dir)
        self.provider = provider
        self.budget = budget
        self.events = events if events is not None else EventLogger(self.archive_dir)
        self.versions_dir = Path(versions_dir) if versions_dir is not None else Path(repo_root) / "agent_versions"
        self.pools = pools if pools is not None else build_config_pools(config)
        self.repo_root = Path(repo_root)
        self.state_path = self.archive_dir / "state" / "meta_coordinator.json"
        state = read_json(self.state_path, default=None)
        if not isinstance(state, dict):
            state = {"revision_attempted": False}
        self.state = state

    def _persist(self) -> None:
        atomic_write_json(self.state_path, self.state)

    def _promotion_rules(self) -> dict:
        prom = self.config.meta_rsi.promotion
        mv = self.config.meta_rsi.meta_validation
        return {
            "min_mean_mse_gain_pct": float(prom.min_mean_mse_gain_pct),
            "max_single_episode_regression_pct": float(prom.max_single_episode_regression_pct),
            "max_token_ratio": float(prom.max_token_ratio),
            "episodes": int(mv.episodes),
            "choices_per_episode": int(mv.choices_per_episode),
            "description": (
                "Child is promoted only if parent and child each have 9 valid choices, child mean final best "
                "Meta-Validation MSE improves by >= 0.2% vs parent, every episode regresses <= 2% vs parent, and "
                "child Proposer total tokens <= 1.5x parent."
            ),
        }

    def record_revision_skipped(self, reason: str) -> None:
        if self.state.get("revision_attempted"):
            return
        self.state["revision_skipped_reason"] = reason
        self.state["revision_attempted"] = False
        self._persist()
        self.events.agent_event(
            event_type="meta_revision_skipped",
            agent_version_id=None,
            parent_version_id=AGENT_V0000_ID,
            agent_version_hash=None,
            result="skipped",
            extra={"reason": reason},
        )

    def on_valid_candidates(self, *, group: str, valid_count: int, snapshot: dict) -> Any:
        """Runs the single allowed revision only for group == C, valid_count == 2, and not attempted yet."""
        current = get_active_agent(versions_dir=self.versions_dir, archive_dir=self.archive_dir, config=self.config)
        trigger = int(self.config.meta_rsi.d_trigger_after_valid_candidates)
        if group != "C" or int(valid_count) != trigger or self.state.get("revision_attempted"):
            return current

        self.state["revision_attempted"] = True
        self.state["triggered_at"] = utc_now_iso()
        self.state["trigger_group"] = group
        self.state["trigger_valid_count"] = int(valid_count)
        self._persist()

        if not self.budget.can_call_llm():
            self._skip_budget()
            return current

        parent = current
        d_history = list(snapshot.get("d_history", []))
        frozen_memory = list(snapshot.get("memory_events", []))
        agent_metrics = dict(snapshot.get("agent_metrics", {}))
        context = build_meta_context(
            parent,
            d_history,
            frozen_memory,
            agent_metrics,
            allowed_problem_types=list(self.config.meta_rsi.allowed_problem_types),
            promotion_rules=self._promotion_rules(),
            policy_schema_version=int(self.config.meta_rsi.policy_schema_version),
        )
        visible_ids = set(context.get("visible_evidence_ids", []))
        outcome = call_meta_agent(
            self.provider,
            context,
            archive_dir=self.archive_dir,
            budget=self.budget,
            parent_version=parent,
            allowed_problem_types=list(self.config.meta_rsi.allowed_problem_types),
            visible_evidence_ids=visible_ids,
            repo_root=self.repo_root,
        )
        call_extra = {
            "physical_calls": outcome.physical_calls,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "total_tokens": outcome.total_tokens,
            "latency_ms": outcome.latency_ms,
        }
        if outcome.status == "budget_exhausted":
            self.events.agent_event(
                event_type="meta_proposal",
                agent_version_id=parent.agent_version_id,
                parent_version_id=parent.parent_version_id,
                agent_version_hash=parent.agent_version_hash,
                result="budget_exhausted",
                error_codes=outcome.error_codes,
                extra=call_extra,
            )
            self.state["revision_outcome"] = "skipped_budget_exhausted"
            self._persist()
            return current
        if outcome.status == "transport_failure":
            self.events.agent_event(
                event_type="meta_proposal",
                agent_version_id=parent.agent_version_id,
                parent_version_id=parent.parent_version_id,
                agent_version_hash=parent.agent_version_hash,
                result="provider_failure",
                error_codes=outcome.error_codes,
                extra=call_extra,
            )
            self.state["revision_outcome"] = "meta_provider_failure"
            self._persist()
            return current
        if outcome.status != "success" or outcome.proposal is None:
            self.events.agent_event(
                event_type="meta_proposal",
                agent_version_id=parent.agent_version_id,
                parent_version_id=parent.parent_version_id,
                agent_version_hash=parent.agent_version_hash,
                result="invalid_meta_proposal",
                error_codes=outcome.error_codes,
                extra=call_extra,
            )
            self.state["revision_outcome"] = "invalid_meta_proposal"
            self.state["meta_error_codes"] = list(outcome.error_codes)
            self._persist()
            return current

        proposal = outcome.proposal
        errors = validate_meta_proposal(
            proposal,
            visible_evidence_ids=visible_ids,
            allowed_problem_types=list(self.config.meta_rsi.allowed_problem_types),
            policy_schema_version=int(self.config.meta_rsi.policy_schema_version),
        )
        if errors:
            self.events.agent_event(
                event_type="meta_static_validation",
                agent_version_id=parent.agent_version_id,
                parent_version_id=parent.parent_version_id,
                agent_version_hash=parent.agent_version_hash,
                result="rejected",
                error_codes=errors,
                extra=call_extra,
            )
            self.state["revision_outcome"] = "invalid_meta_proposal"
            self.state["meta_error_codes"] = errors
            self._persist()
            return current

        self.events.agent_event(
            event_type="meta_static_validation",
            agent_version_id=parent.agent_version_id,
            parent_version_id=parent.parent_version_id,
            agent_version_hash=parent.agent_version_hash,
            result="passed",
            error_codes=[],
            extra={
                "problem_types": proposal.problem_types,
                "evidence_refs": proposal.evidence_refs,
                "change_summary": proposal.change_summary,
                "hypothesis": proposal.hypothesis,
                **call_extra,
            },
        )
        self.events.agent_event(
            event_type="meta_proposal",
            agent_version_id=parent.agent_version_id,
            parent_version_id=parent.parent_version_id,
            agent_version_hash=parent.agent_version_hash,
            result="static_valid",
            error_codes=[],
            extra={
                "change_summary": proposal.change_summary,
                "hypothesis": proposal.hypothesis,
                "problem_types": proposal.problem_types,
                "evidence_refs": proposal.evidence_refs,
                "expected_benefit": proposal.expected_benefit,
                "risk": proposal.risk,
                "prompt_sections": dict(proposal.prompt_sections),
                "strategy_policy": policy_to_dict(proposal.strategy_policy),
                **call_extra,
            },
        )

        # Create the immutable child version (max one child generation)
        child_dir = self.versions_dir / CHILD_VERSION_ID
        if child_dir.exists():
            child = load_agent_version(CHILD_VERSION_ID, versions_dir=self.versions_dir, config=self.config)
        else:
            child = create_agent_version(
                parent, proposal, CHILD_VERSION_ID, versions_dir=self.versions_dir, config=self.config
            )
        self.events.agent_event(
            event_type="agent_version_created",
            agent_version_id=child.agent_version_id,
            parent_version_id=parent.agent_version_id,
            agent_version_hash=child.agent_version_hash,
            result="created",
            extra={
                "change_summary": proposal.change_summary,
                "hypothesis": proposal.hypothesis,
                "problem_types": proposal.problem_types,
                "evidence_refs": proposal.evidence_refs,
                "prompt_sections": {k: child.prompt_sections[k] for k in child.prompt_sections},
                "strategy_policy": policy_to_dict(child.strategy_policy),
            },
        )

        # Paired Tournament on sealed Meta-Validation bank
        benchmark = load_benchmark("meta_validation", pools=self.pools, archive_dir=self.archive_dir)
        result = run_tournament(
            parent,
            child,
            benchmark,
            frozen_memory,
            provider=self.provider,
            archive_dir=self.archive_dir,
            budget=self.budget,
            config=self.config,
            events=self.events,
            repo_root=self.repo_root,
        )
        decision = result.decision
        active_id = parent.agent_version_id
        if decision == "promoted":
            activated = activate_agent(
                child.agent_version_id, versions_dir=self.versions_dir, archive_dir=self.archive_dir, config=self.config
            )
            active_id = activated.agent_version_id
        self.state["revision_outcome"] = decision
        self.state["child_version_id"] = child.agent_version_id
        self.state["child_agent_version_hash"] = child.agent_version_hash
        self.state["tournament_result"] = result.to_dict()
        self.state["final_active_agent_id"] = active_id
        self._persist()
        return get_active_agent(versions_dir=self.versions_dir, archive_dir=self.archive_dir, config=self.config)

    def _skip_budget(self) -> None:
        self.events.agent_event(
            event_type="meta_revision_skipped",
            agent_version_id=None,
            parent_version_id=AGENT_V0000_ID,
            agent_version_hash=None,
            result="skipped",
            extra={"reason": "budget_exhausted"},
        )
        self.state["revision_outcome"] = "skipped_budget_exhausted"
        self._persist()
