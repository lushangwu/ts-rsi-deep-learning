"""Append-only JSONL event logging for search events, strategy memory and agent events (03 §7, 04 §8)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common.fs import append_jsonl, read_jsonl, utc_now_iso


class EventLogger:
    """Writes search_events.jsonl / strategy_memory.jsonl / agent_events.jsonl under archive_dir."""

    def __init__(self, archive_dir: str | Path, enabled: bool = True):
        self.archive_dir = Path(archive_dir)
        self.enabled = enabled
        self.search_events_path = self.archive_dir / "search_events.jsonl"
        self.memory_path = self.archive_dir / "strategy_memory.jsonl"
        self.agent_events_path = self.archive_dir / "agent_events.jsonl"

    # ---------- search_events.jsonl ----------
    def _emit_search(self, event: dict) -> dict:
        if self.enabled:
            append_jsonl(self.search_events_path, event)
        return event

    def candidate_event(
        self,
        *,
        candidate_id: str,
        group: str,
        config_id: str | None,
        config_hash: str | None,
        agent_version_id: str | None,
        agent_version_hash: str | None,
        parent_best_id: str | None,
        hypothesis: str | None,
        evidence: list | None,
        memory_refs: list | None,
        status: str,
        created_at: str | None = None,
    ) -> dict:
        return self._emit_search(
            {
                "event_type": "candidate",
                "candidate_id": candidate_id,
                "group": group,
                "config_id": config_id,
                "config_hash": config_hash,
                "agent_version_id": agent_version_id,
                "agent_version_hash": agent_version_hash,
                "parent_best_id": parent_best_id,
                "hypothesis": hypothesis,
                "evidence": evidence,
                "memory_refs": memory_refs,
                "status": status,
                "created_at": created_at or utc_now_iso(),
            }
        )

    def run_event(
        self,
        *,
        run_id: str,
        candidate_id: str | None,
        group: str | None,
        config_id: str,
        config_hash: str,
        seed: int,
        split: str,
        status: str,
        metrics: Any = None,
        wall_seconds: float | None = None,
        n_params: int | None = None,
        agent_version_id: str | None = None,
        agent_version_hash: str | None = None,
        checkpoint_path: str | None = None,
        failure_reason: str | None = None,
        eval_seconds: float | None = None,
        timestamp: str | None = None,
    ) -> dict:
        m = metrics
        event = {
            "event_type": "run",
            "run_id": run_id,
            "candidate_id": candidate_id,
            "group": group,
            "config_id": config_id,
            "config_hash": config_hash,
            "seed": int(seed),
            "split": split,
            "status": status,
            "mse": float(m.mse) if m is not None else None,
            "mae": float(m.mae) if m is not None else None,
            "horizon_mse": {k: float(v["mse"]) for k, v in m.horizon_groups.items()} if m is not None else None,
            "horizon_mae": {k: float(v["mae"]) for k, v in m.horizon_groups.items()} if m is not None else None,
            "per_variable_mse": {k: float(v["mse"]) for k, v in m.variables.items()} if m is not None else None,
            "per_variable_mae": {k: float(v["mae"]) for k, v in m.variables.items()} if m is not None else None,
            "forecast_distribution": dict(m.forecast_distribution) if m is not None else None,
            "wall_seconds": None if wall_seconds is None else float(wall_seconds),
            "eval_seconds": None if eval_seconds is None else float(eval_seconds),
            "n_params": None if n_params is None else int(n_params),
            "agent_version_id": agent_version_id,
            "agent_version_hash": agent_version_hash,
            "checkpoint_path": checkpoint_path,
            "failure_reason": failure_reason,
            "timestamp": timestamp or utc_now_iso(),
        }
        return self._emit_search(event)

    def status_event(
        self,
        *,
        candidate_id: str,
        group: str,
        config_id: str | None,
        config_hash: str | None,
        agent_version_id: str | None,
        agent_version_hash: str | None,
        status: str,
        failure_reason: str | None = None,
        timestamp: str | None = None,
    ) -> dict:
        return self._emit_search(
            {
                "event_type": "status",
                "candidate_id": candidate_id,
                "group": group,
                "config_id": config_id,
                "config_hash": config_hash,
                "agent_version_id": agent_version_id,
                "agent_version_hash": agent_version_hash,
                "status": status,
                "failure_reason": failure_reason,
                "timestamp": timestamp or utc_now_iso(),
            }
        )

    def pool_manifest_event(
        self,
        *,
        group: str | None,
        benchmark_id: str | None,
        proposal_index: int,
        seed_payload: dict,
        base_seed: int,
        agent_version_hash: str,
        mode: str,
        exploration_ratio: float,
        shortlist_config_ids: list[str],
        timestamp: str | None = None,
    ) -> dict:
        return self._emit_search(
            {
                "event_type": "pool_manifest",
                "group": group,
                "benchmark_id": benchmark_id,
                "proposal_index": int(proposal_index),
                "seed_payload": seed_payload,
                "base_seed": int(base_seed),
                "agent_version_hash": agent_version_hash,
                "mode": mode,
                "exploration_ratio": float(exploration_ratio),
                "shortlist_config_ids": list(shortlist_config_ids),
                "timestamp": timestamp or utc_now_iso(),
            }
        )

    # ---------- strategy_memory.jsonl ----------
    def memory_event(
        self,
        *,
        event_id: str,
        candidate_id: str,
        group: str,
        config_id: str,
        config_hash: str,
        agent_version_id: str | None,
        agent_version_hash: str | None,
        status: str,
        search_mse_gain_pct: float | None,
        search_mae_regression_pct: float | None,
        failure_reason: str | None,
        promoted: bool,
        timestamp: str | None = None,
    ) -> dict:
        event = {
            "event_id": event_id,
            "candidate_id": candidate_id,
            "group": group,
            "config_id": config_id,
            "config_hash": config_hash,
            "agent_version_id": agent_version_id,
            "agent_version_hash": agent_version_hash,
            "status": status,
            "search_mse_gain_pct": search_mse_gain_pct,
            "search_mae_regression_pct": search_mae_regression_pct,
            "failure_reason": failure_reason,
            "promoted": bool(promoted),
            "timestamp": timestamp or utc_now_iso(),
        }
        if self.enabled:
            append_jsonl(self.memory_path, event)
        return event

    def read_memory(self) -> list[dict]:
        return read_jsonl(self.memory_path)

    # ---------- agent_events.jsonl ----------
    def agent_event(
        self,
        *,
        event_type: str,
        agent_version_id: str | None,
        parent_version_id: str | None,
        agent_version_hash: str | None,
        result: Any = None,
        error_codes: list[str] | None = None,
        extra: dict | None = None,
        timestamp: str | None = None,
    ) -> dict:
        event = {
            "event_type": event_type,
            "agent_version_id": agent_version_id,
            "parent_version_id": parent_version_id,
            "agent_version_hash": agent_version_hash,
            "result": result,
            "error_codes": error_codes,
            "timestamp": timestamp or utc_now_iso(),
        }
        if extra:
            for k, v in extra.items():
                if k not in event:
                    event[k] = v
        if self.enabled:
            append_jsonl(self.agent_events_path, event)
        return event


def candidate_id_for(group: str, seq: int) -> str:
    return f"cand_{group.lower()}_{seq:04d}"


def memory_event_id_for(group: str, seq: int) -> str:
    return f"mem_{group.lower()}_{seq:04d}"
