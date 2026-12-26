"""Persistent fit/LLM budget tracking (02 §5.1, 03 §7.2)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common.fs import atomic_write_json, read_json, read_jsonl

STAGES = ("lr_calibration", "baseline", "search", "meta_validation", "meta_audit")


class BudgetExhausted(RuntimeError):
    pass


class BudgetTracker:
    """Tracks model fit reservations (persisted) and LLM physical calls (counted from ledger)."""

    def __init__(self, config: Any, archive_dir: str | Path, enabled: bool = True):
        self.config = config
        self.archive_dir = Path(archive_dir)
        self.enabled = enabled
        self.state_path = self.archive_dir / "budget_state.json"
        self.llm_ledger_path = self.archive_dir / "llm_calls.jsonl"
        self._state = self._load_state()

    def _load_state(self) -> dict:
        state = read_json(self.state_path, default=None)
        if not isinstance(state, dict):
            state = {"fit_counts": {s: 0 for s in STAGES}, "auxiliary_fit_runs": 0}
        fit_counts = state.setdefault("fit_counts", {})
        for s in STAGES:
            fit_counts.setdefault(s, 0)
        state.setdefault("auxiliary_fit_runs", 0)
        return state

    def _persist(self) -> None:
        if self.enabled:
            atomic_write_json(self.state_path, self._state)

    # ---------- fits ----------
    def fit_counts(self) -> dict[str, int]:
        return dict(self._state["fit_counts"])

    def total_fits(self) -> int:
        return int(sum(self._state["fit_counts"].values()))

    def stage_limit(self, stage: str) -> int:
        b = self.config.budget
        limits = {
            "lr_calibration": int(b.lr_calibration_fits),
            "baseline": int(b.baseline_fits),
            "search": int(b.search_fit_limit),
            "meta_validation": int(b.meta_validation_fit_limit),
            "meta_audit": int(b.meta_audit_fit_limit),
        }
        if stage not in limits:
            raise KeyError(f"unknown fit stage: {stage}")
        return limits[stage]

    def can_reserve_fit(self, stage: str) -> tuple[bool, str | None]:
        if self._state["fit_counts"][stage] >= self.stage_limit(stage):
            return False, f"{stage}_fit_limit"
        if self.total_fits() >= int(self.config.budget.max_total_model_fits):
            return False, "max_total_model_fits"
        return True, None

    def reserve_fit(self, stage: str) -> None:
        ok, reason = self.can_reserve_fit(stage)
        if not ok:
            raise BudgetExhausted(reason or "budget_exhausted")
        self._state["fit_counts"][stage] += 1
        self._persist()

    # ---------- LLM calls ----------
    def llm_calls_used(self) -> int:
        if not self.enabled:
            return 0
        return len(read_jsonl(self.llm_ledger_path))

    def max_llm_calls(self) -> int:
        return int(self.config.budget.max_llm_calls)

    def can_call_llm(self) -> bool:
        return self.llm_calls_used() < self.max_llm_calls()

    def remaining(self) -> dict:
        fit_rem = {s: self.stage_limit(s) - self._state["fit_counts"][s] for s in STAGES}
        return {
            "llm_calls_remaining": self.max_llm_calls() - self.llm_calls_used(),
            "model_fits_remaining": int(self.config.budget.max_total_model_fits) - self.total_fits(),
            "fits_remaining_by_stage": fit_rem,
            "fits_used_by_stage": dict(self._state["fit_counts"]),
        }
