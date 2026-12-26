"""Search state machine: transition table, counters, stop boundaries, budget priority, D meta trigger, resume."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from common.fs import read_json, read_jsonl
from evaluator.metrics import NonFiniteOutputError
from llm.provider import FakeProvider
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools, make_config
from loop.events import EventLogger
from loop.search import (
    AgentStoreAdapter,
    SearchRuntime,
    _run_one_seed,
    run_search_group,
)
from loop.types import build_best_state
from meta_rsi.agent_store import ensure_agent_v0000
from tests.helpers import ROOT, FakeEvaluator, FakeTrainer, ScriptedProvider, clone_cfg, make_metrics, metrics_lookup


def setup_env(tmp_path, cfg, *, target_valid=2, max_attempts=4, max_invalid=2, metrics_fn=None, trainer=None, provider=None, extra=None):
    overrides = {
        "search.target_valid_candidates": target_valid,
        "search.max_attempts_per_group": max_attempts,
        "search.max_final_invalid_proposals_per_group": max_invalid,
    }
    if extra:
        overrides.update(extra)
    cfg2 = clone_cfg(cfg, **overrides)
    pools = build_config_pools(cfg2)
    archive = tmp_path / "archive"
    versions = tmp_path / "versions"
    archive.mkdir(parents=True, exist_ok=True)
    events = EventLogger(archive)
    budget = BudgetTracker(cfg2, archive)
    ensure_agent_v0000(versions_dir=versions, archive_dir=archive, config=cfg2, repo_root=ROOT)
    baseline = build_best_state(
        pools.baseline,
        {s: str(tmp_path / f"base_{s}.pt") for s in range(3)},
        {s: make_metrics(0.5 + 0.001 * s) for s in range(3)},
        "baseline",
    )
    trainer = trainer if trainer is not None else FakeTrainer()
    evaluator = FakeEvaluator(metrics_fn or metrics_lookup({}))
    provider = provider if provider is not None else FakeProvider()
    return {
        "cfg": cfg2,
        "pools": pools,
        "archive": archive,
        "versions": versions,
        "events": events,
        "budget": budget,
        "baseline": baseline,
        "trainer": trainer,
        "evaluator": evaluator,
        "provider": provider,
        "tmp": tmp_path,
    }


def make_runtime(env, group, *, meta_coordinator=None, provider=None, resume=True):
    return SearchRuntime(
        experiment=env["cfg"],
        pools=env["pools"],
        baseline=env["baseline"],
        trainer=env["trainer"],
        evaluator=env["evaluator"],
        events=env["events"],
        memory=env["events"],
        budget=env["budget"],
        provider=None if group == "A" else (provider or env["provider"]),
        agent_store=None if group == "A" else AgentStoreAdapter(versions_dir=env["versions"], archive_dir=env["archive"], config=env["cfg"]),
        meta_coordinator=meta_coordinator,
        artifacts=None,
        lr=0.001,
        archive_dir=env["archive"],
        versions_dir=env["versions"],
        resume=resume,
        verify_checkpoint_metadata=False,
        repo_root=ROOT,
    )


def a_order(cfg, pools):
    order = sorted(pools.search_pool, key=lambda c: c.config_id)
    random.Random(int(cfg.search.random_search_seed)).shuffle(order)
    return order


def context_from_messages(messages):
    for m in messages:
        if m.get("role") == "user":
            txt = str(m.get("content", "")).lstrip()
            try:
                obj, _ = json.JSONDecoder().raw_decode(txt)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return {}


def valid_proposal_reply(messages, pick_index=0):
    ctx = context_from_messages(messages)
    cands = ctx.get("available_candidate_configs", [])
    pick = cands[pick_index % len(cands)]
    val = float(ctx["evidence_values"]["best.search_mse"])
    return json.dumps(
        {
            "hypothesis": "state machine test",
            "evidence": [f"best.search_mse = {val:.4f}"],
            "config": {
                "moving_avg": pick["moving_avg"],
                "individual": pick["individual"],
                "norm_mode": pick["norm_mode"],
                "residual_mlp_hidden": pick["residual_mlp_hidden"],
            },
            "expected_effect": "lower mse",
            "risk": "rejected",
            "memory_refs": [],
        }
    )


# ---------------------------------------------------------------------------
# transition table rows
# ---------------------------------------------------------------------------
def test_failed_run_then_promoted_counts(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=2, metrics_fn=metrics_lookup({}))
    order = a_order(env["cfg"], env["pools"])
    bad_cfg = order[0].config_id
    env["trainer"] = FakeTrainer(fail_on=lambda c, s: RuntimeError("boom") if c.config_id == bad_cfg else None)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.4 + 0.001 * seed))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.candidate_attempt_count == 2
    assert summary.valid_candidate_count == 1
    assert summary.failed_candidate_count == 1
    assert summary.failed_promotion_count == 0
    assert summary.best_state.source == "cand_a_0002"
    assert summary.best_state.config.config_hash == order[1].config_hash
    memory = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert [m["status"] for m in memory] == ["failed_run", "promoted"]
    assert memory[0]["failure_reason"] == "training_exception" and memory[0]["search_mse_gain_pct"] is None
    assert memory[0]["agent_version_id"] is None and memory[0]["agent_version_hash"] is None
    assert memory[1]["promoted"] is True and memory[1]["failure_reason"] is None
    assert memory[1]["search_mse_gain_pct"] > 0
    # seed 0 failure still emitted failed run event; second candidate trained 3 seeds
    run_events = [e for e in read_jsonl(env["archive"] / "search_events.jsonl") if e["event_type"] == "run"]
    assert any(e["status"] == "failed" and e["failure_reason"] == "training_exception" and e["seed"] == 0 for e in run_events)
    assert {e["seed"] for e in run_events if e["status"] == "success"} == {0, 1, 2}
    assert env["trainer"].fits == 3  # 3 successful fits for the promoted candidate
    # memory ids and candidate ids follow naming
    assert memory[0]["event_id"] == "mem_a_0001" and memory[0]["candidate_id"] == "cand_a_0001"


def test_evaluation_failures_reasons(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=1)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.4), fail_on=lambda ck, split: NonFiniteOutputError("nan"))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.failed_candidate_count == 1 and summary.valid_candidate_count == 0
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert mem[0]["status"] == "failed_run" and mem[0]["failure_reason"] == "non_finite_output"


def test_rejected_screening_counts_valid_and_writes_memory(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=1, metrics_fn=metrics_lookup({}))
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.candidate_attempt_count == 1
    assert summary.valid_candidate_count == 1
    assert summary.best_state.source == "baseline"
    assert env["trainer"].fits == 1
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert mem[0]["status"] == "rejected_screening"
    assert mem[0]["failure_reason"] is None and mem[0]["promoted"] is False
    assert mem[0]["search_mse_gain_pct"] == pytest.approx(0.0, abs=1e-9)
    assert summary.candidates[0]["status"] == "rejected_screening"


def test_rejected_promotion_same_seed_wins_fail(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=1)
    # seed0 passes screening (0.45 vs 0.5) but seeds 1/2 are worse -> only 1 same-seed win -> rejected
    def fn(cid, seed, split):
        return make_metrics({0: 0.45, 1: 0.52, 2: 0.52}[seed])

    env["evaluator"] = FakeEvaluator(fn)
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.valid_candidate_count == 1
    assert summary.best_state.source == "baseline"
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert mem[0]["status"] == "rejected_promotion"
    assert mem[0]["promoted"] is False and mem[0]["failure_reason"] is None
    assert mem[0]["search_mse_gain_pct"] == pytest.approx(10.0, abs=1e-6)
    assert summary.candidates[0]["promotion"]["same_seed_mse_wins"] == 1
    assert "same_seed_wins" in summary.candidates[0]["promotion"]["failed_conditions"]
    assert env["trainer"].fits == 3


def test_promoted_updates_best_state(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=1)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.45 + 0.0005 * seed))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.valid_candidate_count == 1
    assert summary.best_state.source == "cand_a_0001"
    assert set(summary.best_state.checkpoints.keys()) == {0, 1, 2}
    assert summary.best_state.mean_metrics.mse == pytest.approx((0.45 + 0.4505 + 0.451) / 3)
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert mem[0]["status"] == "promoted" and mem[0]["promoted"] is True
    assert env["trainer"].fits == 3 and summary.candidate_attempt_count == 1


def test_failed_promotion_run_counts_valid_not_attempt(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=1, max_attempts=1)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.45 + 0.0005 * seed))
    env["trainer"] = FakeTrainer(fail_on=lambda c, s: RuntimeError("seed1 fail") if s == 1 else None)
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.candidate_attempt_count == 1
    assert summary.valid_candidate_count == 1
    assert summary.failed_promotion_count == 1
    assert summary.failed_candidate_count == 0
    assert summary.best_state.source == "baseline"
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert mem[0]["status"] == "failed_promotion_run"
    assert mem[0]["failure_reason"] == "training_exception"
    assert mem[0]["search_mse_gain_pct"] == pytest.approx(10.0, abs=1e-6)
    assert mem[0]["promoted"] is False
    assert summary.candidates[0]["status"] == "failed_promotion_run"
    assert env["trainer"].fits == 1  # seed0 success only; failed seed1 attempt did not increment fits counter


# ---------------------------------------------------------------------------
# C/D invalid & duplicate proposals
# ---------------------------------------------------------------------------
def test_invalid_and_duplicate_proposal_no_attempt_and_limit(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=6, max_attempts=8, max_invalid=2)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))

    captured = {}

    def good_first(messages):
        reply = valid_proposal_reply(messages, 0)
        ctx = context_from_messages(messages)
        captured["attempted_cfg"] = ctx["available_candidate_configs"][0]
        return reply

    def duplicate_reply(messages):
        pick = captured["attempted_cfg"]
        return json.dumps(
            {
                "hypothesis": "duplicate",
                "evidence": ["best.search_mse = 0.5"],
                "config": {
                    "moving_avg": pick["moving_avg"],
                    "individual": pick["individual"],
                    "norm_mode": pick["norm_mode"],
                    "residual_mlp_hidden": pick["residual_mlp_hidden"],
                },
                "expected_effect": "e",
                "risk": "r",
                "memory_refs": [],
            }
        )

    provider = ScriptedProvider(
        [
            "```json\n{}\n```",  # invalid_json -> repair
            "still not json",  # invalid -> invalid_proposal
            good_first,  # valid proposal -> attempt (rejected at screening)
            duplicate_reply,  # config not in shortlist -> repair
            duplicate_reply,  # duplicate_proposal
        ]
    )
    summary = run_search_group("B", make_runtime(env, "B", provider=provider))
    assert summary.candidate_attempt_count == 1
    assert summary.valid_candidate_count == 1
    assert summary.invalid_proposal_count == 2
    assert summary.duplicate_proposal_count == 1
    assert summary.stop_reason == "max_final_invalid_proposals_reached"
    assert env["trainer"].fits == 1
    mem = read_jsonl(env["archive"] / "strategy_memory.jsonl")
    assert len(mem) == 1 and mem[0]["status"] == "rejected_screening"
    # invalid/duplicate proposals are not written to memory but appear as search status events
    statuses = [e for e in read_jsonl(env["archive"] / "search_events.jsonl") if e["event_type"] == "status"]
    assert [s["status"] for s in statuses if s["status"] in ("invalid_proposal", "duplicate_proposal")] == [
        "invalid_proposal",
        "duplicate_proposal",
    ]
    assert (len(provider.script)) == 0
    llm_lines = read_jsonl(env["archive"] / "llm_calls.jsonl")
    assert len(llm_lines) == 5
    assert [l["outcome"] for l in llm_lines] == ["invalid_json", "invalid_json", "success", "invalid_schema", "invalid_schema"]


# ---------------------------------------------------------------------------
# stop boundaries, budget priority, A determinism
# ---------------------------------------------------------------------------
def test_max_attempts_stop_and_no_new_candidates(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=6, max_attempts=2)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.candidate_attempt_count == 2
    assert summary.valid_candidate_count == 2
    assert summary.stop_reason == "max_attempts_reached"
    assert env["trainer"].fits == 2
    # re-running a stopped group does not launch new candidates
    summary2 = run_search_group("A", make_runtime(env, "A"))
    assert summary2.candidate_attempt_count == 2
    assert env["trainer"].fits == 2


def test_fit_budget_hard_cap_stops_group(tmp_path, cfg):
    env = setup_env(
        tmp_path, cfg, target_valid=6, max_attempts=4,
        metrics_fn=metrics_lookup({}),
        extra={"budget.max_total_model_fits": 1, "budget.search_fit_limit": 1},
    )
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    summary = run_search_group("A", make_runtime(env, "A"))
    assert summary.candidate_attempt_count == 1
    assert summary.stop_reason == "budget_exhausted_fit"
    assert env["trainer"].fits == 1
    assert env["budget"].total_fits() == 1


def test_llm_budget_zero_stops_before_any_call(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=2, max_attempts=4, extra={"budget.max_llm_calls": 0})
    provider = ScriptedProvider([valid_proposal_reply])
    summary = run_search_group("B", make_runtime(env, "B", provider=provider))
    assert summary.stop_reason == "budget_exhausted_llm"
    assert summary.candidate_attempt_count == 0
    assert len(provider.calls) == 0
    assert not (env["archive"] / "llm_calls.jsonl").exists()


def test_A_deterministic_order_no_llm_no_memory_reads(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=3, max_attempts=3)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    provider = ScriptedProvider([])  # would raise if called
    summary = run_search_group("A", make_runtime(env, "A", provider=provider))
    order = a_order(env["cfg"], env["pools"])
    assert [c["config_id"] for c in summary.candidates] == [c.config_id for c in order[:3]]
    assert not (env["archive"] / "llm_calls.jsonl").exists()
    events = read_jsonl(env["archive"] / "search_events.jsonl")
    assert not any(e["event_type"] == "pool_manifest" for e in events)
    assert all(e["agent_version_id"] is None and e["agent_version_hash"] is None for e in events if e["event_type"] == "candidate")


# ---------------------------------------------------------------------------
# C meta trigger ordering and resume
# ---------------------------------------------------------------------------
class RecordingCoordinator:
    def __init__(self, archive, events):
        self.archive = archive
        self.events = events
        self.calls = []

    def on_valid_candidates(self, *, group, valid_count, snapshot):
        rows = read_jsonl(self.archive / "search_events.jsonl")
        proposed = [e for e in rows if e["event_type"] == "candidate" and e["group"] == group and e["status"] == "proposed"]
        self.calls.append(
            {
                "group": group,
                "valid_count": valid_count,
                "proposed_before_call": len(proposed),
                "snapshot": snapshot,
                "memories_in_snapshot": len(snapshot["memory_events"]),
                "history_len": len(snapshot["d_history"]),
            }
        )
        return None


def test_C_meta_triggered_once_after_second_valid_before_third(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=3, max_attempts=3)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    coord = RecordingCoordinator(env["archive"], env["events"])
    summary = run_search_group("C", make_runtime(env, "C", meta_coordinator=coord))
    assert len(coord.calls) == 1
    call = coord.calls[0]
    assert call["group"] == "C" and call["valid_count"] == 2
    assert call["proposed_before_call"] == 2  # third candidate not yet proposed
    assert call["memories_in_snapshot"] == 2
    assert call["history_len"] == 2
    assert summary.valid_candidate_count == 3


def test_B_never_triggers_meta(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=2, max_attempts=2)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    coord = RecordingCoordinator(env["archive"], env["events"])
    run_search_group("B", make_runtime(env, "B", meta_coordinator=coord))
    assert coord.calls == []


def test_resume_reuses_completed_run_without_retraining(tmp_path, cfg):
    env = setup_env(tmp_path, cfg, target_valid=2, max_attempts=2)
    env["evaluator"] = FakeEvaluator(lambda cid, seed, split: make_metrics(0.5 + 0.001 * seed))
    order = a_order(env["cfg"], env["pools"])
    runtime = make_runtime(env, "A")
    # simulate that the first candidate's seed0 run completed and was checkpointed before a crash
    rr, reason, detail, reused = _run_one_seed(
        runtime, group="A", state={}, candidate_id="cand_a_0001", config=order[0], seed=0,
        agent_version_id=None, agent_version_hash=None,
    )
    assert rr is not None and reused is False
    assert env["trainer"].fits == 1
    assert env["budget"].fit_counts()["search"] == 1
    # new process-like runtime with fresh budget tracker loading persisted state
    env2 = dict(env)
    env2["budget"] = BudgetTracker(env["cfg"], env["archive"])
    summary = run_search_group("A", make_runtime(env2, "A"))
    # first candidate's fit was reused (no new fit), only second candidate trained
    assert summary.candidate_attempt_count == 2
    assert summary.valid_candidate_count == 2
    assert env["trainer"].fits == 2
    assert env2["budget"].fit_counts()["search"] == 2
