"""Proposer output validation, evidence tolerance, repair/network retries and LLM ledger accounting."""
from __future__ import annotations

import json

import pytest

from common.fs import read_jsonl
from llm.calls import count_llm_calls
from loop.budget import BudgetTracker
from loop.config_space import make_config
from loop.proposer import ProposalValidationError, call_proposer, validate_proposer_output
from meta_rsi.agent_store import ensure_agent_v0000
from tests.helpers import ROOT, ScriptedProvider, clone_cfg


def _shortlist():
    return [make_config(9, False, "none", 0), make_config(13, True, "revin_no_affine", 32)]


def _payload(**over):
    base = {
        "hypothesis": "h",
        "evidence": ["best.search_mse = 0.5"],
        "config": {"moving_avg": 13, "individual": True, "norm_mode": "revin_no_affine", "residual_mlp_hidden": 32},
        "expected_effect": "e",
        "risk": "r",
        "memory_refs": [],
    }
    base.update(over)
    return base


EV = {"best.search_mse": 0.5, "best.horizon_groups.h01_24.mse": 0.25, "best.variables.OT.mae": 0.123456}


def test_validate_ok_and_program_owned_config():
    v = validate_proposer_output(_payload(), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids={"mem_1"})
    assert v.config.config_id == "ma13_ind1_revin_no_affine_mlp32"
    assert v.config.config_hash == _shortlist()[1].config_hash


@pytest.mark.parametrize(
    "over, code",
    [
        ({"hypothesis": ""}, "invalid_schema"),
        ({"expected_effect": "   "}, "invalid_schema"),
        ({"risk": 3}, "invalid_schema"),
        ({"extra": 1}, "invalid_schema"),
        ({"evidence": "notalist"}, "invalid_schema"),
        ({"evidence": [""]}, "invalid_schema"),
        ({"memory_refs": "x"}, "invalid_schema"),
        ({"config": {"moving_avg": 9, "individual": False, "norm_mode": "none"}}, "invalid_schema"),
        ({"config": {"moving_avg": 9, "individual": False, "norm_mode": "none", "residual_mlp_hidden": 0, "x": 1}}, "invalid_schema"),
        ({"config": {"moving_avg": True, "individual": False, "norm_mode": "none", "residual_mlp_hidden": 0}}, "invalid_schema"),
        ({"config": {"moving_avg": 9, "individual": 1, "norm_mode": "none", "residual_mlp_hidden": 0}}, "invalid_schema"),
        ({"config": {"moving_avg": 9, "individual": False, "norm_mode": "none", "residual_mlp_hidden": True}}, "invalid_schema"),
        ({"config": {"moving_avg": 10, "individual": False, "norm_mode": "none", "residual_mlp_hidden": 0}}, "invalid_schema"),
        ({"config": {"moving_avg": 9, "individual": True, "norm_mode": "none", "residual_mlp_hidden": 0}}, "config_not_in_shortlist"),
        ({"evidence": ["best.search_mae = 0.5"]}, "invalid_evidence_path"),
        ({"evidence": ["best.search_mse=0.5", "best.search_mse = 0.5"]}, "duplicate_evidence_path"),
        ({"evidence": ["best.search_mse = 0.5x"]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse = NaN"]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse = inf"]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse = 1,000"]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse = "]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse 0.5"]}, "invalid_evidence_value"),
        ({"evidence": ["best.search_mse = 0.5011"]}, "invalid_evidence_value"),
        ({"memory_refs": ["mem_unknown"]}, "invalid_memory_ref"),
    ],
)
def test_validate_error_codes(over, code):
    with pytest.raises(ProposalValidationError) as ei:
        validate_proposer_output(_payload(**over), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids={"mem_1"})
    assert ei.value.code == code


def test_evidence_decimal_tolerance_and_formats():
    # exact tolerance boundary passes; slightly over fails
    ok = validate_proposer_output(_payload(evidence=["best.search_mse = 0.501"]), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids=set())
    assert ok.evidence == ["best.search_mse = 0.501"]
    ok2 = validate_proposer_output(_payload(evidence=["best.search_mse = 0.499"]), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids=set())
    assert ok2.evidence
    for good in ["best.search_mse = 5e-1", "best.search_mse = +0.5", "best.search_mse=0.5000", "best.horizon_groups.h01_24.mse = 0.251"]:
        validate_proposer_output(_payload(evidence=[good]), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids=set())
    for bad in ["best.search_mse = true", "best.search_mse = 0.5.1", "best.search_mse = 0.5000000000001e", "best.search_mse = 1_0"]:
        with pytest.raises(ProposalValidationError):
            validate_proposer_output(_payload(evidence=[bad]), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids=set())
    # empty evidence allowed
    validate_proposer_output(_payload(evidence=[]), shortlist=_shortlist(), evidence_values=EV, visible_memory_ids=set())


def _context(shortlist):
    return {
        "split": "search",
        "evidence_values": dict(EV),
        "visible_memory_ids": [],
        "available_candidate_configs": [c.to_log_dict() for c in shortlist],
        "best_diagnostics": {"mse": 0.5},
    }


def _agent(cfg, tmp_path):
    return ensure_agent_v0000(versions_dir=tmp_path / "v", archive_dir=tmp_path / "a", config=cfg, repo_root=ROOT)


def test_call_proposer_success_and_repair_ledger(cfg, tmp_path):
    agent = _agent(cfg, tmp_path)
    sl = _shortlist()
    budget = BudgetTracker(cfg, tmp_path / "a")
    good = json.dumps(_payload())
    # 1) direct success
    prov = ScriptedProvider([good])
    out = call_proposer(prov, agent, _context(sl), archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="cand_c_0001", proposal_index=0)
    assert out.status == "success" and out.validated.config.config_id == sl[1].config_id
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert len(lines) == 1
    assert lines[0]["outcome"] == "success" and lines[0]["purpose"] == "proposer_search" and lines[0]["phase"] == "initial"
    assert lines[0]["group"] == "C" and lines[0]["candidate_id"] == "cand_c_0001" and lines[0]["proposal_index"] == 0
    assert lines[0]["agent_version_hash"] == agent.agent_version_hash
    assert lines[0]["total_tokens"] == 15

    # 2) invalid json (fence) then repair success
    fenced = "```json\n" + good + "\n```"
    prov = ScriptedProvider([fenced, good])
    out = call_proposer(prov, agent, _context(sl), archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="cand_c_0002", proposal_index=1)
    assert out.status == "success" and out.physical_calls == 2
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert [l["outcome"] for l in lines[-2:]] == ["invalid_json", "success"]
    assert [l["phase"] for l in lines[-2:]] == ["initial", "repair"]
    assert [l["purpose"] for l in lines[-2:]] == ["proposer_search", "proposer_repair_search"]
    # repair request contains only error category + format hints (no numeric diagnostic values)
    repair_user_msg = prov.messages_log[1][-1]["content"]
    assert "invalid_json" in repair_user_msg
    assert "0.5" not in repair_user_msg and "0.25" not in repair_user_msg

    # 3) invalid twice -> final invalid with specific error code
    bad_cfg = json.dumps(_payload(config={"moving_avg": 9, "individual": True, "norm_mode": "none", "residual_mlp_hidden": 0}))
    prov = ScriptedProvider([bad_cfg, bad_cfg])
    out = call_proposer(prov, agent, _context(sl), archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="cand_c_0003", proposal_index=2)
    assert out.status == "invalid" and out.output_received is True
    assert out.error_codes == ["config_not_in_shortlist"]
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert [l["outcome"] for l in lines[-2:]] == ["invalid_schema", "invalid_schema"]
    assert len(lines) == count_llm_calls(tmp_path / "a") == 5


def test_call_proposer_transport_failures_and_http_retry_rules(cfg, tmp_path):
    agent = _agent(cfg, tmp_path)
    sl = _shortlist()
    budget = BudgetTracker(cfg, tmp_path / "a")
    ctx = _context(sl)

    # timeout: initial + one network retry -> transport failure, no output received
    prov = ScriptedProvider([{"kind": "timeout"}, {"kind": "timeout"}])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="c1", proposal_index=0)
    assert out.status == "transport_failure" and out.output_received is False and out.physical_calls == 2
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert [l["outcome"] for l in lines] == ["provider_timeout", "provider_timeout"]
    assert [l["phase"] for l in lines] == ["initial", "network_retry"]
    assert [l["error_category"] for l in lines] == ["timeout", "timeout"]
    assert all(l["prompt_tokens"] is None for l in lines)

    # 500 retryable -> retried; 400 non-retryable -> not retried
    prov = ScriptedProvider([{"kind": "http_error", "status": 500}, json.dumps(_payload())])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="c2", proposal_index=1)
    assert out.status == "success"
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert [l["outcome"] for l in lines[-2:]] == ["provider_http_error", "success"]
    assert lines[-2]["http_status"] == 500
    prov = ScriptedProvider([{"kind": "http_error", "status": 400}])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="c3", proposal_index=2)
    assert out.status == "transport_failure" and out.physical_calls == 1
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert lines[-1]["outcome"] == "provider_http_error" and lines[-1]["http_status"] == 400
    assert len(prov.calls) == 1

    # empty_response retried once
    prov = ScriptedProvider([{"kind": "empty_response"}, {"kind": "empty_response"}])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a", budget=budget, group="C", candidate_id="c4", proposal_index=3)
    assert out.status == "transport_failure"
    lines = read_jsonl(tmp_path / "a" / "llm_calls.jsonl")
    assert [l["outcome"] for l in lines[-2:]] == ["provider_empty_response", "provider_empty_response"]
    assert all(l["error_category"] == "empty_response" for l in lines[-2:])


def test_provider_envelope_parsing_empty_content_vs_missing_envelope():
    """HTTP 200 with message.content="" is an empty-text response (invalid_json path); missing envelope is provider_empty_response."""
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from llm.provider import LLMProvider

    payloads = [
        {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "long reasoning"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1200, "total_tokens": 1210}},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}},
    ]

    class Handler(BaseHTTPRequestHandler):
        idx = 0

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = _json.dumps(payloads[Handler.idx]).encode("utf-8")
            Handler.idx += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = LLMProvider(f"http://127.0.0.1:{server.server_port}/v1", "local", "m", timeout_seconds=5)
        r1 = provider.chat([{"role": "user", "content": "x"}])
        assert r1.ok is True and r1.content == "" and r1.completion_tokens == 1200
        r2 = provider.chat([{"role": "user", "content": "x"}])
        assert r2.ok is False and r2.kind == "empty_response"
    finally:
        server.shutdown()
        server.server_close()


def test_call_proposer_budget_exhausted_no_ledger_line(cfg, tmp_path):
    agent = _agent(cfg, tmp_path)
    sl = _shortlist()
    ctx = _context(sl)
    cfg0 = clone_cfg(cfg, **{"budget.max_llm_calls": 0})
    budget = BudgetTracker(cfg0, tmp_path / "a0")
    prov = ScriptedProvider([json.dumps(_payload())])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a0", budget=budget, group="C", candidate_id="c1", proposal_index=0)
    assert out.status == "budget_exhausted" and out.physical_calls == 0
    assert len(prov.calls) == 0
    assert not (tmp_path / "a0" / "llm_calls.jsonl").exists()

    # budget 1: initial invalid consumes the only call; repair is refused without a ledger line
    import shutil

    shutil.rmtree(tmp_path / "a1", ignore_errors=True)
    cfg1 = clone_cfg(cfg, **{"budget.max_llm_calls": 1})
    budget1 = BudgetTracker(cfg1, tmp_path / "a1")
    prov = ScriptedProvider(["not json at all", json.dumps(_payload())])
    out = call_proposer(prov, agent, ctx, archive_dir=tmp_path / "a1", budget=budget1, group="C", candidate_id="c1", proposal_index=0)
    assert out.status == "budget_exhausted" and out.physical_calls == 1 and out.output_received is False
    lines = read_jsonl(tmp_path / "a1" / "llm_calls.jsonl")
    assert len(lines) == 1 and lines[0]["outcome"] == "invalid_json"
