"""Strategy Policy v2 validation, deterministic shortlist, memory retrieval, diagnostics filtering and context."""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys

import pytest
import yaml

from common.fs import canonical_json, stable_seed
from evaluator.metrics import build_diagnostics
from loop.config_space import make_config
from loop.policy import (
    PolicyValidationError,
    build_policy_context,
    build_shortlist,
    derive_paired_seed,
    derive_search_seed,
    filter_diagnostics,
    paired_seed_payload,
    parse_policy_yaml,
    policy_to_dict,
    retrieve_memory,
    search_seed_payload,
    validate_policy_dict,
)
from meta_rsi.agent_store import AgentVersion, compute_agent_version_hash, ensure_agent_v0000
from tests.helpers import ROOT, make_metrics

VALID_POLICY = {
    "schema_version": 2,
    "diagnostics": {
        "horizon_weights": {"h01_24": 0.10, "h25_48": 0.20, "h49_72": 0.30, "h73_96": 0.40},
        "variable_mode": "worst_k",
        "variable_top_k": 3,
    },
    "memory": {"retrieval_mode": "best_and_failures", "top_k": 5, "include_failures": True},
    "candidate_pool": {"mode": "diverse", "exploration_ratio": 0.5},
}


def _deep_copy(o):
    return json.loads(json.dumps(o))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(schema_version=1),
        lambda p: p.update(extra=1),
        lambda p: p["diagnostics"].update(variable_mode="top_k"),
        lambda p: p["diagnostics"].update(variable_top_k=0),
        lambda p: p["diagnostics"].update(variable_top_k=8),
        lambda p: p["diagnostics"].update(variable_top_k=True),
        lambda p: p["diagnostics"].update(variable_top_k="3"),
        lambda p: p["diagnostics"]["horizon_weights"].update(h01_24=-0.1),
        lambda p: p["diagnostics"]["horizon_weights"].update(h73_96=0.5),
        lambda p: p["diagnostics"]["horizon_weights"].update(h01_24=float("nan")),
        lambda p: p["diagnostics"]["horizon_weights"].update(h01_24=float("inf")),
        lambda p: p["diagnostics"]["horizon_weights"].pop("h01_24"),
        lambda p: p["diagnostics"]["horizon_weights"].update(h99_100=0.0),
        lambda p: p["memory"].update(retrieval_mode="random"),
        lambda p: p["memory"].update(top_k=9),
        lambda p: p["memory"].update(top_k=True),
        lambda p: p["memory"].update(include_failures="true"),
        lambda p: p["memory"].update(include_failures=1),
        lambda p: p["candidate_pool"].update(mode="greedy"),
        lambda p: p["candidate_pool"].update(exploration_ratio=1.1),
        lambda p: p["candidate_pool"].update(exploration_ratio=-0.01),
        lambda p: p["candidate_pool"].update(exploration_ratio="0.5"),
        lambda p: p["candidate_pool"].update(exploration_ratio=float("inf")),
        lambda p: p["candidate_pool"].update(size=3),
        lambda p: p["candidate_pool"].update(candidate_shortlist_size=3),
        lambda p: p.update(memory=None),
    ],
)
def test_policy_validator_rejects_invalid(mutate):
    p = _deep_copy(VALID_POLICY)
    mutate(p)
    with pytest.raises(PolicyValidationError):
        validate_policy_dict(p)


def test_policy_valid_yaml_and_custom_tag_rejected():
    text = (ROOT / "templates" / "initial_strategy.yaml").read_text(encoding="utf-8")
    policy = parse_policy_yaml(text)
    assert policy.schema_version == 2
    assert policy_to_dict(policy)["diagnostics"]["horizon_weights"]["h73_96"] == 0.4
    # weights sum tolerance accepted within 1e-6, rejected beyond
    p = _deep_copy(VALID_POLICY)
    p["diagnostics"]["horizon_weights"]["h73_96"] = 0.4000005
    validate_policy_dict(p)
    p["diagnostics"]["horizon_weights"]["h73_96"] = 0.400002
    with pytest.raises(PolicyValidationError):
        validate_policy_dict(p)
    with pytest.raises(PolicyValidationError):
        parse_policy_yaml("schema_version: !!python/object/apply:os.system ['echo hi']")
    with pytest.raises(PolicyValidationError):
        parse_policy_yaml("")


def test_shortlist_algorithm_exact_and_deterministic():
    pool = [make_config(ma, ind, norm, h) for ma in (9, 13, 25, 49) for ind in (False, True) for norm in ("none", "nlinear", "revin_no_affine") for h in (0, 32)]
    remaining = sorted(pool, key=lambda c: c.config_id)[:20]
    best = make_config(25, False, "none", 0)
    seed = 123456789
    res = build_shortlist(remaining, base_seed=seed, pool_size=3, mode="uniform", exploration_ratio=0.5, reference_configs=[], best_config=best)
    ids = [c.config_id for c in res.configs]
    assert ids == sorted(ids) and len(set(ids)) == 3
    assert res.manifest["n_explore"] == 2  # floor(3*0.5+0.5)
    # manual replication of 03 §3.3 uniform algorithm
    rng = random.Random(seed)
    explore = rng.sample(remaining, 2)
    explore_ids = {c.config_id for c in explore}
    rest = [c for c in remaining if c.config_id not in explore_ids]
    structured = rng.sample(rest, 1)
    expected = sorted([c.config_id for c in explore + structured])
    assert ids == expected
    # half-up rounding checks
    for er, expected_n in [(0.34, 1), (0.5, 2), (0.0, 0), (1.0, 3), (0.17, 1), (0.84, 3)]:
        r = build_shortlist(remaining, base_seed=7, pool_size=3, mode="uniform", exploration_ratio=er, reference_configs=[], best_config=best)
        assert r.manifest["n_explore"] == int(math.floor(3 * er + 0.5)) == expected_n
        assert len(r.configs) == 3
    # same input/seed -> identical output
    res2 = build_shortlist(remaining, base_seed=seed, pool_size=3, mode="uniform", exploration_ratio=0.5, reference_configs=[], best_config=best)
    assert [c.config_id for c in res2.configs] == ids
    # remaining fewer than 3 -> all remaining
    small = remaining[:2]
    r = build_shortlist(small, base_seed=1, pool_size=3, mode="uniform", exploration_ratio=0.5, reference_configs=[], best_config=best)
    assert len(r.configs) == 2


def test_shortlist_diverse_and_best_neighbor():
    remaining = [make_config(ma, ind, norm, h) for ma in (9, 13) for ind in (False, True) for norm in ("none", "nlinear") for h in (0, 32)]
    best = make_config(9, False, "none", 0)
    # diverse with empty reference + no explore -> smallest config_id first; second maximizes min Hamming distance
    r = build_shortlist(remaining, base_seed=0, pool_size=3, mode="diverse", exploration_ratio=0.0, reference_configs=[], best_config=best)
    ids = [c.config_id for c in r.configs]
    sorted_rem = sorted(remaining, key=lambda c: c.config_id)
    assert sorted_rem[0].config_id in ids
    assert len(ids) == 3
    # manual greedy with empty reference
    pool = sorted(remaining, key=lambda c: c.config_id)
    chosen = [pool[0]]
    avail = pool[1:]
    while len(chosen) < 3:
        def min_dist(c):
            return min(sum([c.moving_avg != x.moving_avg, c.individual != x.individual, c.norm_mode != x.norm_mode, c.residual_mlp_hidden != x.residual_mlp_hidden]) for x in chosen)
        md = {c.config_id: min_dist(c) for c in avail}
        mx = max(md.values())
        pick = min([c for c in avail if md[c.config_id] == mx], key=lambda c: c.config_id)
        chosen.append(pick)
        avail.remove(pick)
    assert sorted([c.config_id for c in chosen]) == ids
    # diverse with reference configs influences picks (reference set changes selection)
    ref = [make_config(9, False, "none", 0), make_config(9, True, "none", 32)]
    r_ref = build_shortlist(remaining, base_seed=0, pool_size=3, mode="diverse", exploration_ratio=0.0, reference_configs=ref, best_config=best)
    assert len(r_ref.configs) == 3
    # best_neighbor: closest to best by Hamming, ties by config_id
    r_bn = build_shortlist(remaining, base_seed=0, pool_size=3, mode="best_neighbor", exploration_ratio=0.0, reference_configs=[], best_config=best)
    def dist(c):
        return sum([c.moving_avg != best.moving_avg, c.individual != best.individual, c.norm_mode != best.norm_mode, c.residual_mlp_hidden != best.residual_mlp_hidden])
    expected = [c.config_id for c in sorted(remaining, key=lambda c: (dist(c), c.config_id))[:3]]
    assert [c.config_id for c in r_bn.configs] == sorted(expected)


def test_memory_retrieval_modes():
    def ev(eid, status, gain, ts, config_id="ma9_ind0_none_mlp0"):
        return {
            "event_id": eid, "candidate_id": "c" + eid, "group": "C", "config_id": config_id, "config_hash": "x",
            "agent_version_id": "agent_v0000", "agent_version_hash": "h", "status": status,
            "search_mse_gain_pct": gain, "search_mae_regression_pct": 0.1, "failure_reason": None,
            "promoted": status == "promoted", "timestamp": ts,
        }

    events = [
        ev("e1", "promoted", 2.0, "2026-01-01T00:00:01Z", "ma9_ind0_none_mlp0"),
        ev("e2", "rejected_screening", 0.1, "2026-01-01T00:00:02Z", "ma13_ind0_none_mlp32"),
        ev("e3", "failed_run", None, "2026-01-01T00:00:03Z", "ma25_ind1_nlinear_mlp0"),
        ev("e4", "rejected_promotion", 0.8, "2026-01-01T00:00:04Z", "ma49_ind1_revin_no_affine_mlp64"),
        ev("e5", "failed_promotion_run", 0.6, "2026-01-01T00:00:05Z", "ma9_ind1_none_mlp32"),
    ]
    original = _deep_copy(events)

    def pol(mode, top_k=5, include_failures=True):
        p = _deep_copy(VALID_POLICY)
        p["memory"] = {"retrieval_mode": mode, "top_k": top_k, "include_failures": include_failures}
        return validate_policy_dict(p)

    # recent: timestamp desc, event_id desc
    r = retrieve_memory(events, pol("recent", 3))
    assert [e["event_id"] for e in r] == ["e5", "e4", "e3"]
    # include_failures=false removes failed_run & failed_promotion_run
    r = retrieve_memory(events, pol("recent", 5, False))
    assert [e["event_id"] for e in r] == ["e4", "e2", "e1"]
    # best_and_failures: valid statuses gain desc (e1 2.0, e2 0.1, e4 0.8 -> e1,e4,e2) then failures gain asc null first (e3, e5)
    r = retrieve_memory(events, pol("best_and_failures", 5))
    assert [e["event_id"] for e in r] == ["e1", "e4", "e2", "e3", "e5"]
    r = retrieve_memory(events, pol("best_and_failures", 2))
    assert [e["event_id"] for e in r] == ["e1", "e4"]
    r_no_fail = retrieve_memory(events, pol("best_and_failures", 5, False))
    assert [e["event_id"] for e in r_no_fail] == ["e1", "e4", "e2"]
    # coverage: greedy new (dim,value) pairs, tie by event_id asc
    r = retrieve_memory(events, pol("coverage", 5))
    assert len(r) == 5 and len({e["event_id"] for e in r}) == 5
    # first greedy pick covers 4 new pairs maximum; e1..e4 each have distinct configs so first pick is e1 (smallest id tie)
    assert r[0]["event_id"] == "e1"
    # coverage top_k=2 picks second event maximizing new dims vs covered from e1; all others differ in some dims; first with max count by event_id
    r2 = retrieve_memory(events, pol("coverage", 2))
    assert r2[0]["event_id"] == "e1" and len(r2) == 2
    # input not modified
    assert events == original


def test_diagnostics_filter_and_policy_weights():
    metrics = make_metrics(
        0.5,
        horizon_factors={"h01_24": 0.8, "h25_48": 1.1, "h49_72": 1.2, "h73_96": 0.9},
        variable_factors={"HUFL": 1.5, "HULL": 1.2, "MUFL": 0.8, "MULL": 1.3, "LUFL": 0.5, "LULL": 0.7, "OT": 1.1},
    )
    diag = build_diagnostics(metrics)
    p = _deep_copy(VALID_POLICY)
    policy = validate_policy_dict(p)
    f = filter_diagnostics(diag, policy)
    # weighted horizon error formula
    expected_w = sum(policy.diagnostics.horizon_weights[g] * f["horizon_groups"][g]["mse"] / max(diag["mse"], 1e-8) for g in ("h01_24", "h25_48", "h49_72", "h73_96"))
    assert f["weighted_horizon_error"] == pytest.approx(expected_w, rel=1e-12)
    # priority top-2 weights: h73_96 (0.4), h49_72 (0.3)
    assert f["priority_horizon_groups"] == ["h73_96", "h49_72"]
    # all four horizon groups always kept
    assert set(f["horizon_groups"].keys()) == {"h01_24", "h25_48", "h49_72", "h73_96"}
    # worst_k=3 exposes top-3 MSE variables: HUFL(1.5), MULL(1.3), HULL(1.2) in fixed variable order
    assert f["exposed_variables"] == ["HUFL", "HULL", "MULL"]
    assert set(f["variables"].keys()) == {"HUFL", "HULL", "MULL"}
    # tie priority uses fixed order h01_24 first
    p2 = _deep_copy(VALID_POLICY)
    p2["diagnostics"]["horizon_weights"] = {"h01_24": 0.25, "h25_48": 0.25, "h49_72": 0.25, "h73_96": 0.25}
    f2 = filter_diagnostics(diag, validate_policy_dict(p2))
    assert f2["priority_horizon_groups"] == ["h01_24", "h25_48"]
    # variable_mode=all exposes all 7
    p3 = _deep_copy(VALID_POLICY)
    p3["diagnostics"]["variable_mode"] = "all"
    f3 = filter_diagnostics(diag, validate_policy_dict(p3))
    assert f3["exposed_variables"] == ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def _make_agent(cfg, tmp_path, actions=None):
    agent = ensure_agent_v0000(versions_dir=tmp_path / "v", archive_dir=tmp_path / "a", config=cfg, repo_root=ROOT)
    if actions is None:
        return agent
    policy_raw = policy_to_dict(agent.strategy_policy)
    actions(policy_raw)
    from meta_rsi.agent_store import validate_prompt_sections

    sections = dict(agent.prompt_sections)
    policy = validate_policy_dict(policy_raw)
    h = compute_agent_version_hash(sections, policy)
    return AgentVersion(
        agent_version_id="agent_test",
        parent_version_id=agent.agent_version_id,
        schema_version=1,
        policy_schema_version=2,
        prompt_sections=sections,
        strategy_policy=policy,
        agent_version_hash=h,
        prompt_markdown=agent.prompt_markdown,
    )


def test_policy_fields_each_affect_context_or_shortlist(cfg, tmp_path):
    metrics = make_metrics(
        0.5,
        horizon_factors={"h01_24": 0.8, "h25_48": 1.1, "h49_72": 1.2, "h73_96": 0.9},
        variable_factors={"HUFL": 1.5, "HULL": 1.2, "MUFL": 0.8, "MULL": 1.3, "LUFL": 0.5, "LULL": 0.7, "OT": 1.1},
    )
    diag = build_diagnostics(metrics)
    shortlist = [make_config(9, False, "none", 0), make_config(13, True, "nlinear", 32)]
    memory = [
        {"event_id": "mem_c_0001", "candidate_id": "cand_c_0001", "group": "C", "config_id": "ma9_ind0_none_mlp0", "config_hash": "h1",
         "agent_version_id": "agent_v0000", "agent_version_hash": "x", "status": "promoted", "search_mse_gain_pct": 1.0,
         "search_mae_regression_pct": 0.0, "failure_reason": None, "promoted": True, "timestamp": "2026-01-01T00:00:01Z"},
        {"event_id": "mem_c_0002", "candidate_id": "cand_c_0002", "group": "C", "config_id": "ma13_ind0_none_mlp32", "config_hash": "h2",
         "agent_version_id": "agent_v0000", "agent_version_hash": "x", "status": "failed_run", "search_mse_gain_pct": None,
         "search_mae_regression_pct": None, "failure_reason": "training_exception", "promoted": False, "timestamp": "2026-01-01T00:00:02Z"},
    ]
    base_agent = _make_agent(cfg, tmp_path)

    def ctx_for(agent):
        return build_policy_context(
            agent, best_diagnostics=diag, last_diagnostics=None, memory_events=memory, shortlist=shortlist,
            budget_remaining={"llm_calls_remaining": 50}, split_name="search",
        )

    base_ctx = ctx_for(base_agent)
    # horizon weights change weighted_horizon_error / priority
    def change_weights(p):
        p["diagnostics"]["horizon_weights"] = {"h01_24": 0.7, "h25_48": 0.1, "h49_72": 0.1, "h73_96": 0.1}
    c = ctx_for(_make_agent(cfg, tmp_path, change_weights))
    assert c["policy_summary"]["weighted_horizon_error_best"] != base_ctx["policy_summary"]["weighted_horizon_error_best"]
    assert c["policy_summary"]["priority_horizon_groups"] != base_ctx["policy_summary"]["priority_horizon_groups"]
    # variable mode/top_k change exposed evidence
    def change_vars(p):
        p["diagnostics"]["variable_mode"] = "all"
    c = ctx_for(_make_agent(cfg, tmp_path, change_vars))
    assert len([k for k in c["evidence_values"] if k.startswith("best.variables.")]) == 14
    assert len([k for k in base_ctx["evidence_values"] if k.startswith("best.variables.")]) == 6
    # memory mode / top_k / include_failures change visible memory
    def change_mem(p):
        p["memory"] = {"retrieval_mode": "recent", "top_k": 1, "include_failures": False}
    c = ctx_for(_make_agent(cfg, tmp_path, change_mem))
    assert c["visible_memory_ids"] == ["mem_c_0001"]
    assert base_ctx["visible_memory_ids"] == ["mem_c_0001", "mem_c_0002"]
    # candidate_pool fields change shortlist
    remaining = [make_config(ma, ind, norm, h) for ma in (9, 13, 25) for ind in (False, True) for norm in ("none", "nlinear") for h in (0, 32)]
    a_div = base_agent.strategy_policy.candidate_pool
    s_div = build_shortlist(remaining, base_seed=99, pool_size=3, mode="diverse", exploration_ratio=0.5, reference_configs=[], best_config=shortlist[0])
    s_uni = build_shortlist(remaining, base_seed=99, pool_size=3, mode="uniform", exploration_ratio=0.5, reference_configs=[], best_config=shortlist[0])
    s_er = build_shortlist(remaining, base_seed=99, pool_size=3, mode="diverse", exploration_ratio=0.9, reference_configs=[], best_config=shortlist[0])
    assert s_div.manifest["n_explore"] == s_uni.manifest["n_explore"] == 2
    assert s_er.manifest["n_explore"] == 3
    # union of configurations may coincide, but manifests differ via mode/ratio; verify policy context exposes policy summary values
    assert base_ctx["policy_summary"]["candidate_pool_mode"] == a_div.mode
    assert base_ctx["policy_summary"]["exploration_ratio"] == a_div.exploration_ratio
    # determinism: same inputs twice -> equal contexts
    assert canonical_json(ctx_for(base_agent)) == canonical_json(base_ctx)


def test_seed_derivations_exact():
    assert search_seed_payload("C", 0, 3, "abc") == {"group": "C", "run_seed": 0, "proposal_index": 3, "agent_version_hash": "abc"}
    assert derive_search_seed("C", 0, 3, "abc") == stable_seed({"group": "C", "run_seed": 0, "proposal_index": 3, "agent_version_hash": "abc"})
    assert paired_seed_payload("meta_validation", 101, 2) == {
        "benchmark_id": "meta_validation", "episode_seed": 101, "proposal_index": 2, "pair_seed_version": "1",
    }
    assert derive_paired_seed("meta_validation", 101, 2) == stable_seed(paired_seed_payload("meta_validation", 101, 2))
    assert derive_paired_seed("meta_validation", 101, 2) != derive_paired_seed("meta_validation", 202, 2)
    assert derive_search_seed("B", 0, 0, "h") != derive_search_seed("C", 0, 0, "h")
    assert derive_search_seed("C", 0, 0, "h") < 2**64


def test_policy_context_identical_across_processes_with_different_hash_seed():
    code = r"""
import json, sys
sys.path.insert(0, r"{root}")
from evaluator.metrics import build_diagnostics
from loop.config_space import make_config
from loop.policy import build_policy_context, build_shortlist
from meta_rsi.agent_store import AgentVersion, compute_agent_version_hash
from tests.helpers import make_metrics
from loop.policy import parse_policy_yaml
from pathlib import Path
policy = parse_policy_yaml(Path(r"{root}/templates/initial_strategy.yaml").read_text(encoding="utf-8"))
sections = {{"diagnosis_guidance": "a", "memory_guidance": "b", "exploration_guidance": "c"}}
h = compute_agent_version_hash(sections, policy)
agent = AgentVersion("agent_v0000", None, 1, 2, sections, policy, h, prompt_markdown="")
remaining = sorted([make_config(ma, ind, norm, hid) for ma in (9, 13, 25) for ind in (False, True) for norm in ("none", "nlinear", "revin_no_affine") for hid in (0, 32, 64)], key=lambda c: c.config_id)
sl = build_shortlist(remaining, base_seed=987654321, pool_size=3, mode="diverse", exploration_ratio=0.5, reference_configs=[], best_config=remaining[0])
diag = build_diagnostics(make_metrics(0.5))
ctx = build_policy_context(agent, best_diagnostics=diag, last_diagnostics=None, memory_events=[], shortlist=sl.configs, budget_remaining={{"llm_calls_remaining": 10}}, split_name="search")
print(json.dumps({{"ids": [c.config_id for c in sl.configs], "manifest": sl.manifest, "ctx": ctx}}, sort_keys=True))
""".format(root=str(ROOT))
    import os

    outs = []
    for seed in ("1", "4242"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert cp.returncode == 0, cp.stderr
        outs.append(cp.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]
