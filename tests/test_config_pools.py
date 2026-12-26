"""Config loading, ModelConfig hashing and deterministic pool partitioning tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from common.fs import canonical_json, sha256_text
from loop.config_space import BASELINE_CONFIG_ID, build_config_pools, compute_config_hash, make_config
from tests.helpers import ROOT


def test_config_loads_frozen_blocks(cfg):
    assert cfg.search.groups == ["A", "B", "C"]
    assert cfg.meta_rsi.promotion.max_token_ratio == 1.5
    assert cfg.search.target_valid_candidates == 6
    assert cfg.search.max_attempts_per_group == 8
    assert cfg.search.max_final_invalid_proposals_per_group == 3
    assert cfg.search.random_search_seed == 42
    assert cfg.search.run_seed == 0
    assert cfg.search.candidate_shortlist_size == 3
    assert cfg.selector.seed0.min_mse_gain_pct == 0.5
    assert cfg.selector.seed0.max_mae_regression_pct == 1.0
    assert cfg.selector.promotion.min_mean_mse_gain_pct == 0.5
    assert cfg.selector.promotion.max_mean_mae_regression_pct == 1.0
    assert cfg.selector.promotion.min_same_seed_mse_wins == 2
    assert cfg.selector.promotion.max_horizon_group_regression_pct == 10.0
    assert cfg.simple_baselines.names == ["last_value", "seasonal_naive_24"]
    assert cfg.simple_baselines.seasonal_period == 24
    assert cfg.simple_baselines.consume_fit_budget is False
    assert cfg.determinism.use_deterministic_algorithms is True
    assert cfg.determinism.allow_tf32 is False
    assert cfg.llm.max_network_retries == 1
    assert cfg.llm.max_repair_retries == 1
    assert cfg.budget.max_total_model_fits == 96
    assert cfg.budget.max_llm_calls == 100
    for e in ("embargo_1", "embargo_2", "embargo_3"):
        assert e in cfg.raw["splits"]
    assert cfg.meta_rsi.policy_schema_version == 2
    assert len(cfg.meta_rsi.allowed_problem_types) == 9
    # configs/experiment.yaml must equal the shipped template except for the documented LLM adapter overrides
    import copy

    import yaml

    template = yaml.safe_load((ROOT / "templates" / "experiment.example.yaml").read_text(encoding="utf-8"))
    current = copy.deepcopy(cfg.raw)
    for key in ("max_output_tokens", "timeout_seconds", "enable_thinking"):
        current["llm"].pop(key, None)
        template["llm"].pop(key, None)
    assert current == template, "protocol drift outside the documented llm adapter overrides"
    assert cfg.llm.max_output_tokens == 131072
    assert cfg.llm.timeout_seconds == 1800
    assert cfg.llm.enable_thinking is True


def test_model_config_id_and_hash_contract():
    c = make_config(13, True, "revin_no_affine", 32)
    assert c.config_id == "ma13_ind1_revin_no_affine_mlp32"
    payload = {
        "moving_avg": 13,
        "individual": True,
        "norm_mode": "revin_no_affine",
        "residual_mlp_hidden": 32,
        "residual_mlp_dropout": 0.1,
        "model_schema_version": "1",
    }
    expected = sha256_text(canonical_json(payload))
    assert c.config_hash == expected == compute_config_hash(c)
    assert len(c.config_hash) == 64 and c.config_hash == c.config_hash.lower()
    # changing any field changes the hash
    variants = [
        make_config(9, True, "revin_no_affine", 32),
        make_config(13, False, "revin_no_affine", 32),
        make_config(13, True, "nlinear", 32),
        make_config(13, True, "revin_no_affine", 64),
    ]
    assert all(v.config_hash != c.config_hash for v in variants)
    assert make_config(25, False, "none", 0).config_id == BASELINE_CONFIG_ID


def test_pools_partition_72(cfg):
    pools = build_config_pools(cfg)
    assert len(pools.all_configs) == 72
    assert len({c.config_id for c in pools.all_configs}) == 72
    assert len({c.config_hash for c in pools.all_configs}) == 72
    assert len(pools.meta_validation) == 12
    assert len(pools.meta_audit) == 6
    assert len(pools.search_pool) == 53
    assert pools.baseline.config_id == BASELINE_CONFIG_ID
    hashes = [c.config_hash for c in pools.meta_validation + pools.meta_audit + pools.search_pool]
    assert len(set(hashes)) == 71
    assert pools.baseline.config_hash not in hashes
    union = set(hashes) | {pools.baseline.config_hash}
    assert union == {c.config_hash for c in pools.all_configs}
    # every saved pool list is sorted by config_id
    for lst in (pools.meta_validation, pools.meta_audit, pools.search_pool):
        ids = [c.config_id for c in lst]
        assert ids == sorted(ids)
    # deterministic across calls
    pools2 = build_config_pools(cfg)
    assert [c.config_id for c in pools2.search_pool] == [c.config_id for c in pools.search_pool]
    assert [c.config_id for c in pools2.meta_validation] == [c.config_id for c in pools.meta_validation]


def test_llm_cannot_supply_config_id_or_hash():
    from loop.proposer import ProposalValidationError, validate_proposer_output
    from tests.helpers import make_metrics
    from evaluator.metrics import build_diagnostics

    shortlist = [make_config(9, False, "none", 0), make_config(13, True, "nlinear", 32)]
    diag = build_diagnostics(make_metrics(0.5))
    evidence = {"best.search_mse": 0.5}
    base = {
        "hypothesis": "h",
        "evidence": ["best.search_mse = 0.5"],
        "config": {
            "moving_avg": 9,
            "individual": False,
            "norm_mode": "none",
            "residual_mlp_hidden": 0,
        },
        "expected_effect": "e",
        "risk": "r",
        "memory_refs": [],
    }
    validated = validate_proposer_output(base, shortlist=shortlist, evidence_values=evidence, visible_memory_ids=set())
    assert validated.config.config_hash == shortlist[0].config_hash
    # self-reported IDs inside config are rejected as extra fields
    bad = dict(base)
    bad["config"] = {**base["config"], "config_id": "fake", "config_hash": "0" * 64}
    with pytest.raises(ProposalValidationError) as ei:
        validate_proposer_output(bad, shortlist=shortlist, evidence_values=evidence, visible_memory_ids=set())
    assert ei.value.code == "invalid_schema"
    # top-level extra keys are rejected too
    bad2 = dict(base)
    bad2["config_id"] = "fake"
    with pytest.raises(ProposalValidationError):
        validate_proposer_output(bad2, shortlist=shortlist, evidence_values=evidence, visible_memory_ids=set())
