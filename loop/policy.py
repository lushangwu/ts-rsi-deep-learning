"""Strategy Policy (schema v2), Policy Engine: shortlist, memory retrieval, diagnostics filtering, context (03 §3, §6; 04 §3)."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

import yaml

from common.fs import stable_seed
from evaluator.metrics import DISTRIBUTION_FIELDS, HORIZON_ORDER, VARIABLE_NAMES
from loop.config_space import ModelConfig

HORIZON_KEYS = list(HORIZON_ORDER)
VARIABLE_ORDER = list(VARIABLE_NAMES)
VARIABLE_MODES = ("worst_k", "all")
RETRIEVAL_MODES = ("recent", "best_and_failures", "coverage")
POOL_MODES = ("uniform", "diverse", "best_neighbor")
PRIORITY_ORDER = {g: i for i, g in enumerate(HORIZON_KEYS)}
VAR_INDEX = {v: i for i, v in enumerate(VARIABLE_ORDER)}


class PolicyValidationError(ValueError):
    """Raised when strategy.yaml / strategy_policy fails the schema v2 contract."""


@dataclass(frozen=True)
class DiagnosticsPolicy:
    horizon_weights: dict[str, float]
    variable_mode: str
    variable_top_k: int


@dataclass(frozen=True)
class MemoryPolicy:
    retrieval_mode: str
    top_k: int
    include_failures: bool


@dataclass(frozen=True)
class CandidatePoolPolicy:
    mode: str
    exploration_ratio: float


@dataclass(frozen=True)
class StrategyPolicy:
    schema_version: int
    diagnostics: DiagnosticsPolicy
    memory: MemoryPolicy
    candidate_pool: CandidatePoolPolicy


def _is_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _require_exact_keys(obj: Any, keys: set[str], where: str) -> None:
    if not isinstance(obj, dict):
        raise PolicyValidationError(f"{where} must be a mapping")
    actual = set(obj.keys())
    if actual != keys:
        extra = sorted(actual - keys)
        missing = sorted(keys - actual)
        raise PolicyValidationError(f"{where} keys mismatch: missing={missing}, extra={extra}")


def validate_policy_dict(raw: Any, *, expected_schema_version: int | None = 2) -> StrategyPolicy:
    """Strict schema v2 validator (04 §3). Rejects extra keys, wrong types, NaN/Inf, bool-as-int."""
    _require_exact_keys(raw, {"schema_version", "diagnostics", "memory", "candidate_pool"}, "strategy_policy")
    sv = raw["schema_version"]
    if not _is_int(sv) or int(sv) != 2:
        raise PolicyValidationError("schema_version must be integer 2")
    if expected_schema_version is not None and int(sv) != int(expected_schema_version):
        raise PolicyValidationError("schema_version does not match meta_rsi.policy_schema_version")

    diag = raw["diagnostics"]
    _require_exact_keys(diag, {"horizon_weights", "variable_mode", "variable_top_k"}, "diagnostics")
    hw = diag["horizon_weights"]
    _require_exact_keys(hw, set(HORIZON_KEYS), "diagnostics.horizon_weights")
    weights: dict[str, float] = {}
    total = 0.0
    for k in HORIZON_KEYS:
        v = hw[k]
        if not _is_number(v):
            raise PolicyValidationError(f"horizon_weights.{k} must be a finite non-negative number")
        fv = float(v)
        if fv < 0:
            raise PolicyValidationError(f"horizon_weights.{k} must be non-negative")
        weights[k] = fv
        total += fv
    if abs(total - 1.0) > 1e-6:
        raise PolicyValidationError(f"horizon_weights must sum to 1 (got {total})")
    if diag["variable_mode"] not in VARIABLE_MODES:
        raise PolicyValidationError("invalid variable_mode")
    if not _is_int(diag["variable_top_k"]) or not (1 <= int(diag["variable_top_k"]) <= 7):
        raise PolicyValidationError("variable_top_k must be integer in 1..7")

    mem = raw["memory"]
    _require_exact_keys(mem, {"retrieval_mode", "top_k", "include_failures"}, "memory")
    if mem["retrieval_mode"] not in RETRIEVAL_MODES:
        raise PolicyValidationError("invalid retrieval_mode")
    if not _is_int(mem["top_k"]) or not (1 <= int(mem["top_k"]) <= 8):
        raise PolicyValidationError("memory.top_k must be integer in 1..8")
    if type(mem["include_failures"]) is not bool:
        raise PolicyValidationError("include_failures must be boolean")

    cp = raw["candidate_pool"]
    _require_exact_keys(cp, {"mode", "exploration_ratio"}, "candidate_pool")
    if cp["mode"] not in POOL_MODES:
        raise PolicyValidationError("invalid candidate_pool.mode")
    er = cp["exploration_ratio"]
    if not _is_number(er) or not (0.0 <= float(er) <= 1.0):
        raise PolicyValidationError("exploration_ratio must be a finite number in 0..1")

    return StrategyPolicy(
        schema_version=2,
        diagnostics=DiagnosticsPolicy(
            horizon_weights=weights,
            variable_mode=str(diag["variable_mode"]),
            variable_top_k=int(diag["variable_top_k"]),
        ),
        memory=MemoryPolicy(
            retrieval_mode=str(mem["retrieval_mode"]),
            top_k=int(mem["top_k"]),
            include_failures=bool(mem["include_failures"]),
        ),
        candidate_pool=CandidatePoolPolicy(
            mode=str(cp["mode"]),
            exploration_ratio=float(er),
        ),
    )


def parse_policy_yaml(text: str, *, expected_schema_version: int | None = 2) -> StrategyPolicy:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"invalid YAML: {exc}") from exc
    if raw is None:
        raise PolicyValidationError("empty strategy policy YAML")
    return validate_policy_dict(raw, expected_schema_version=expected_schema_version)


def policy_to_dict(policy: StrategyPolicy) -> dict:
    return {
        "schema_version": 2,
        "diagnostics": {
            "horizon_weights": {k: float(policy.diagnostics.horizon_weights[k]) for k in HORIZON_KEYS},
            "variable_mode": str(policy.diagnostics.variable_mode),
            "variable_top_k": int(policy.diagnostics.variable_top_k),
        },
        "memory": {
            "retrieval_mode": str(policy.memory.retrieval_mode),
            "top_k": int(policy.memory.top_k),
            "include_failures": bool(policy.memory.include_failures),
        },
        "candidate_pool": {
            "mode": str(policy.candidate_pool.mode),
            "exploration_ratio": float(policy.candidate_pool.exploration_ratio),
        },
    }


def policy_to_yaml(policy: StrategyPolicy) -> str:
    return yaml.safe_dump(policy_to_dict(policy), sort_keys=False, allow_unicode=True, default_flow_style=False)


def policy_from_dict(raw: dict, *, expected_schema_version: int | None = 2) -> StrategyPolicy:
    return validate_policy_dict(raw, expected_schema_version=expected_schema_version)


# ---------------------------------------------------------------------------
# Deterministic seeds (03 §3.2)
# ---------------------------------------------------------------------------
def search_seed_payload(group: str, run_seed: int, proposal_index: int, agent_version_hash: str) -> dict:
    return {
        "group": str(group),
        "run_seed": int(run_seed),
        "proposal_index": int(proposal_index),
        "agent_version_hash": str(agent_version_hash),
    }


def derive_search_seed(group: str, run_seed: int, proposal_index: int, agent_version_hash: str) -> int:
    return stable_seed(search_seed_payload(group, run_seed, proposal_index, agent_version_hash))


def paired_seed_payload(benchmark_id: str, episode_seed: int, choice_index: int) -> dict:
    return {
        "benchmark_id": str(benchmark_id),
        "episode_seed": int(episode_seed),
        "proposal_index": int(choice_index),
        "pair_seed_version": "1",
    }


def derive_paired_seed(benchmark_id: str, episode_seed: int, choice_index: int) -> int:
    return stable_seed(paired_seed_payload(benchmark_id, episode_seed, choice_index))


# ---------------------------------------------------------------------------
# Deterministic shortlist (03 §3.3)
# ---------------------------------------------------------------------------
@dataclass
class ShortlistResult:
    configs: list[ModelConfig]
    manifest: dict


def config_hamming_distance(a: ModelConfig, b: ModelConfig) -> int:
    return int(
        (a.moving_avg != b.moving_avg)
        + (a.individual != b.individual)
        + (a.norm_mode != b.norm_mode)
        + (a.residual_mlp_hidden != b.residual_mlp_hidden)
    )


def build_shortlist(
    remaining_configs: list[ModelConfig],
    *,
    base_seed: int,
    pool_size: int,
    mode: str,
    exploration_ratio: float,
    reference_configs: list[ModelConfig],
    best_config: ModelConfig,
) -> ShortlistResult:
    if mode not in POOL_MODES:
        raise ValueError(f"invalid candidate pool mode: {mode}")
    er = float(exploration_ratio)
    if not math.isfinite(er) or er < 0.0 or er > 1.0:
        raise ValueError("exploration_ratio must be in [0,1]")
    remaining = sorted(remaining_configs, key=lambda c: c.config_id)
    if len({c.config_id for c in remaining}) != len(remaining):
        raise ValueError("duplicate configs in remaining pool")
    if len(remaining) == 0:
        raise ValueError("remaining pool is empty")
    pool_size = min(int(pool_size), len(remaining))
    if pool_size <= 0:
        raise ValueError("pool_size must be positive")

    rng = random.Random(int(base_seed))
    n_explore = int(math.floor(pool_size * er + 0.5))  # half-up, not Python round()
    explore = rng.sample(remaining, n_explore)
    explore_ids = {c.config_id for c in explore}
    pool = [c for c in remaining if c.config_id not in explore_ids]
    n_struct = pool_size - len(explore)
    structured: list[ModelConfig] = []

    if n_struct > 0:
        if mode == "uniform":
            structured = rng.sample(pool, n_struct)
        elif mode == "diverse":
            available = list(pool)
            shortlist_so_far = list(explore)
            for _ in range(n_struct):
                ref_set = list(reference_configs) + shortlist_so_far
                if not ref_set:
                    pick = min(available, key=lambda c: c.config_id)
                else:
                    def _min_dist(c: ModelConfig) -> int:
                        return min(config_hamming_distance(c, r) for r in ref_set)

                    distances = {c.config_id: _min_dist(c) for c in available}
                    best_dist = max(distances.values())
                    pick = min((c for c in available if distances[c.config_id] == best_dist), key=lambda c: c.config_id)
                structured.append(pick)
                shortlist_so_far.append(pick)
                available.remove(pick)
        elif mode == "best_neighbor":
            ordered = sorted(pool, key=lambda c: (config_hamming_distance(c, best_config), c.config_id))
            structured = ordered[:n_struct]

    selected = list(explore) + list(structured)
    selected_ids = {c.config_id for c in selected}
    if len(selected) < pool_size:
        rest = [c for c in remaining if c.config_id not in selected_ids]
        need = pool_size - len(selected)
        selected.extend(rng.sample(rest, min(need, len(rest))))

    final = sorted(selected, key=lambda c: c.config_id)
    manifest = {
        "base_seed": int(base_seed),
        "mode": mode,
        "exploration_ratio": er,
        "pool_size": int(pool_size),
        "n_explore": int(n_explore),
        "shortlist_config_ids": [c.config_id for c in final],
    }
    return ShortlistResult(configs=final, manifest=manifest)


# ---------------------------------------------------------------------------
# Strategy Memory retrieval (03 §6.2)
# ---------------------------------------------------------------------------
_CONFIG_ID_RE = re.compile(r"^ma(\d+)_ind([01])_(none|nlinear|revin_no_affine)_mlp(\d+)$")


def parse_config_id(config_id: str) -> dict:
    m = _CONFIG_ID_RE.match(str(config_id or ""))
    if not m:
        return {"config_id": str(config_id)}
    return {
        "moving_avg": int(m.group(1)),
        "individual": bool(int(m.group(2))),
        "norm_mode": m.group(3),
        "residual_mlp_hidden": int(m.group(4)),
    }


def _is_failure_event(e: dict) -> bool:
    return e.get("status") in ("failed_run", "failed_promotion_run")


def _recent_sorted(events: list[dict]) -> list[dict]:
    return sorted(events, key=lambda e: (str(e.get("timestamp", "")), str(e.get("event_id", ""))), reverse=True)


def retrieve_memory(events: list[dict], policy: StrategyPolicy) -> list[dict]:
    """Policy-driven memory retrieval; does not modify input events."""
    events = [dict(e) for e in events]
    if policy.memory.include_failures:
        candidates = list(events)
    else:
        candidates = [e for e in events if not _is_failure_event(e)]
    mode = policy.memory.retrieval_mode
    top_k = int(policy.memory.top_k)
    if top_k <= 0:
        return []
    if mode == "recent":
        return _recent_sorted(candidates)[:top_k]
    if mode == "best_and_failures":
        valid_statuses = {"rejected_screening", "rejected_promotion", "promoted"}
        valid = [e for e in candidates if e.get("status") in valid_statuses]

        def _desc_key(e: dict):
            g = e.get("search_mse_gain_pct")
            if g is None:
                return (1, 0.0, str(e.get("event_id", "")))
            return (0, -float(g), str(e.get("event_id", "")))

        def _asc_key(e: dict):
            g = e.get("search_mse_gain_pct")
            if g is None:
                return (0, 0.0, str(e.get("event_id", "")))
            return (1, float(g), str(e.get("event_id", "")))

        valid_sorted = sorted(valid, key=_desc_key)
        valid_ids = {e.get("event_id") for e in valid_sorted}
        rest = [e for e in candidates if e.get("event_id") not in valid_ids]
        rest_sorted = sorted(rest, key=_asc_key)
        merged: list[dict] = []
        seen: set = set()
        for e in valid_sorted + rest_sorted:
            eid = e.get("event_id")
            if eid not in seen:
                seen.add(eid)
                merged.append(e)
        selected = merged[:top_k]
        if len(selected) < top_k:
            for e in _recent_sorted(candidates):
                eid = e.get("event_id")
                if eid not in seen:
                    seen.add(eid)
                    selected.append(e)
                if len(selected) >= top_k:
                    break
        return selected
    if mode == "coverage":
        covered: set = set()
        remaining = list(candidates)
        selected: list[dict] = []
        while len(selected) < top_k and remaining:
            best_e = None
            best_new = -1
            best_pairs: set = set()
            for e in sorted(remaining, key=lambda x: str(x.get("event_id", ""))):
                dims = parse_config_id(e.get("config_id", ""))
                new_pairs = {(k, v) for k, v in dims.items() if (k, v) not in covered}
                if len(new_pairs) > best_new:
                    best_new = len(new_pairs)
                    best_e = e
                    best_pairs = new_pairs
            assert best_e is not None
            selected.append(best_e)
            remaining.remove(best_e)
            covered |= best_pairs
        return selected
    raise ValueError(f"unknown retrieval_mode: {mode}")


# ---------------------------------------------------------------------------
# Diagnostics filtering and policy context (03 §6.1, §4.1, §4.3)
# ---------------------------------------------------------------------------
def filter_diagnostics(diag: dict, policy: StrategyPolicy) -> dict:
    """Apply policy weights / variable exposure to an aggregated Diagnostics dict."""
    mse = float(diag["mse"])
    mae = float(diag["mae"])
    horizon_groups = {
        g: {
            "mse": float(diag["horizon_groups"][g]["mse"]),
            "mae": float(diag["horizon_groups"][g]["mae"]),
        }
        for g in HORIZON_KEYS
    }
    weights = policy.diagnostics.horizon_weights
    denom = max(mse, 1e-8)
    weighted_error = float(sum(float(weights[g]) * horizon_groups[g]["mse"] / denom for g in HORIZON_KEYS))
    priority = sorted(HORIZON_KEYS, key=lambda g: (-float(weights[g]), PRIORITY_ORDER[g]))[:2]

    var_diag = diag["variables"]
    if policy.diagnostics.variable_mode == "all":
        exposed = list(VARIABLE_ORDER)
    else:
        k = int(policy.diagnostics.variable_top_k)
        ranked = sorted(
            var_diag.keys(), key=lambda v: (-float(var_diag[v]["mse"]), VAR_INDEX.get(v, 999))
        )[:k]
        exposed = sorted(ranked, key=lambda v: VAR_INDEX.get(v, 999))
    variables = {
        v: {"mse": float(var_diag[v]["mse"]), "mae": float(var_diag[v]["mae"])} for v in exposed
    }
    fd = {k: float(diag["forecast_distribution"][k]) for k in DISTRIBUTION_FIELDS}
    return {
        "mse": mse,
        "mae": mae,
        "horizon_groups": horizon_groups,
        "variables": variables,
        "forecast_distribution": fd,
        "weighted_horizon_error": weighted_error,
        "priority_horizon_groups": priority,
        "exposed_variables": exposed,
    }


def _add_evidence(prefix: str, filtered: dict, out: dict) -> None:
    out[f"{prefix}.search_mse"] = float(filtered["mse"])
    out[f"{prefix}.search_mae"] = float(filtered["mae"])
    for g in HORIZON_KEYS:
        out[f"{prefix}.horizon_groups.{g}.mse"] = float(filtered["horizon_groups"][g]["mse"])
        out[f"{prefix}.horizon_groups.{g}.mae"] = float(filtered["horizon_groups"][g]["mae"])
    for v, m in filtered["variables"].items():
        out[f"{prefix}.variables.{v}.mse"] = float(m["mse"])
        out[f"{prefix}.variables.{v}.mae"] = float(m["mae"])
    for f in DISTRIBUTION_FIELDS:
        out[f"{prefix}.forecast_distribution.{f}"] = float(filtered["forecast_distribution"][f])


def build_policy_context(
    agent_version: Any,
    *,
    best_diagnostics: dict,
    last_diagnostics: dict | None,
    memory_events: list[dict],
    shortlist: list[ModelConfig],
    budget_remaining: dict,
    split_name: str,
) -> dict:
    """Single entry point for Proposer context; enforces policy filtering and data boundaries."""
    if split_name not in ("search", "meta_validation", "meta_audit"):
        raise ValueError(f"invalid split for proposer context: {split_name}")
    policy: StrategyPolicy = agent_version.strategy_policy
    best_f = filter_diagnostics(best_diagnostics, policy)
    last_f = filter_diagnostics(last_diagnostics, policy) if last_diagnostics is not None else None

    evidence_values: dict[str, float] = {}
    _add_evidence("best", best_f, evidence_values)
    if last_f is not None:
        _add_evidence("last", last_f, evidence_values)

    examples = [
        f"best.search_mse = {evidence_values['best.search_mse']:.4f}",
        f"best.horizon_groups.{best_f['priority_horizon_groups'][0]}.mse = "
        f"{evidence_values['best.horizon_groups.' + best_f['priority_horizon_groups'][0] + '.mse']:.4f}",
    ]

    visible_memory = retrieve_memory(memory_events, policy)
    visible_ids = [str(e["event_id"]) for e in visible_memory]
    # Compact but complete projection of shortlist configs (the four fields are what the Proposer chooses;
    # program-owned config_id is shown for reference only and must not be echoed as an ID/hash).
    candidates_ctx = [
        {"config_id": c.config_id, **c.four_fields()} for c in sorted(shortlist, key=lambda c: c.config_id)
    ]
    # Keep only the fields a Proposer needs from memory events (traceable event_id retained for memory_refs)
    compact_memory = []
    for e in visible_memory:
        compact_memory.append(
            {
                "event_id": e.get("event_id"),
                "candidate_id": e.get("candidate_id"),
                "config_id": e.get("config_id"),
                "status": e.get("status"),
                "search_mse_gain_pct": e.get("search_mse_gain_pct"),
                "search_mae_regression_pct": e.get("search_mae_regression_pct"),
                "failure_reason": e.get("failure_reason"),
                "promoted": e.get("promoted"),
            }
        )

    policy_summary = {
        "weighted_horizon_error_best": best_f["weighted_horizon_error"],
        "priority_horizon_groups": best_f["priority_horizon_groups"],
        "exposed_variables": best_f["exposed_variables"],
        "memory_retrieval_mode": policy.memory.retrieval_mode,
        "memory_top_k": int(policy.memory.top_k),
        "memory_include_failures": bool(policy.memory.include_failures),
        "candidate_pool_mode": policy.candidate_pool.mode,
        "exploration_ratio": float(policy.candidate_pool.exploration_ratio),
    }
    if last_f is not None:
        policy_summary["weighted_horizon_error_last"] = last_f["weighted_horizon_error"]

    compact_budget = {
        "llm_calls_remaining": budget_remaining.get("llm_calls_remaining"),
        "model_fits_remaining": budget_remaining.get("model_fits_remaining"),
    }
    context = {
        "split": split_name,
        "policy_summary": policy_summary,
        "best_diagnostics": best_f,
        "last_diagnostics": last_f,
        "evidence_values": evidence_values,
        "evidence_format_examples": examples,
        "visible_memory": compact_memory,
        "visible_memory_ids": visible_ids,
        "available_candidate_configs": candidates_ctx,
        "budget_remaining": compact_budget,
    }
    return context
