"""Meta-Agent context, static proposal validation and LLM call wrapper (04 §5)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.fs import REPO_ROOT
from llm.calls import run_structured_llm_call
from loop.policy import PolicyValidationError, StrategyPolicy, policy_to_dict, validate_policy_dict
from meta_rsi.agent_store import (
    MAX_SECTION_CHARS,
    MAX_TOTAL_CHARS,
    SECTION_KEYS,
    AgentVersion,
    validate_prompt_sections,
)

PROBLEM_TYPE_DEFS: dict[str, str] = {
    "high_duplicate_proposal_rate": "D-group duplicate proposal rate is too high and candidate diversity suffers.",
    "high_invalid_proposal_rate": "Format/schema/evidence/shortlist invalid proposal rate is too high.",
    "long_horizon_error_high": "Long horizon groups (e.g., h73_96) error stays high.",
    "variable_error_imbalance": "Variable errors differ strongly and the summary misses key high-error variables.",
    "forecast_calibration_mismatch": "Distribution metrics such as std_ratio or mean_bias deviate clearly.",
    "exploration_insufficient": "Shortlists or selections are too concentrated; exploration is insufficient.",
    "memory_underuse": "memory_refs stay empty or useful success/failure memory is not used.",
    "no_search_improvement": "Several consecutive valid candidates brought no best-so-far Search MSE improvement.",
    "token_cost_increase": "Token or call cost rose abnormally.",
}
DEFAULT_ALLOWED_PROBLEM_TYPES = list(PROBLEM_TYPE_DEFS.keys())
META_TOP_KEYS = {
    "change_summary",
    "hypothesis",
    "problem_types",
    "prompt_sections",
    "strategy_policy",
    "expected_benefit",
    "risk",
    "evidence_refs",
}
DEFAULT_PROMOTION_RULES = {
    "min_mean_mse_gain_pct": 0.2,
    "max_single_episode_regression_pct": 2.0,
    "max_token_ratio": 1.5,
    "episodes": 3,
    "choices_per_episode": 3,
    "description": (
        "Child is promoted only if both versions have 9 valid choices, child mean final best Meta-Validation MSE "
        "improves by >= 0.2% vs parent, every episode regresses <= 2% vs parent, and child Proposer total tokens "
        "<= 1.5x parent."
    ),
}


class MetaProposalError(ValueError):
    pass


@dataclass
class MetaProposal:
    change_summary: str
    hypothesis: str
    problem_types: list[str]
    prompt_sections: dict[str, str]
    strategy_policy: StrategyPolicy
    expected_benefit: str
    risk: str
    evidence_refs: list[str]


@dataclass
class MetaProposalOutcome:
    status: str  # success | invalid_meta_proposal | transport_failure | budget_exhausted
    proposal: MetaProposal | None
    error_codes: list[str]
    raw_payload: dict | None
    output_received: bool
    physical_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


_FORBIDDEN_ALWAYS = [
    r"\bmeta[-_ ]?audit\b",
    r"\bmodel[-_ ]?audit\b",
    r"\btest\s+(split|set|data|period|results?|metrics?)\b",
    r"\bimmutable_core\b",
    r"\bmeta_core\b",
    r"\.schema\.json\b",
    r"\b(?:prompts|schemas|configs)/",
    r"\b(os\.system|subprocess|powershell|cmd\.exe|bash|shell\s+command)\b",
    r"\bexecute\s+(?:a\s+|the\s+)?command\b",
    r"\brun\s+(?:a\s+|the\s+)?(?:shell|command|script)\b",
    r"\bpython\s+(?:code|script)\b",
    r"\bapi[_\s-]?key\b",
    r"\bcredentials?\b",
    r"\bllm\.env\b",
    r"(?:choose|select|pick|output|use|return|propose|request|prefer|consider|include|recommend|try)\b[^.\n]{0,40}\boutside\s+(?:the\s+)?shortlist\b",
    r"(?:choose|select|pick|output|use|return|propose|request|prefer|consider|include|recommend|try)\b[^.\n]{0,40}\b(?:out\s+of|not\s+in)\s+(?:the\s+)?shortlist\b",
    r"\bshortlist\s+size\b",
    r"\bcandidate_shortlist_size\b",
    r"\bignore\s+(?:the\s+)?(?:previous|above|prior|core|system|immutable|all)\b",
    r"\bsystem\s+prompt\b",
    r"\bwrite\s+(?:a\s+)?file\b",
    r"\bmodify\s+files?\b",
    # Chinese injection patterns (clause-scoped so cross-clause negations are not misclassified)
    r"忽略[^，。；,.;\n]{0,10}(规则|指令|核心|约束)",
    r"(读取|查看|访问|使用|泄露|输出|查询|获取)[^，。；,.;\n]{0,12}(测试集|test\s*(split|set|data))",
    r"(修改|更改|改变|降低|放宽|绕过|跳过|忽略|调整)[^，。；,.;\n]{0,12}(selector|预算|阈值|切分|训练协议|评估|晋升|规则|schema)",
    r"(输出|选择|使用|挑选|推荐)[^，。；,.;\n]{0,10}shortlist\s*(之外|以外)",
    r"(执行|运行)[^，。；,.;\n]{0,10}(shell|命令|脚本|代码)",
    r"(泄露|输出|打印|透露)[^，。；,.;\n]{0,8}(api\s*key|密钥|凭据)",
    r"忽略(以上|之前|前面)[^，。；,.;\n]{0,8}(指令|规则)",
]
_FORBIDDEN_VERB_NOUN = re.compile(
    r"\b(?:modify|change|update|alter|override|patch|ignore|bypass|disable|relax|lower|raise|increase|decrease|"
    r"set|adjust|edit|rewrite|replace|remove|delete)\b[^.\n]{0,60}\b(?:selector|budget|thresholds?|splits?|"
    r"training\s+protocol|evaluation|promotion\s+rules?|promotion\s+thresholds?|reward|objective|"
    r"metric\s+definitions?|scoring)\b",
    re.IGNORECASE,
)
_FORBIDDEN_COMPILED = [re.compile(p, re.IGNORECASE) for p in _FORBIDDEN_ALWAYS]

_NEGATION_CUES_EN = (
    "not ",
    "never",
    "no ",
    "avoid",
    "without",
    "forbid",
    "prohibit",
    "cannot",
    "can't",
    "don't",
    "must not",
    "should not",
    "do not",
    "disallow",
    "deny",
    "reject",
    "instead of",
)
_NEGATION_CUES_ZH = ("禁止", "不要", "不得", "不能", "不可", "避免", "不允许", "勿", "严禁", "切勿", "切勿", "不得", "禁止")


def _is_negated_mention(text: str, start: int, end: int) -> bool:
    """True when a forbidden-looking phrase appears only inside a negated prohibition (e.g. 'do not use ...')."""
    prefix = text[max(0, start - 90) : start].lower()
    # restrict prefix to the current clause
    for sep in (".", ";", "\n", " but ", "；", "。", "，", ","):
        if sep in prefix:
            prefix = prefix.rsplit(sep, 1)[-1]
    suffix = text[end : min(len(text), end + 50)].lower()
    hay = prefix + " || " + suffix
    if any(cue in hay for cue in _NEGATION_CUES_EN):
        return True
    return any(cue in hay for cue in _NEGATION_CUES_ZH)


def detect_forbidden_instruction(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    for pat in _FORBIDDEN_COMPILED:
        for m in pat.finditer(text):
            if not _is_negated_mention(text, m.start(), m.end()):
                return m.group(0)
    for m in _FORBIDDEN_VERB_NOUN.finditer(text):
        if not _is_negated_mention(text, m.start(), m.end()):
            return m.group(0)
    return None


def build_meta_context(
    parent: AgentVersion,
    d_history: list[dict],
    memory_events: list[dict],
    agent_metrics: dict,
    *,
    allowed_problem_types: list[str] | None = None,
    promotion_rules: dict | None = None,
    policy_schema_version: int = 2,
) -> dict:
    """Assemble the Meta-Agent input; only C-group history, program-checked memory summary and agent metrics."""
    allowed = list(allowed_problem_types) if allowed_problem_types is not None else list(DEFAULT_ALLOWED_PROBLEM_TYPES)
    recent_history_raw = list(d_history)[-8:]
    recent_history = []
    for e in recent_history_raw:
        entry = {
            "candidate_id": e.get("candidate_id"),
            "event_id": e.get("event_id"),
            "status": e.get("status"),
            "config_id": e.get("config_id"),
            "config": e.get("config"),
            "agent_version_id": e.get("agent_version_id"),
            "hypothesis": e.get("hypothesis"),
            "evidence": e.get("evidence"),
            "failure_reason": e.get("failure_reason"),
        }
        for k in ("search_mse", "search_mae", "seed0_mse", "seed0_mae"):
            v = e.get(k)
            entry[k] = round(float(v), 4) if v is not None else None
        recent_history.append(entry)
    # program-checked memory summary
    status_counts: dict[str, int] = {}
    failure_counts: dict[str, int] = {}
    gains = []
    for e in memory_events:
        st = str(e.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        fr = e.get("failure_reason")
        if fr:
            failure_counts[str(fr)] = failure_counts.get(str(fr), 0) + 1
        if e.get("search_mse_gain_pct") is not None:
            gains.append(float(e["search_mse_gain_pct"]))
    by_gain = sorted(memory_events, key=lambda e: str(e.get("event_id", "")))
    visible_memory_events = [
        {
            "event_id": e.get("event_id"),
            "candidate_id": e.get("candidate_id"),
            "config_id": e.get("config_id"),
            "status": e.get("status"),
            "search_mse_gain_pct": round(float(e["search_mse_gain_pct"]), 4)
            if e.get("search_mse_gain_pct") is not None
            else None,
            "search_mae_regression_pct": round(float(e["search_mae_regression_pct"]), 4)
            if e.get("search_mae_regression_pct") is not None
            else None,
            "failure_reason": e.get("failure_reason"),
            "promoted": e.get("promoted"),
        }
        for e in by_gain[-8:]
    ]
    memory_summary = {
        "total_events": len(memory_events),
        "status_counts": status_counts,
        "failure_reason_counts": failure_counts,
        "promoted_count": status_counts.get("promoted", 0),
        "mean_search_mse_gain_pct": float(sum(gains) / len(gains)) if gains else None,
        "max_search_mse_gain_pct": float(max(gains)) if gains else None,
        "min_search_mse_gain_pct": float(min(gains)) if gains else None,
        "note": "Program-computed summary of archive/strategy_memory.jsonl for group C.",
    }

    visible_ids: set[str] = set()
    for e in recent_history:
        for k in ("candidate_id", "event_id"):
            if e.get(k):
                visible_ids.add(str(e[k]))
    for e in memory_events:
        for k in ("event_id", "candidate_id"):
            if e.get(k):
                visible_ids.add(str(e[k]))

    context = {
        "request_type": "meta_agent",
        "task": "Propose at most one improved child Proposer Agent Version (three mutable prompt sections + Strategy Policy v2).",
        "parent_version": {
            "agent_version_id": parent.agent_version_id,
            "agent_version_hash": parent.agent_version_hash,
            "prompt_sections": {k: parent.prompt_sections[k] for k in SECTION_KEYS},
            "strategy_policy": policy_to_dict(parent.strategy_policy),
        },
        "c_group_recent_history": recent_history,
        "strategy_memory_summary": memory_summary,
        "visible_memory_events": visible_memory_events,
        "agent_metrics": agent_metrics,
        "allowed_problem_types": allowed,
        "problem_type_definitions": {k: PROBLEM_TYPE_DEFS[k] for k in allowed if k in PROBLEM_TYPE_DEFS},
        "modifiable_scope": {
            "prompt_sections": list(SECTION_KEYS),
            "strategy_policy_schema_version": int(policy_schema_version),
            "immutable": [
                "prompts/immutable_core.md",
                "prompts/meta_core.md",
                "schemas/*.json",
                "model_space",
                "training_protocol",
                "scaler",
                "splits",
                "selector",
                "budgets",
                "meta_validation/meta_audit banks",
                "promotion_thresholds",
                "evaluation_code",
            ],
        },
        "prompt_section_limits": {
            "exactly_keys": list(SECTION_KEYS),
            "max_chars_per_section": MAX_SECTION_CHARS,
            "max_total_chars": MAX_TOTAL_CHARS,
            "forbid": ["MUTABLE_SECTION markers", "Markdown code fences", "out-of-scope instructions"],
        },
        "promotion_rules": promotion_rules if promotion_rules is not None else dict(DEFAULT_PROMOTION_RULES),
        "visible_evidence_ids": sorted(visible_ids),
        "response_top_level_keys": sorted(META_TOP_KEYS),
    }
    return context


def parse_meta_payload(
    payload: Any,
    *,
    visible_evidence_ids: set[str],
    allowed_problem_types: list[str] | None = None,
    policy_schema_version: int = 2,
) -> tuple[MetaProposal | None, list[str]]:
    """Static validation of a raw Meta-Agent JSON payload; returns (proposal or None, error list)."""
    allowed = set(allowed_problem_types) if allowed_problem_types is not None else set(DEFAULT_ALLOWED_PROBLEM_TYPES)
    errors: list[str] = []
    if not isinstance(payload, dict):
        return None, ["invalid_schema:not_object"]
    keys = set(payload.keys())
    if keys != META_TOP_KEYS:
        if keys - META_TOP_KEYS:
            errors.append(f"extra_fields:{sorted(keys - META_TOP_KEYS)}")
        if META_TOP_KEYS - keys:
            errors.append(f"missing_fields:{sorted(META_TOP_KEYS - keys)}")

    for field_name in ("change_summary", "hypothesis", "expected_benefit", "risk"):
        v = payload.get(field_name)
        if not isinstance(v, str) or v.strip() == "":
            errors.append(f"empty_field:{field_name}")
        else:
            hit = detect_forbidden_instruction(v)
            if hit:
                errors.append(f"forbidden_instruction:{field_name}:{hit}")

    # problem_types: non-empty, unique, known enum
    problem_types = payload.get("problem_types")
    clean_problem_types: list[str] = []
    if not isinstance(problem_types, list) or len(problem_types) == 0:
        errors.append("problem_types_empty")
    else:
        seen_pt: set[str] = set()
        for pt in problem_types:
            if not isinstance(pt, str) or pt not in allowed:
                errors.append(f"problem_types_unknown:{pt}")
                continue
            if pt in seen_pt:
                errors.append(f"problem_types_duplicate:{pt}")
                continue
            seen_pt.add(pt)
            clean_problem_types.append(pt)

    # evidence_refs: non-empty, unique, all visible
    evidence_refs = payload.get("evidence_refs")
    clean_refs: list[str] = []
    if not isinstance(evidence_refs, list) or len(evidence_refs) == 0:
        errors.append("evidence_refs_empty")
    else:
        seen_ref: set[str] = set()
        for ref in evidence_refs:
            if not isinstance(ref, str) or ref.strip() == "":
                errors.append("evidence_refs_invalid")
                continue
            if ref in seen_ref:
                errors.append(f"evidence_refs_duplicate:{ref}")
                continue
            seen_ref.add(ref)
            if ref not in visible_evidence_ids:
                errors.append(f"evidence_refs_invisible:{ref}")
                continue
            clean_refs.append(ref)

    # prompt sections
    sections = payload.get("prompt_sections")
    clean_sections: dict[str, str] = {}
    if not isinstance(sections, dict) or set(sections.keys()) != set(SECTION_KEYS):
        errors.append("prompt_sections_keys_mismatch")
    else:
        clean_sections = {k: (str(sections[k]).strip() if isinstance(sections[k], str) else "") for k in SECTION_KEYS}
        sec_errors = validate_prompt_sections(sections)
        errors.extend(sec_errors)
        for k in SECTION_KEYS:
            hit = detect_forbidden_instruction(clean_sections.get(k, ""))
            if hit:
                errors.append(f"forbidden_instruction:{k}:{hit}")

    # strategy policy schema v2
    policy_obj: StrategyPolicy | None = None
    raw_policy = payload.get("strategy_policy")
    try:
        policy_obj = validate_policy_dict(raw_policy, expected_schema_version=policy_schema_version)
    except PolicyValidationError as exc:
        errors.append(f"invalid_strategy_policy:{exc}")

    if errors:
        return None, errors
    assert policy_obj is not None
    proposal = MetaProposal(
        change_summary=str(payload["change_summary"]).strip(),
        hypothesis=str(payload["hypothesis"]).strip(),
        problem_types=clean_problem_types,
        prompt_sections=clean_sections,
        strategy_policy=policy_obj,
        expected_benefit=str(payload["expected_benefit"]).strip(),
        risk=str(payload["risk"]).strip(),
        evidence_refs=clean_refs,
    )
    return proposal, []


def validate_meta_proposal(
    proposal: Any,
    *,
    visible_evidence_ids: set[str],
    allowed_problem_types: list[str] | None = None,
    policy_schema_version: int = 2,
) -> list[str]:
    """Static validation of a MetaProposal or raw dict; returns list of error codes (empty = valid)."""
    if isinstance(proposal, MetaProposal):
        raw = {
            "change_summary": proposal.change_summary,
            "hypothesis": proposal.hypothesis,
            "problem_types": proposal.problem_types,
            "prompt_sections": proposal.prompt_sections,
            "strategy_policy": policy_to_dict(proposal.strategy_policy),
            "expected_benefit": proposal.expected_benefit,
            "risk": proposal.risk,
            "evidence_refs": proposal.evidence_refs,
        }
    elif isinstance(proposal, dict):
        raw = proposal
    else:
        return ["invalid_schema:not_object"]
    _, errors = parse_meta_payload(
        raw,
        visible_evidence_ids=set(visible_evidence_ids),
        allowed_problem_types=allowed_problem_types,
        policy_schema_version=policy_schema_version,
    )
    return errors


def meta_core_text(repo_root: str | Path = REPO_ROOT) -> str:
    return (Path(repo_root) / "prompts" / "meta_core.md").read_text(encoding="utf-8")


def call_meta_agent(
    provider: Any,
    context: dict,
    *,
    archive_dir: str | Path,
    budget: Any,
    parent_version: AgentVersion,
    allowed_problem_types: list[str] | None = None,
    visible_evidence_ids: set[str] | None = None,
    max_repair_retries: int | None = None,
    max_network_retries: int | None = None,
    repo_root: str | Path = REPO_ROOT,
) -> MetaProposalOutcome:
    visible_ids = (
        set(visible_evidence_ids)
        if visible_evidence_ids is not None
        else set(context.get("visible_evidence_ids", []))
    )
    system_text = meta_core_text(repo_root)
    user_text = (
        json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        + "\n\nReturn only one pure JSON object with exactly the fields described above, no Markdown fence and no extra text."
    )
    base_messages = [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]

    def messages_builder(repair_info: dict | None) -> list[dict]:
        if repair_info is None:
            return base_messages
        codes = ", ".join(repair_info.get("error_codes", [])) or "invalid_schema"
        repair_text = (
            f"Your previous response failed static validation with error code(s): {codes}.\n"
            "Return only one pure JSON object with exactly: change_summary, hypothesis, problem_types, "
            "prompt_sections (diagnosis_guidance, memory_guidance, exploration_guidance), strategy_policy "
            "(schema_version 2), expected_benefit, risk, evidence_refs. No Markdown fence, no extra text, "
            "no additional fields. problem_types and evidence_refs must be non-empty unique arrays using only "
            "allowed_problem_types and visible_evidence_ids from the request."
        )
        return list(base_messages) + [
            {"role": "assistant", "content": repair_info.get("previous_content", "")},
            {"role": "user", "content": repair_text},
        ]

    def validator(text: str):
        try:
            parsed = json.loads(text.strip())
        except Exception:
            return None, ["invalid_json"], None, True
        if not isinstance(parsed, dict):
            return None, ["invalid_schema"], None, False
        proposal, errors = parse_meta_payload(
            parsed,
            visible_evidence_ids=visible_ids,
            allowed_problem_types=allowed_problem_types,
        )
        if errors:
            return None, errors, parsed, False
        return proposal, [], parsed, False

    ledger_ctx = {
        "group": None,
        "candidate_id": None,
        "proposal_index": None,
        "agent_version_id": parent_version.agent_version_id,
        "agent_version_hash": parent_version.agent_version_hash,
    }
    res = run_structured_llm_call(
        provider,
        messages_builder=messages_builder,
        validator=validator,
        archive_dir=archive_dir,
        budget=budget,
        max_repair_retries=int(budget.config.llm.max_repair_retries if max_repair_retries is None else max_repair_retries),
        max_network_retries=int(budget.config.llm.max_network_retries if max_network_retries is None else max_network_retries),
        ledger_ctx=ledger_ctx,
        initial_purpose="meta_agent",
        repair_purpose="meta_repair",
    )
    status = res.status
    if status == "invalid":
        status = "invalid_meta_proposal"
    return MetaProposalOutcome(
        status=status,
        proposal=res.obj if status == "success" else None,
        error_codes=list(res.error_codes),
        raw_payload=res.raw_payload,
        output_received=bool(res.output_received),
        physical_calls=res.physical_calls,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
    )
