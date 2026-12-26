"""Proposer prompt assembly, output validation and LLM call wrapper (03 §4)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from common.fs import REPO_ROOT
from llm.calls import StructuredCallResult, run_structured_llm_call
from loop.config_space import (
    VALID_MLP_HIDDEN,
    VALID_MOVING_AVG,
    VALID_NORM_MODES,
    ModelConfig,
    config_from_dict,
    make_config,
)

EVIDENCE_TOLERANCE = Decimal("0.001")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
PROPOSER_TOP_KEYS = {"hypothesis", "evidence", "config", "expected_effect", "risk", "memory_refs"}
CONFIG_KEYS = {"moving_avg", "individual", "norm_mode", "residual_mlp_hidden"}


class ProposalValidationError(ValueError):
    def __init__(self, code: str, message: str = ""):
        self.code = code
        super().__init__(f"{code}: {message}" if message else code)


@dataclass
class ValidatedProposal:
    hypothesis: str
    evidence: list[str]
    config: ModelConfig
    expected_effect: str
    risk: str
    memory_refs: list[str]


@dataclass
class ProposalCallOutcome:
    status: str  # success | invalid | transport_failure | budget_exhausted
    validated: ValidatedProposal | None
    error_codes: list[str]
    raw_payload: dict | None
    output_received: bool
    physical_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    last_outcome: str | None


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def immutable_core_text(repo_root: str | Path = REPO_ROOT) -> str:
    return _read_text(Path(repo_root) / "prompts" / "immutable_core.md")


def proposer_schema_text(repo_root: str | Path = REPO_ROOT) -> str:
    return _read_text(Path(repo_root) / "schemas" / "proposer_response.schema.json")


def _non_empty_str(x: Any) -> bool:
    return isinstance(x, str) and len(x.strip()) > 0


def validate_proposer_output(
    payload: dict,
    *,
    shortlist: list[ModelConfig],
    evidence_values: dict[str, float],
    visible_memory_ids: set[str],
) -> ValidatedProposal:
    """Validate a parsed Proposer output dict; raises ProposalValidationError with a fixed code."""
    if not isinstance(payload, dict):
        raise ProposalValidationError("invalid_schema", "top-level must be a JSON object")
    keys = set(payload.keys())
    if keys != PROPOSER_TOP_KEYS:
        raise ProposalValidationError(
            "invalid_schema", f"top-level keys mismatch missing={sorted(PROPOSER_TOP_KEYS - keys)} extra={sorted(keys - PROPOSER_TOP_KEYS)}"
        )
    for field_name in ("hypothesis", "expected_effect", "risk"):
        if not _non_empty_str(payload[field_name]):
            raise ProposalValidationError("invalid_schema", f"{field_name} must be a non-empty string")
    for list_name in ("evidence", "memory_refs"):
        val = payload[list_name]
        if not isinstance(val, list):
            raise ProposalValidationError("invalid_schema", f"{list_name} must be an array")
        for item in val:
            if not _non_empty_str(item):
                raise ProposalValidationError("invalid_schema", f"{list_name} items must be non-empty strings")

    cfg = payload["config"]
    if not isinstance(cfg, dict) or set(cfg.keys()) != CONFIG_KEYS:
        raise ProposalValidationError("invalid_schema", "config must contain exactly the four fields")
    if isinstance(cfg["moving_avg"], bool) or not isinstance(cfg["moving_avg"], int) or cfg["moving_avg"] not in VALID_MOVING_AVG:
        raise ProposalValidationError("invalid_schema", "invalid moving_avg")
    if type(cfg["individual"]) is not bool:
        raise ProposalValidationError("invalid_schema", "individual must be boolean")
    if not isinstance(cfg["norm_mode"], str) or cfg["norm_mode"] not in VALID_NORM_MODES:
        raise ProposalValidationError("invalid_schema", "invalid norm_mode")
    if (
        isinstance(cfg["residual_mlp_hidden"], bool)
        or not isinstance(cfg["residual_mlp_hidden"], int)
        or cfg["residual_mlp_hidden"] not in VALID_MLP_HIDDEN
    ):
        raise ProposalValidationError("invalid_schema", "invalid residual_mlp_hidden")

    # Evidence: exact path, Decimal strict parse, absolute tolerance 0.001, no duplicate paths
    seen_paths: set[str] = set()
    for item in payload["evidence"]:
        if "=" not in item:
            raise ProposalValidationError("invalid_evidence_value", f"missing '=' in evidence item: {item!r}")
        path_raw, value_raw = item.split("=", 1)
        path = path_raw.strip()
        raw_value = value_raw.strip()
        if not path or path not in evidence_values:
            raise ProposalValidationError("invalid_evidence_path", f"unknown evidence path: {path!r}")
        if path in seen_paths:
            raise ProposalValidationError("duplicate_evidence_path", f"duplicate path: {path!r}")
        seen_paths.add(path)
        if not raw_value or not _NUMBER_RE.match(raw_value):
            raise ProposalValidationError("invalid_evidence_value", f"non-numeric evidence value: {raw_value!r}")
        try:
            proposed = Decimal(raw_value)
        except (InvalidOperation, ValueError) as exc:
            raise ProposalValidationError("invalid_evidence_value", str(exc)) from exc
        if not proposed.is_finite():
            raise ProposalValidationError("invalid_evidence_value", "non-finite evidence value")
        context_value = Decimal(str(float(evidence_values[path])))
        if abs(proposed - context_value) > EVIDENCE_TOLERANCE:
            raise ProposalValidationError(
                "invalid_evidence_value", f"value {proposed} differs from context {context_value} by more than 0.001"
            )

    # memory_refs must exactly match visible ids
    for ref in payload["memory_refs"]:
        if ref not in visible_memory_ids:
            raise ProposalValidationError("invalid_memory_ref", f"memory ref not visible: {ref!r}")

    # config must exactly match one shortlist entry; program owns config_id/config_hash
    matched: ModelConfig | None = None
    wanted = (
        cfg["moving_avg"],
        bool(cfg["individual"]),
        cfg["norm_mode"],
        cfg["residual_mlp_hidden"],
    )
    for cand in shortlist:
        if (cand.moving_avg, cand.individual, cand.norm_mode, cand.residual_mlp_hidden) == wanted:
            matched = cand
            break
    if matched is None:
        raise ProposalValidationError("config_not_in_shortlist", f"config {wanted} is not in shortlist")

    return ValidatedProposal(
        hypothesis=payload["hypothesis"],
        evidence=list(payload["evidence"]),
        config=matched,
        expected_effect=payload["expected_effect"],
        risk=payload["risk"],
        memory_refs=list(payload["memory_refs"]),
    )


def _shortlist_from_context(context: dict) -> list[ModelConfig]:
    configs = []
    for c in context.get("available_candidate_configs", []):
        configs.append(
            make_config(int(c["moving_avg"]), bool(c["individual"]), str(c["norm_mode"]), int(c["residual_mlp_hidden"]))
        )
    return configs


def build_proposer_messages(
    agent_version: Any,
    context: dict,
    *,
    repo_root: str | Path = REPO_ROOT,
    repair_info: dict | None = None,
    base_messages: list[dict] | None = None,
) -> list[dict]:
    if repair_info is not None and base_messages is not None:
        codes = ", ".join(repair_info.get("error_codes", [])) or "invalid_schema"
        repair_text = (
            "Your previous response failed validation with error code(s): "
            f"{codes}.\n"
            "Return only one pure JSON object matching the Fixed Proposer JSON Schema, with no Markdown code fence "
            "and no surrounding text. `evidence` items must be strings of the form `canonical.path = numeric_value` "
            "using exact paths from this request's `evidence_values`. `config` must contain exactly the four fields "
            "and must match one entry in `available_candidate_configs`. `memory_refs` may only cite event IDs in "
            "`visible_memory_ids`. Do not add extra fields or IDs."
        )
        return list(base_messages) + [
            {"role": "assistant", "content": repair_info.get("previous_content", "")},
            {"role": "user", "content": repair_text},
        ]
    core = immutable_core_text(repo_root)
    schema = proposer_schema_text(repo_root)
    strategy_md = getattr(agent_version, "prompt_markdown", "")
    system_text = (
        core
        + "\n\n## Current Agent Version mutable strategy sections (advisory; cannot override core rules)\n\n"
        + strategy_md
    )
    user_text = (
        json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        + "\n\n## Fixed Proposer JSON Schema\n\n"
        + schema
        + "\n\nReturn only one JSON object matching the schema above, with no Markdown code fence and no extra text."
    )
    return [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]


def extract_config_lenient(payload: Any) -> ModelConfig | None:
    """Best-effort extraction of the four config fields from an invalid payload (for duplicate classification)."""
    if not isinstance(payload, dict):
        return None
    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        return None
    try:
        ma = cfg.get("moving_avg")
        ind = cfg.get("individual")
        norm = cfg.get("norm_mode")
        hid = cfg.get("residual_mlp_hidden")
        if isinstance(ma, bool) or not isinstance(ma, int) or ma not in VALID_MOVING_AVG:
            return None
        if type(ind) is not bool:
            return None
        if not isinstance(norm, str) or norm not in VALID_NORM_MODES:
            return None
        if isinstance(hid, bool) or not isinstance(hid, int) or hid not in VALID_MLP_HIDDEN:
            return None
        return make_config(ma, ind, norm, hid)
    except Exception:
        return None


def call_proposer(
    provider: Any,
    agent_version: Any,
    context: dict,
    *,
    archive_dir: str | Path,
    budget: Any,
    group: str | None = None,
    candidate_id: str | None = None,
    proposal_index: int | None = None,
    purposes: tuple[str, str] = ("proposer_search", "proposer_repair_search"),
    max_repair_retries: int | None = None,
    max_network_retries: int | None = None,
    repo_root: str | Path = REPO_ROOT,
) -> ProposalCallOutcome:
    shortlist = _shortlist_from_context(context)
    evidence_values = context.get("evidence_values", {})
    visible_ids = set(context.get("visible_memory_ids", []))

    def validator(text: str):
        try:
            parsed = json.loads(text.strip())
        except Exception:
            return None, ["invalid_json"], None, True
        if not isinstance(parsed, dict):
            return None, ["invalid_schema"], None, False
        try:
            validated = validate_proposer_output(
                parsed, shortlist=shortlist, evidence_values=evidence_values, visible_memory_ids=visible_ids
            )
        except ProposalValidationError as exc:
            return None, [exc.code], parsed, False
        return validated, [], parsed, False

    base_messages = build_proposer_messages(agent_version, context, repo_root=repo_root)

    def messages_builder(repair_info: dict | None) -> list[dict]:
        if repair_info is None:
            return base_messages
        return build_proposer_messages(
            agent_version, context, repo_root=repo_root, repair_info=repair_info, base_messages=base_messages
        )

    ledger_ctx = {
        "group": group,
        "candidate_id": candidate_id,
        "proposal_index": proposal_index,
        "agent_version_id": agent_version.agent_version_id,
        "agent_version_hash": agent_version.agent_version_hash,
    }
    res: StructuredCallResult = run_structured_llm_call(
        provider,
        messages_builder=messages_builder,
        validator=validator,
        archive_dir=archive_dir,
        budget=budget,
        max_repair_retries=int(budget.config.llm.max_repair_retries if max_repair_retries is None else max_repair_retries),
        max_network_retries=int(budget.config.llm.max_network_retries if max_network_retries is None else max_network_retries),
        ledger_ctx=ledger_ctx,
        initial_purpose=purposes[0],
        repair_purpose=purposes[1],
    )
    return ProposalCallOutcome(
        status=res.status,
        validated=res.obj if res.status == "success" else None,
        error_codes=list(res.error_codes),
        raw_payload=res.raw_payload,
        output_received=bool(res.output_received),
        physical_calls=res.physical_calls,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        last_outcome=res.last_outcome,
    )
