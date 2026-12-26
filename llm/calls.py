"""Shared structured LLM call engine: network retries, single repair retry, physical-call ledger (03 §4.4, §7.3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from common.fs import append_jsonl, read_jsonl, utc_now_iso
from llm.provider import ChatResponse

PROVIDER_KIND_TO_OUTCOME = {
    "timeout": "provider_timeout",
    "http_error": "provider_http_error",
    "empty_response": "provider_empty_response",
}
PROVIDER_KIND_TO_CATEGORY = {
    "timeout": "timeout",
    "http_error": "http_error",
    "empty_response": "empty_response",
}


@dataclass
class StructuredCallResult:
    status: str  # success | invalid | transport_failure | budget_exhausted
    obj: Any | None
    error_codes: list[str] = field(default_factory=list)
    raw_payload: dict | None = None
    output_received: bool = False
    physical_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    last_outcome: str | None = None
    ledger_lines: list[dict] = field(default_factory=list)


def llm_ledger_path(archive_dir: str | Path) -> Path:
    return Path(archive_dir) / "llm_calls.jsonl"


def count_llm_calls(archive_dir: str | Path) -> int:
    return len(read_jsonl(llm_ledger_path(archive_dir)))


def append_llm_call(archive_dir: str | Path, record: dict) -> dict:
    path = llm_ledger_path(archive_dir)
    seq = count_llm_calls(archive_dir) + 1
    full = {"call_id": f"llm_{seq:04d}", **record}
    append_jsonl(path, full)
    return full


def _is_retryable_http(status: int | None) -> bool:
    if status is None:
        return True
    return status in (408, 409, 425, 429) or status >= 500


def run_structured_llm_call(
    provider: Any,
    *,
    messages_builder: Callable[[dict | None], list[dict]],
    validator: Callable[[str], tuple[Any | None, list[str], dict | None, bool]],
    archive_dir: str | Path,
    budget: Any,
    max_repair_retries: int,
    max_network_retries: int,
    ledger_ctx: dict,
    initial_purpose: str,
    repair_purpose: str,
) -> StructuredCallResult:
    """Execute one logical structured call with network retries and at most one repair retry.

    Every physical HTTP request appends exactly one line to archive/llm_calls.jsonl.
    validator(text) -> (obj, error_codes, raw_payload, is_json_error)
    """
    result = StructuredCallResult(status="invalid", obj=None)
    repair_info: dict | None = None
    last_error_codes: list[str] = []
    last_payload: dict | None = None
    last_outcome: str | None = None

    for logical_round in range(int(max_repair_retries) + 1):
        base_phase = "initial" if logical_round == 0 else "repair"
        purpose = initial_purpose if logical_round == 0 else repair_purpose
        messages = messages_builder(repair_info if logical_round > 0 else None)
        retry_round = False
        for attempt in range(1, int(max_network_retries) + 2):
            if not budget.can_call_llm():
                result.status = "budget_exhausted"
                result.output_received = False
                result.error_codes = ["budget_exhausted"]
                result.last_outcome = "budget_exhausted"
                return result
            resp: ChatResponse = provider.chat(messages)
            result.physical_calls += 1
            result.latency_ms += float(resp.latency_ms or 0.0)
            for attr in ("prompt_tokens", "completion_tokens", "total_tokens"):
                val = getattr(resp, attr)
                if val is not None:
                    setattr(result, attr, getattr(result, attr) + int(val))
            phase = base_phase if attempt == 1 else "network_retry"

            if resp.ok:
                obj, errors, payload, is_json_error = validator(resp.content or "")
                if not errors:
                    outcome = "success"
                    err_cat = None
                else:
                    outcome = "invalid_json" if is_json_error else "invalid_schema"
                    err_cat = outcome
                line = _log_call(
                    archive_dir,
                    ledger_ctx,
                    purpose=purpose,
                    phase=phase,
                    physical_attempt=attempt,
                    outcome=outcome,
                    error_category=err_cat,
                    http_status=resp.http_status,
                    response=resp,
                )
                result.ledger_lines.append(line)
                last_outcome = outcome
                if not errors:
                    result.status = "success"
                    result.obj = obj
                    result.error_codes = []
                    result.raw_payload = payload
                    result.output_received = True
                    result.last_outcome = outcome
                    return result
                last_error_codes = errors
                last_payload = payload
                repair_info = {"error_codes": list(errors), "previous_content": resp.content or ""}
                break  # proceed to repair round (if available)

            outcome = PROVIDER_KIND_TO_OUTCOME.get(resp.kind, "provider_http_error")
            err_cat = PROVIDER_KIND_TO_CATEGORY.get(resp.kind, "http_error")
            line = _log_call(
                archive_dir,
                ledger_ctx,
                purpose=purpose,
                phase=phase,
                physical_attempt=attempt,
                outcome=outcome,
                error_category=err_cat,
                http_status=resp.http_status,
                response=resp,
            )
            result.ledger_lines.append(line)
            last_outcome = outcome
            retryable = resp.kind != "http_error" or _is_retryable_http(resp.http_status)
            if attempt <= int(max_network_retries) and retryable:
                continue
            # transport failure after network retries: does not count as received output
            result.status = "transport_failure"
            result.output_received = False
            result.error_codes = [outcome]
            result.raw_payload = last_payload
            result.last_outcome = last_outcome
            result.transport_reason = outcome  # type: ignore[attr-defined]
            return result
        else:  # pragma: no cover
            retry_round = True
        if retry_round:  # pragma: no cover
            continue

    # All repair rounds exhausted with invalid outputs
    result.status = "invalid"
    result.obj = None
    result.error_codes = last_error_codes
    result.raw_payload = last_payload
    result.output_received = True
    result.last_outcome = last_outcome
    return result


def _log_call(
    archive_dir: str | Path,
    ledger_ctx: dict,
    *,
    purpose: str,
    phase: str,
    physical_attempt: int,
    outcome: str,
    error_category: str | None,
    http_status: int | None,
    response: ChatResponse | None,
) -> dict:
    record = {
        "purpose": purpose,
        "group": ledger_ctx.get("group"),
        "candidate_id": ledger_ctx.get("candidate_id"),
        "proposal_index": ledger_ctx.get("proposal_index"),
        "agent_version_id": ledger_ctx.get("agent_version_id"),
        "agent_version_hash": ledger_ctx.get("agent_version_hash"),
        "phase": phase,
        "physical_attempt": int(physical_attempt),
        "outcome": outcome,
        "error_category": error_category,
        "http_status": http_status,
        "prompt_tokens": None if response is None else response.prompt_tokens,
        "completion_tokens": None if response is None else response.completion_tokens,
        "total_tokens": None if response is None else response.total_tokens,
        "latency_ms": None if response is None else float(response.latency_ms),
        "timestamp": utc_now_iso(),
    }
    return append_llm_call(archive_dir, record)
