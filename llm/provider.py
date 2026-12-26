"""The single LLM provider adapter (OpenAI-compatible HTTP) plus a deterministic Fake provider for smoke/tests."""
from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from common.fs import REPO_ROOT, canonical_json


@dataclass
class ChatResponse:
    ok: bool
    kind: str  # ok | timeout | http_error | empty_response
    http_status: int | None
    content: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float
    error_message: str | None = None


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def load_credentials(repo_root: str | Path = REPO_ROOT) -> dict[str, str]:
    """Resolve base_url / api_key / model_id from TS_RSI_* env vars or local untracked LLM.env."""
    repo_root = Path(repo_root)
    env_map = {"TS_RSI_BASE_URL": "base_url", "TS_RSI_API_KEY": "api_key", "TS_RSI_MODEL_ID": "model_id"}
    result: dict[str, str] = {}
    for env_key, name in env_map.items():
        if os.environ.get(env_key):
            result[name] = os.environ[env_key]
    if len(result) < 3:
        for candidate in (repo_root / "LLM.env", repo_root / "docs" / "LLM.env"):
            file_vals = _parse_env_file(candidate)
            mapping = {"BASE_URL": "base_url", "API_KEY": "api_key", "MODEL_ID": "model_id"}
            for fk, name in mapping.items():
                if name not in result and file_vals.get(fk):
                    result[name] = file_vals[fk]
            if len(result) == 3:
                break
    missing = [k for k in ("base_url", "api_key", "model_id") if not result.get(k)]
    if missing:
        raise RuntimeError(f"missing LLM credentials: {missing} (set TS_RSI_* env vars or provide LLM.env)")
    return result


class LLMProvider:
    """OpenAI-compatible /chat/completions adapter. Never logs API keys or full prompts.

    The local endpoint serves a reasoning model whose chain-of-thought tokens count toward `max_tokens`.
    With the frozen `llm.max_output_tokens=1200` budget, default thinking mode can exhaust the entire
    completion budget before producing the JSON answer. We therefore disable template thinking at the
    request level via the server-supported `chat_template_kwargs` so the frozen output budget applies to
    the structured JSON answer only. This adapter setting is identical for every formal LLM call and is
    recorded in the experiment snapshot / final report.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1200,
        timeout_seconds: float = 60.0,
        chat_template_kwargs: dict | None = None,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model_id = model_id
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.chat_template_kwargs = (
            dict(chat_template_kwargs) if chat_template_kwargs is not None else {"enable_thinking": False}
        )

    def chat(self, messages: list[dict]) -> ChatResponse:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        t0 = time.perf_counter()
        status: int | None = None
        raw_text: str | None = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                status = int(getattr(resp, "status", 200))
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            return ChatResponse(
                ok=False,
                kind="http_error",
                http_status=int(exc.code),
                content=None,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                latency_ms=latency,
                error_message=f"HTTP {exc.code} {body}".strip(),
            )
        except (socket.timeout, TimeoutError) as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return ChatResponse(False, "timeout", None, None, None, None, None, latency, f"timeout: {exc}")
        except urllib.error.URLError as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return ChatResponse(False, "timeout", None, None, None, None, None, latency, f"urlerror: {exc.reason}")
        except Exception as exc:  # connection reset etc.
            latency = (time.perf_counter() - t0) * 1000.0
            return ChatResponse(False, "timeout", None, None, None, None, None, latency, f"{type(exc).__name__}: {exc}")

        latency = (time.perf_counter() - t0) * 1000.0
        try:
            data_obj = json.loads(raw_text or "")
        except Exception:
            return ChatResponse(
                False, "empty_response", status, None, None, None, None, latency, "response body is not valid JSON"
            )

        usage = data_obj.get("usage") if isinstance(data_obj, dict) else None
        pt = ct = tt = None
        if isinstance(usage, dict):
            try:
                pt = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
                ct = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None
                tt = int(usage["total_tokens"]) if usage.get("total_tokens") is not None else None
                if tt is None and pt is not None and ct is not None:
                    tt = pt + ct
            except Exception:
                pt = ct = tt = None

        content = None
        message = None
        try:
            choices = data_obj.get("choices") or []
            if choices:
                message = choices[0].get("message")
                if isinstance(message, dict):
                    content = message.get("content")
        except Exception:
            message = None
            content = None
        if not isinstance(message, dict):
            # no choices / no message envelope at all -> no usable content from the provider
            return ChatResponse(
                False, "empty_response", status, None, pt, ct, tt, latency, "response has no message envelope"
            )
        if content is None or not isinstance(content, str):
            content = ""
        if content.strip() == "":
            # HTTP 200 with a valid envelope but empty assistant text (e.g. reasoning consumed max_tokens).
            # Per 03 §4.4 this is an "empty text response" -> invalid_json with output received, which is
            # eligible for the single repair retry instead of repeated transport-level retries.
            return ChatResponse(True, "ok", status, "", pt, ct, tt, latency, None)
        return ChatResponse(True, "ok", status, content, pt, ct, tt, latency, None)


def provider_from_config(config: Any, repo_root: str | Path = REPO_ROOT) -> LLMProvider:
    creds = load_credentials(repo_root)
    llm = config.llm
    enable_thinking = bool(getattr(llm, "enable_thinking", False))
    # Thinking enabled -> send no template override; disabled -> explicitly turn template thinking off.
    chat_template_kwargs = {} if enable_thinking else {"enable_thinking": False}
    return LLMProvider(
        creds["base_url"],
        creds["api_key"],
        creds["model_id"],
        temperature=float(llm.temperature),
        max_output_tokens=int(llm.max_output_tokens),
        timeout_seconds=float(llm.timeout_seconds),
        chat_template_kwargs=chat_template_kwargs,
    )


class FakeProvider:
    """Deterministic fake LLM used only for smoke tests / unit tests (never for formal results)."""

    def __init__(self, responder: Callable[[list[dict]], str] | None = None):
        self.responder = responder
        self.calls = 0

    def chat(self, messages: list[dict]) -> ChatResponse:
        self.calls += 1
        t0 = time.perf_counter()
        if self.responder is not None:
            content = self.responder(messages)
        else:
            content = self._default_responder(messages)
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        pt = max(1, prompt_chars // 4)
        ct = max(1, len(content) // 4)
        latency = (time.perf_counter() - t0) * 1000.0 + 1.0
        return ChatResponse(True, "ok", 200, content, pt, ct, pt + ct, latency, None)

    @staticmethod
    def _extract_context(messages: list[dict]) -> dict:
        for m in reversed(messages):
            if m.get("role") == "user":
                text = str(m.get("content", "")).lstrip()
                try:
                    obj, _ = json.JSONDecoder().raw_decode(text)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
        return {}

    def _default_responder(self, messages: list[dict]) -> str:
        ctx = self._extract_context(messages)
        rtype = ctx.get("request_type", "proposer")
        if rtype == "meta_agent":
            return json.dumps(self._fake_meta_proposal(ctx))
        return json.dumps(self._fake_proposer_response(ctx))

    @staticmethod
    def _fake_proposer_response(ctx: dict) -> dict:
        cands = ctx.get("available_candidate_configs", [])
        if not cands:
            return {"hypothesis": "x", "evidence": [], "config": {}, "expected_effect": "x", "risk": "x", "memory_refs": []}
        # Deterministic rotation driven by shortlist + split + proposal index when available
        key = canonical_json(
            {
                "ids": [c["config_id"] for c in cands],
                "split": ctx.get("split"),
                "mse": ctx.get("best_diagnostics", {}).get("mse"),
                "pidx": ctx.get("proposal_index", 0),
            }
        )
        import hashlib

        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        pick = cands[int(digest[:8], 16) % len(cands)]
        evidence_values = ctx.get("evidence_values", {})
        evidence = []
        if "best.search_mse" in evidence_values:
            evidence.append(f"best.search_mse = {float(evidence_values['best.search_mse']):.4f}")
        memory_refs = []
        visible = ctx.get("visible_memory_ids", [])
        if visible:
            memory_refs.append(visible[0])
        return {
            "hypothesis": f"Config {pick['config_id']} may reduce aggregated search error based on the visible diagnostics.",
            "evidence": evidence,
            "config": {
                "moving_avg": pick["moving_avg"],
                "individual": pick["individual"],
                "norm_mode": pick["norm_mode"],
                "residual_mlp_hidden": pick["residual_mlp_hidden"],
            },
            "expected_effect": "Lower search MSE without exceeding the MAE regression limit.",
            "risk": "The candidate may be rejected at screening or promotion.",
            "memory_refs": memory_refs,
        }

    @staticmethod
    def _fake_meta_proposal(ctx: dict) -> dict:
        parent = ctx.get("parent_version", {})
        policy = json.loads(canonical_json(parent.get("strategy_policy", {})))
        if "candidate_pool" in policy:
            er = float(policy["candidate_pool"].get("exploration_ratio", 0.5))
            policy["candidate_pool"]["exploration_ratio"] = min(1.0, round(er + 0.1, 4))
        visible = ctx.get("visible_evidence_ids", [])
        evidence_refs = [visible[0]] if visible else []
        return {
            "change_summary": "Increase exploration ratio slightly and emphasize long-horizon diagnostics.",
            "hypothesis": "A modestly more exploratory shortlist plus long-horizon emphasis may improve candidate selection.",
            "problem_types": ["long_horizon_error_high"],
            "prompt_sections": {
                "diagnosis_guidance": "Compare the current best and last valid candidate, emphasizing long-horizon diagnostics and calibration.",
                "memory_guidance": "Use visible successful and failed events as evidence and cite relevant visible event IDs in memory_refs.",
                "exploration_guidance": "Choose one configuration from available_candidate_configs, preferring a distinct structural hypothesis when options are diverse.",
            },
            "strategy_policy": policy,
            "expected_benefit": "Slightly better final best Search MSE through more diverse shortlists.",
            "risk": "Exploration may add variance across episodes.",
            "evidence_refs": evidence_refs,
        }
