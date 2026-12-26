"""Real LLM provider smoke (Gate R2). Recorded as auxiliary call, outside the formal LLM budget."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import append_jsonl, utc_now_iso
from llm.provider import provider_from_config
from scripts._common import load_cfg


def main() -> int:
    cfg = load_cfg()
    provider = provider_from_config(cfg, ROOT)
    messages = [
        {"role": "system", "content": "You are a smoke test. Reply only with one JSON object."},
        {"role": "user", "content": 'Reply only with the JSON object {"ok": true}'},
    ]
    resp = provider.chat(messages)
    rec = {
        "auxiliary": True,
        "purpose": "provider_smoke",
        "model_id": provider.model_id,
        "base_url": provider.base_url,
        "ok": resp.ok,
        "kind": resp.kind,
        "http_status": resp.http_status,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "latency_ms": resp.latency_ms,
        "error_message": resp.error_message,
        "content_preview": (resp.content or "")[:200],
        "timestamp": utc_now_iso(),
    }
    append_jsonl(ROOT / cfg.paths.archive / "auxiliary_llm_calls.jsonl", rec)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    if not resp.ok:
        print("LLM SMOKE FAILED")
        return 1
    print("LLM SMOKE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
