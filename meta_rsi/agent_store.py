"""Immutable Agent Version store, hash computation and atomic active pointer (04 §2-§4)."""
from __future__ import annotations

import json
import os
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.fs import REPO_ROOT, atomic_write_json, atomic_write_text, canonical_json, read_json, sha256_text, utc_now_iso
from loop.events import EventLogger
from loop.policy import PolicyValidationError, StrategyPolicy, parse_policy_yaml, policy_to_dict, policy_to_yaml, validate_policy_dict

SECTION_KEYS = ["diagnosis_guidance", "memory_guidance", "exploration_guidance"]
SECTION_MARKERS = {
    "diagnosis_guidance": "DIAGNOSIS_GUIDANCE",
    "memory_guidance": "MEMORY_GUIDANCE",
    "exploration_guidance": "EXPLORATION_GUIDANCE",
}
MAX_SECTION_CHARS = 1500
MAX_TOTAL_CHARS = 4000
AGENT_V0000_ID = "agent_v0000"


class AgentVersionError(ValueError):
    """Raised when an Agent Version directory is malformed or its hash cannot be verified."""


@dataclass
class AgentVersion:
    agent_version_id: str
    parent_version_id: str | None
    schema_version: int
    policy_schema_version: int
    prompt_sections: dict[str, str]
    strategy_policy: StrategyPolicy
    agent_version_hash: str
    directory: str = ""
    prompt_markdown: str = ""
    manifest: dict = field(default_factory=dict)


def render_proposer_strategy_md(sections: dict[str, str]) -> str:
    blocks = []
    for key in SECTION_KEYS:
        marker = SECTION_MARKERS[key]
        content = str(sections[key]).strip()
        blocks.append(
            f"<!-- MUTABLE_SECTION:{marker}:BEGIN -->\n{content}\n<!-- MUTABLE_SECTION:{marker}:END -->"
        )
    return "\n\n".join(blocks) + "\n"


def parse_proposer_strategy_md(text: str) -> dict[str, str]:
    if text.count("<!-- MUTABLE_SECTION:") != 6:
        raise AgentVersionError("proposer_strategy.md must contain exactly three marker blocks")
    sections: dict[str, str] = {}
    last_begin = -1
    for key in SECTION_KEYS:
        marker = SECTION_MARKERS[key]
        begin_marker = f"<!-- MUTABLE_SECTION:{marker}:BEGIN -->"
        end_marker = f"<!-- MUTABLE_SECTION:{marker}:END -->"
        if text.count(begin_marker) != 1 or text.count(end_marker) != 1:
            raise AgentVersionError(f"section {key} markers must appear exactly once")
        b = text.index(begin_marker)
        e = text.index(end_marker)
        if e <= b:
            raise AgentVersionError(f"section {key} END marker before BEGIN")
        if b < last_begin:
            raise AgentVersionError("mutable sections out of fixed order")
        last_begin = b
        sections[key] = text[b + len(begin_marker) : e].strip()
    return sections


def validate_prompt_sections(sections: dict[str, str]) -> list[str]:
    """Length / marker / fence checks for the three mutable sections (04 §2)."""
    errors: list[str] = []
    if not isinstance(sections, dict) or set(sections.keys()) != set(SECTION_KEYS):
        return ["invalid_prompt_sections_keys"]
    total = 0
    for key in SECTION_KEYS:
        val = sections.get(key)
        if not isinstance(val, str) or val.strip() == "":
            errors.append(f"empty_prompt_section:{key}")
            continue
        s = val.strip()
        if len(s) > MAX_SECTION_CHARS:
            errors.append(f"prompt_section_too_long:{key}")
        if "MUTABLE_SECTION" in s or "<!--" in s:
            errors.append(f"forbidden_marker:{key}")
        if "```" in s:
            errors.append(f"code_fence:{key}")
        total += len(s)
    if total > MAX_TOTAL_CHARS:
        errors.append("prompt_total_too_long")
    return errors


def compute_agent_version_hash(prompt_sections: dict[str, str], policy: StrategyPolicy) -> str:
    payload = {
        "schema_version": 1,
        "policy_schema_version": 2,
        "prompt_sections": {k: str(prompt_sections[k]).strip() for k in SECTION_KEYS},
        "strategy_policy": policy_to_dict(policy),
    }
    return sha256_text(canonical_json(payload))


def _default_versions_dir() -> Path:
    return REPO_ROOT / "agent_versions"


def _default_archive_dir() -> Path:
    return REPO_ROOT / "archive"


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD)
    except OSError:
        pass


def _make_dir_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IEXEC)
    except OSError:
        pass


def load_agent_version(
    version_id: str,
    *,
    versions_dir: str | Path | None = None,
    config: Any = None,
) -> AgentVersion:
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    d = vdir / version_id
    if not d.is_dir():
        raise AgentVersionError(f"agent version directory not found: {d}")
    strategy_path = d / "proposer_strategy.md"
    policy_path = d / "strategy.yaml"
    manifest_path = d / "manifest.json"
    for p in (strategy_path, policy_path, manifest_path):
        if not p.is_file():
            raise AgentVersionError(f"missing agent version file: {p.name}")
    prompt_text = strategy_path.read_text(encoding="utf-8")
    sections = parse_proposer_strategy_md(prompt_text)
    sec_errors = validate_prompt_sections(sections)
    if sec_errors:
        raise AgentVersionError(f"invalid prompt sections: {sec_errors}")
    expected_policy_schema = int(config.meta_rsi.policy_schema_version) if config is not None else 2
    try:
        policy = parse_policy_yaml(policy_path.read_text(encoding="utf-8"), expected_schema_version=expected_policy_schema)
    except PolicyValidationError as exc:
        raise AgentVersionError(f"invalid strategy policy: {exc}") from exc
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise AgentVersionError("manifest.json is missing or invalid")
    if manifest.get("agent_version_id") != version_id:
        raise AgentVersionError("manifest agent_version_id mismatch")
    if manifest.get("schema_version") != 1 or manifest.get("policy_schema_version") != 2:
        raise AgentVersionError("manifest schema_version/policy_schema_version mismatch")
    recomputed = compute_agent_version_hash(sections, policy)
    if manifest.get("agent_version_hash") != recomputed:
        raise AgentVersionError("agent_version_hash mismatch (manifest vs recomputed)")
    return AgentVersion(
        agent_version_id=version_id,
        parent_version_id=manifest.get("parent_version_id"),
        schema_version=1,
        policy_schema_version=2,
        prompt_sections=sections,
        strategy_policy=policy,
        agent_version_hash=recomputed,
        directory=str(d),
        prompt_markdown=prompt_text,
        manifest=manifest,
    )


def _write_version_dir(
    vdir: Path,
    version_id: str,
    parent_version_id: str | None,
    sections: dict[str, str],
    policy: StrategyPolicy,
    manifest_extra: dict,
) -> AgentVersion:
    vdir.mkdir(parents=True, exist_ok=True)
    final_dir = vdir / version_id
    if final_dir.exists():
        raise AgentVersionError(f"agent version already exists (immutable): {version_id}")
    sec_errors = validate_prompt_sections(sections)
    if sec_errors:
        raise AgentVersionError(f"invalid prompt sections: {sec_errors}")
    # re-validate policy strictly
    validate_policy_dict(policy_to_dict(policy), expected_schema_version=2)
    md_text = render_proposer_strategy_md(sections)
    yaml_text = policy_to_yaml(policy)
    agent_hash = compute_agent_version_hash(sections, policy)
    manifest = {
        "agent_version_id": version_id,
        "parent_version_id": parent_version_id,
        "schema_version": 1,
        "policy_schema_version": 2,
        "created_at": manifest_extra.get("created_at") or utc_now_iso(),
        "created_by": manifest_extra.get("created_by", "meta_agent"),
        "change_summary": manifest_extra.get("change_summary", ""),
        "hypothesis": manifest_extra.get("hypothesis", ""),
        "agent_version_hash": agent_hash,
    }
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{version_id}_", dir=str(vdir)))
    try:
        (tmp_dir / "proposer_strategy.md").write_text(md_text, encoding="utf-8", newline="\n")
        (tmp_dir / "strategy.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        for name in ("proposer_strategy.md", "strategy.yaml", "manifest.json"):
            _set_readonly(tmp_dir / name)
        os.replace(tmp_dir, final_dir)
        _make_dir_readonly(final_dir)
    finally:
        if tmp_dir.exists():
            # cleanup temp dir if replace failed
            for p in tmp_dir.iterdir():
                try:
                    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
                    p.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
    return AgentVersion(
        agent_version_id=version_id,
        parent_version_id=parent_version_id,
        schema_version=1,
        policy_schema_version=2,
        prompt_sections={k: str(sections[k]).strip() for k in SECTION_KEYS},
        strategy_policy=policy,
        agent_version_hash=agent_hash,
        directory=str(final_dir),
        prompt_markdown=md_text,
        manifest=manifest,
    )


def create_agent_version(
    parent: AgentVersion,
    proposal: Any,
    version_id: str,
    *,
    versions_dir: str | Path | None = None,
    config: Any = None,
    created_at: str | None = None,
    change_summary: str | None = None,
    hypothesis: str | None = None,
) -> AgentVersion:
    """Write a new immutable child version directory atomically; does not touch active_agent.json."""
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    sections = dict(proposal.prompt_sections)
    policy = proposal.strategy_policy
    if config is not None:
        validate_policy_dict(policy_to_dict(policy), expected_schema_version=int(config.meta_rsi.policy_schema_version))
    extra = {
        "created_by": "meta_agent",
        "created_at": created_at,
        "change_summary": change_summary if change_summary is not None else proposal.change_summary,
        "hypothesis": hypothesis if hypothesis is not None else proposal.hypothesis,
    }
    return _write_version_dir(vdir, version_id, parent.agent_version_id, sections, policy, extra)


def ensure_agent_v0000(
    *,
    repo_root: str | Path = REPO_ROOT,
    versions_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    config: Any = None,
) -> AgentVersion:
    """Create the initial human-template agent_v0000 if absent, and ensure the active pointer exists."""
    repo_root = Path(repo_root)
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    adir = Path(archive_dir) if archive_dir is not None else _default_archive_dir()
    vdir.mkdir(parents=True, exist_ok=True)
    adir.mkdir(parents=True, exist_ok=True)
    target = vdir / AGENT_V0000_ID
    if not target.exists():
        md_text = (repo_root / "prompts" / "initial_proposer_strategy.md").read_text(encoding="utf-8")
        yaml_text = (repo_root / "templates" / "initial_strategy.yaml").read_text(encoding="utf-8")
        sections = parse_proposer_strategy_md(md_text)
        policy = parse_policy_yaml(yaml_text, expected_schema_version=2)
        _write_version_dir(
            vdir,
            AGENT_V0000_ID,
            None,
            sections,
            policy,
            {
                "created_by": "human_template",
                "created_at": "2026-12-18T00:00:00Z",
                "change_summary": "Initial template proposer strategy with default Strategy Policy v2.",
                "hypothesis": "Default diagnosis/memory/exploration guidance and diverse shortlist policy.",
            },
        )
    version = load_agent_version(AGENT_V0000_ID, versions_dir=vdir, config=config)
    pointer_path = vdir / "active_agent.json"
    if not pointer_path.exists():
        _write_active_pointer(vdir, version)
    return version


def _write_active_pointer(vdir: Path, version: AgentVersion) -> None:
    atomic_write_json(
        vdir / "active_agent.json",
        {"agent_version_id": version.agent_version_id, "agent_version_hash": version.agent_version_hash},
    )


def read_active_pointer(*, versions_dir: str | Path | None = None) -> dict:
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    pointer = read_json(vdir / "active_agent.json")
    if not isinstance(pointer, dict) or "agent_version_id" not in pointer or "agent_version_hash" not in pointer:
        raise AgentVersionError("active_agent.json missing or invalid")
    return pointer


def get_active_agent(
    *,
    versions_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    config: Any = None,
) -> AgentVersion:
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    pointer = read_active_pointer(versions_dir=vdir)
    version = load_agent_version(pointer["agent_version_id"], versions_dir=vdir, config=config)
    if pointer["agent_version_hash"] != version.agent_version_hash:
        raise AgentVersionError("active pointer hash does not match loaded agent version")
    return version


def activate_agent(
    version_id: str,
    *,
    versions_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    config: Any = None,
) -> AgentVersion:
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    adir = Path(archive_dir) if archive_dir is not None else _default_archive_dir()
    version = load_agent_version(version_id, versions_dir=vdir, config=config)
    prev_id = None
    try:
        prev_id = read_active_pointer(versions_dir=vdir).get("agent_version_id")
    except AgentVersionError:
        pass
    _write_active_pointer(vdir, version)
    EventLogger(adir).agent_event(
        event_type="agent_activated",
        agent_version_id=version.agent_version_id,
        parent_version_id=version.parent_version_id,
        agent_version_hash=version.agent_version_hash,
        result="activated",
        extra={"previous_agent_version_id": prev_id},
    )
    return version


def rollback_active_agent(
    *,
    versions_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    config: Any = None,
) -> AgentVersion:
    vdir = Path(versions_dir) if versions_dir is not None else _default_versions_dir()
    adir = Path(archive_dir) if archive_dir is not None else _default_archive_dir()
    current = get_active_agent(versions_dir=vdir, config=config)
    if not current.parent_version_id:
        raise AgentVersionError("current active agent has no parent to roll back to")
    parent = load_agent_version(current.parent_version_id, versions_dir=vdir, config=config)
    _write_active_pointer(vdir, parent)
    EventLogger(adir).agent_event(
        event_type="agent_rolled_back",
        agent_version_id=parent.agent_version_id,
        parent_version_id=parent.parent_version_id,
        agent_version_hash=parent.agent_version_hash,
        result="rolled_back",
        extra={"from_agent_version_id": current.agent_version_id},
    )
    return parent
