"""Shared filesystem, hashing, canonical JSON and environment helpers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_seed(payload: dict) -> int:
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)  # uint64


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def atomic_write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False) + "\n")


def append_jsonl(path: str | os.PathLike, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def update_snapshot(archive_dir: str | os.PathLike, updates: dict) -> dict:
    """Merge top-level keys into archive/experiment_snapshot.json."""
    path = Path(archive_dir) / "experiment_snapshot.json"
    snap = read_json(path, default={}) or {}
    snap.update(updates)
    atomic_write_json(path, snap)
    return snap


def git_info(repo_root: str | os.PathLike = REPO_ROOT) -> dict:
    def _run(args: list[str]) -> str | None:
        try:
            out = subprocess.run(
                args, cwd=str(repo_root), capture_output=True, text=True, timeout=10, check=False
            )
            if out.returncode == 0:
                return out.stdout.strip()
        except Exception:
            return None
        return None

    commit = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "working_tree_dirty": bool(status) if status is not None else None,
        "dirty_files": len(status.splitlines()) if status else 0,
    }


def package_versions() -> dict:
    import importlib.metadata as md

    wanted = ["torch", "numpy", "pandas", "PyYAML", "scikit-learn", "jsonschema", "pytest"]
    out = {}
    for name in wanted:
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = None
    return out


def env_info(conda_env: str = "ts-rsi") -> dict:
    import importlib.metadata as md

    info: dict[str, Any] = {
        "conda_env": conda_env,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": package_versions(),
    }
    try:
        info["pip_freeze"] = sorted(
            f"{d.metadata['Name']}=={d.version}"
            for d in md.distributions()
            if d.metadata and d.metadata.get("Name")
        )
    except Exception:
        info["pip_freeze"] = []
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version()
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            info["device_count"] = torch.cuda.device_count()
        else:
            info["device_name"] = "cpu"
    except Exception as exc:  # pragma: no cover
        info["torch_import_error"] = repr(exc)
    return info


def code_fingerprint(repo_root: str | os.PathLike = REPO_ROOT) -> dict:
    """SHA-256 of all tracked-ish source files (py/yaml/md/json/Makefile) for snapshot traceability."""
    root = Path(repo_root)
    files: dict[str, str] = {}
    skip_dirs = {".git", "archive", "data_private", "__pycache__", ".pytest_cache", ".smoke", "agent_versions", "reports", "docs"}
    for sub in ["common", "evaluator", "pipeline", "loop", "meta_rsi", "llm", "scripts", "tests", "configs", "prompts", "schemas", "templates"]:
        base = root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not any(part in skip_dirs for part in p.parts):
                files[p.relative_to(root).as_posix()] = sha256_file(p)
    for name in ["Makefile", "requirements.txt", "README.md"]:
        p = root / name
        if p.exists():
            files[name] = sha256_file(p)
    return files
