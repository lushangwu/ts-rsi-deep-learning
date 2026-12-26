"""Shared script helpers (path setup, config loading, common paths)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluator.config import ExperimentConfig, load_default_config  # noqa: E402

FROZEN_FILES = [
    "prompts/immutable_core.md",
    "prompts/meta_core.md",
    "schemas/proposer_response.schema.json",
    "schemas/strategy_policy.schema.json",
    "prompts/initial_proposer_strategy.md",
    "templates/initial_strategy.yaml",
]


def load_cfg() -> ExperimentConfig:
    return load_default_config()


def archive_dir(cfg: ExperimentConfig) -> Path:
    p = Path(cfg.paths.archive)
    return p if p.is_absolute() else ROOT / p


def frozen_file_hashes() -> dict[str, str]:
    from common.fs import sha256_file

    out = {}
    for rel in FROZEN_FILES:
        p = ROOT / rel
        out[rel] = sha256_file(p) if p.exists() else None
    return out
