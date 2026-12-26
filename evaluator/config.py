"""Experiment configuration loading (configs/experiment.yaml is the single source of truth)."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


class ExperimentConfig(SimpleNamespace):
    """Attribute-accessible configuration with the raw dict kept as `.raw`."""

    raw: dict
    path: str

    def to_dict(self) -> dict:
        return copy.deepcopy(self.raw)


REQUIRED_TOP_LEVEL = [
    "schema_version",
    "task",
    "splits",
    "horizon_groups",
    "scaler",
    "simple_baselines",
    "evaluation",
    "lr_calibration",
    "training",
    "determinism",
    "model_space",
    "pools",
    "selector",
    "search",
    "meta_rsi",
    "llm",
    "budget",
    "paths",
]


def _to_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a mapping")
    missing = [k for k in REQUIRED_TOP_LEVEL if k not in raw]
    if missing:
        raise ValueError(f"experiment config missing top-level keys: {missing}")
    ns = _to_namespace(raw)
    cfg = ExperimentConfig(**ns.__dict__)
    cfg.raw = raw
    cfg.path = str(path)
    return cfg


def default_config_path() -> Path:
    from common.fs import REPO_ROOT

    return REPO_ROOT / "configs" / "experiment.yaml"


def load_default_config() -> ExperimentConfig:
    return load_experiment_config(default_config_path())
