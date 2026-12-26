"""Pytest fixtures: frozen config, once-per-session data artifacts and config pools."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from evaluator.config import load_experiment_config
from evaluator.data import validate_data_and_build_windows
from loop.config_space import build_config_pools


@pytest.fixture(scope="session")
def cfg():
    return load_experiment_config(ROOT / "configs" / "experiment.yaml")


@pytest.fixture(scope="session")
def artifacts(cfg):
    return validate_data_and_build_windows(cfg, repo_root=ROOT, write_snapshot=False)


@pytest.fixture(scope="session")
def pools(cfg):
    return build_config_pools(cfg)
