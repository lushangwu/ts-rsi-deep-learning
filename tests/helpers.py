"""Shared test helpers: synthetic metrics, fake trainer/evaluator/LLM, config cloning."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from evaluator.metrics import HORIZON_ORDER, VARIABLE_NAMES, RunMetrics
from pipeline.train import TrainedCheckpoint


def make_metrics(
    mse: float,
    mae: float | None = None,
    *,
    horizon_factors: dict | None = None,
    variable_factors: dict | None = None,
    mae_ratio: float = 0.8,
) -> RunMetrics:
    mae = float(mse * mae_ratio if mae is None else mae)
    hf = horizon_factors or {"h01_24": 0.9, "h25_48": 1.0, "h49_72": 1.05, "h73_96": 1.1}
    vf = variable_factors or {v: 0.95 + 0.02 * i for i, v in enumerate(VARIABLE_NAMES)}
    return RunMetrics(
        mse=float(mse),
        mae=float(mae),
        horizon_groups={g: {"mse": float(mse * hf[g]), "mae": float(mae * hf[g])} for g in HORIZON_ORDER},
        variables={v: {"mse": float(mse * vf[v]), "mae": float(mae * vf[v])} for v in VARIABLE_NAMES},
        forecast_distribution={
            "pred_mean": 0.0,
            "pred_std": 1.0,
            "target_mean": 0.0,
            "target_std": 1.0,
            "std_ratio": 1.0,
            "mean_bias": 0.0,
            "residual_std": float(np.sqrt(max(mse, 0.0))),
        },
    )


def clone_cfg(cfg, **dotted_overrides):
    new = copy.deepcopy(cfg)
    for dotted, val in dotted_overrides.items():
        parts = dotted.split(".")
        obj = new
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], val)
    return new


class FakeTrainer:
    def __init__(self, fail_on=None):
        self.fits = 0
        self.fail_on = fail_on
        self.trained = []
        self.n_params = 12000

    def train(self, config, seed, lr, artifacts, *, archive_dir):
        if self.fail_on is not None:
            exc = self.fail_on(config, seed)
            if exc is not None:
                raise exc
        self.fits += 1
        self.trained.append((config.config_id, seed))
        ckpt_dir = Path(archive_dir) / "fake_checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{config.config_id}__seed{seed}__{config.config_hash[:8]}.json"
        path.write_text(json.dumps({"config_id": config.config_id, "config_hash": config.config_hash, "seed": seed}), encoding="utf-8")
        return TrainedCheckpoint(
            config_id=config.config_id,
            config_hash=config.config_hash,
            config=config,
            seed=int(seed),
            lr=float(lr),
            checkpoint_path=str(path),
            wall_seconds=0.01,
            n_params=self.n_params,
            device="cpu",
            epoch_seconds=[0.001],
            peak_gpu_memory_mb=0.0,
        )


class FakeEvaluator:
    def __init__(self, metrics_fn, fail_on=None):
        self.metrics_fn = metrics_fn
        self.fail_on = fail_on
        self.calls = []

    def evaluate_checkpoint_with_predictions(self, checkpoint, split):
        self.calls.append((checkpoint.config_id, checkpoint.seed, split))
        if self.fail_on is not None:
            exc = self.fail_on(checkpoint, split)
            if exc is not None:
                raise exc
        m = self.metrics_fn(checkpoint.config_id, checkpoint.seed, split)
        return m, np.zeros((1, 96, 7)), {"eval_seconds": 0.001, "n_params": int(checkpoint.n_params)}

    def check_predict_one(self, checkpoint, split="train"):
        return None


def default_synth_metrics(config_id: str, seed: int, split: str) -> RunMetrics:
    digest = hashlib.sha256(config_id.encode("utf-8")).hexdigest()
    quality = int(digest[:8], 16) % 1000 / 1000.0 * 0.03
    offset = {"search": 0.0, "meta_validation": 0.35, "meta_audit": 0.38}.get(split, 0.0)
    return make_metrics(0.70 - quality + offset + 0.0001 * seed)


def metrics_lookup(overrides: dict[tuple[str, int, str], float]):
    """Build metrics_fn from {(config_id, seed, split): mse} with deterministic fallback."""

    def fn(config_id, seed, split):
        if (config_id, seed, split) in overrides:
            return make_metrics(overrides[(config_id, seed, split)])
        return default_synth_metrics(config_id, seed, split)

    return fn


class ScriptedProvider:
    """Provider returning scripted responses / failures per call (thread-unsafe, single use)."""

    def __init__(self, script):
        # script items: str <content> | Exception instance | dict(kind=..., status=...) | callable(messages)
        self.script = list(script)
        self.calls = []
        self.messages_log = []

    def chat(self, messages):
        from llm.provider import ChatResponse

        self.calls.append(1)
        self.messages_log.append(messages)
        if not self.script:
            raise RuntimeError("ScriptedProvider exhausted")
        item = self.script.pop(0)
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return ChatResponse(True, "ok", 200, item, 10, 5, 15, 1.0, None)
        kind = item.get("kind", "timeout")
        return ChatResponse(
            False,
            kind,
            item.get("status"),
            None,
            None,
            None,
            None,
            1.0,
            "scripted failure",
        )
