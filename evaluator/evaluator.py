"""Model checkpoint evaluation on a split in the global Train StandardScaler space."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from evaluator.data import DatasetArtifacts, dataset_arrays, load_formal_artifacts
from evaluator.metrics import HORIZON_GROUPS, RunMetrics, compute_run_metrics


class Evaluator:
    """Trusted evaluation service bound to frozen data artifacts."""

    def __init__(self, artifacts: DatasetArtifacts):
        self.artifacts = artifacts
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def split_arrays(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        if split not in self._cache:
            self._cache[split] = dataset_arrays(self.artifacts, split)
        return self._cache[split]

    def evaluate_arrays(self, pred: np.ndarray, target: np.ndarray) -> RunMetrics:
        return compute_run_metrics(pred, target, self.artifacts.variable_names)

    def evaluate_checkpoint(self, checkpoint: Any, split: str, device: str | None = None) -> RunMetrics:
        metrics, _, _ = self.evaluate_checkpoint_with_predictions(checkpoint, split, device=device)
        return metrics

    def evaluate_checkpoint_with_predictions(
        self, checkpoint: Any, split: str, device: str | None = None
    ) -> tuple[RunMetrics, np.ndarray, dict]:
        # Local imports avoid a circular import at module load time
        from pipeline.train import load_model_from_checkpoint, predict_array

        t0 = time.perf_counter()
        X, Y = self.split_arrays(split)
        model, meta = load_model_from_checkpoint(
            checkpoint.checkpoint_path,
            device=device,
            expected_hash=checkpoint.config_hash,
            expected_seed=checkpoint.seed,
        )
        pred = predict_array(model, X, device=device)
        eval_seconds = time.perf_counter() - t0
        metrics = compute_run_metrics(pred, Y, self.artifacts.variable_names)
        info = {
            "eval_seconds": eval_seconds,
            "n_params": int(meta.get("n_params", 0)),
            "n_samples": int(len(X)),
            "checkpoint_metadata": meta,
        }
        return metrics, pred, info

    def check_predict_one(self, checkpoint: Any, split: str = "train") -> None:
        """Verify predict_one interface consistency and finite output for a checkpoint."""
        from pipeline.train import load_model_from_checkpoint, predict_array, predict_one

        X, _ = self.split_arrays(split)
        sample = X[0]
        model, _meta = load_model_from_checkpoint(
            checkpoint.checkpoint_path, expected_hash=checkpoint.config_hash, expected_seed=checkpoint.seed
        )
        out = predict_one(model, sample)
        if out.shape != (96, 7):
            raise ValueError(f"predict_one shape mismatch: {out.shape}")
        if not np.all(np.isfinite(out)):
            from evaluator.metrics import NonFiniteOutputError

            raise NonFiniteOutputError("predict_one output non-finite")
        batch = predict_array(model, X[:1])
        if not np.allclose(out, batch[0], rtol=1e-4, atol=1e-5):
            raise ValueError("predict_one differs from batch prediction")


def evaluate_checkpoint(
    checkpoint: Any, split: str, scaler: Any = None, artifacts: DatasetArtifacts | None = None, device: str | None = None
) -> RunMetrics:
    """Spec-aligned wrapper returning only RunMetrics."""
    if artifacts is None:
        from evaluator.config import load_default_config

        artifacts = load_formal_artifacts(load_default_config())
    return Evaluator(artifacts).evaluate_checkpoint(checkpoint, split, device=device)
