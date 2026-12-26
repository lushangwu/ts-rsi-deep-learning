"""Deterministic model training, checkpointing, inference and predict_one (01 §5, 02 §3)."""
from __future__ import annotations

import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.fs import REPO_ROOT, sha256_file, utc_now_iso
from evaluator.data import DatasetArtifacts, dataset_arrays
from loop.config_space import ModelConfig
from pipeline.models import build_model, count_parameters

DEFAULT_TRAINING = {
    "optimizer": "Adam",
    "batch_size": 32,
    "epochs": 10,
    "loss": "MSE",
    "early_stopping": False,
    "scheduler": "none",
    "weight_decay": 0.0,
    "gradient_clip_norm": None,
    "num_workers": 0,
    "train_shuffle": True,
    "seeds": [0, 1, 2],
    "max_params": 1000000,
}
DEFAULT_DETERMINISM = {
    "use_deterministic_algorithms": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "allow_tf32": False,
    "amp": False,
}


class ParamsBudgetError(ValueError):
    pass


@dataclass
class TrainedCheckpoint:
    config_id: str
    config_hash: str
    config: ModelConfig
    seed: int
    lr: float
    checkpoint_path: str
    wall_seconds: float
    n_params: int
    device: str
    epoch_seconds: list[float] = field(default_factory=list)
    peak_gpu_memory_mb: float = 0.0
    train_wall_seconds: float = 0.0


def _get_det_setting(det_cfg: Any, key: str, default: Any) -> Any:
    if det_cfg is None:
        return default
    if isinstance(det_cfg, dict):
        return det_cfg.get(key, default)
    return getattr(det_cfg, key, default)


def configure_determinism(det_cfg: Any = None) -> dict:
    """Apply the frozen determinism block (02 §3)."""
    use_det = bool(_get_det_setting(det_cfg, "use_deterministic_algorithms", True))
    cudnn_det = bool(_get_det_setting(det_cfg, "cudnn_deterministic", True))
    cudnn_bench = bool(_get_det_setting(det_cfg, "cudnn_benchmark", False))
    allow_tf32 = bool(_get_det_setting(det_cfg, "allow_tf32", False))
    torch.use_deterministic_algorithms(use_det)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = cudnn_det
        torch.backends.cudnn.benchmark = cudnn_bench
        torch.backends.cudnn.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    return {
        "use_deterministic_algorithms": use_det,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "allow_tf32": allow_tf32,
        "amp": False,
    }


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _resolve_device(device: str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _training_value(training: Any, key: str) -> Any:
    val = _get_det_setting(training, key, None)
    if val is None:
        return DEFAULT_TRAINING[key]
    return val


def train_model(
    config: ModelConfig,
    seed: int,
    lr: float,
    artifacts: DatasetArtifacts,
    *,
    training: Any = None,
    determinism: Any = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_name: str | None = None,
    device: str | None = None,
    window_split: str = "train",
    seq_len: int = 96,
    pred_len: int = 96,
    n_vars: int = 7,
) -> TrainedCheckpoint:
    """Train one model config for one seed and persist a checkpoint with metadata."""
    configure_determinism(determinism)
    seed_everything(seed)
    dev = _resolve_device(device)

    batch_size = int(_training_value(training, "batch_size"))
    epochs = int(_training_value(training, "epochs"))
    weight_decay = float(_training_value(training, "weight_decay"))
    num_workers = int(_training_value(training, "num_workers"))
    train_shuffle = bool(_training_value(training, "train_shuffle"))
    max_params = int(_training_value(training, "max_params"))
    optimizer_name = str(_training_value(training, "optimizer"))
    if optimizer_name != "Adam":
        raise ValueError(f"unsupported optimizer: {optimizer_name}")
    if str(_training_value(training, "loss")) != "MSE":
        raise ValueError("only MSE loss is supported")
    if bool(_training_value(training, "early_stopping")) or str(_training_value(training, "scheduler")) != "none":
        raise ValueError("early stopping / scheduler must be disabled by protocol")

    X_np, Y_np = dataset_arrays(artifacts, window_split)
    X_t = torch.from_numpy(X_np.astype(np.float32))
    Y_t = torch.from_numpy(Y_np.astype(np.float32))
    dataset = TensorDataset(X_t, Y_t)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=num_workers,
        generator=gen,
        drop_last=False,
    )

    model = build_model(config, seq_len=seq_len, pred_len=pred_len, n_vars=n_vars).to(dev)
    n_params = count_parameters(model)
    if n_params > max_params:
        raise ParamsBudgetError(f"n_params {n_params} exceeds max_params {max_params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    epoch_seconds: list[float] = []
    t_start = time.perf_counter()
    for _epoch in range(epochs):
        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_epoch = time.perf_counter()
        for xb, yb in loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        epoch_seconds.append(time.perf_counter() - t_epoch)
    wall_seconds = time.perf_counter() - t_start
    peak_mb = 0.0
    if dev.type == "cuda":
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024))

    model.eval()
    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else REPO_ROOT / "archive" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_name is None:
        checkpoint_name = f"{config.config_id}__seed{seed}__{config.config_hash[:12]}.pt"
    ckpt_path = ckpt_dir / checkpoint_name
    metadata = {
        "config_id": config.config_id,
        "config_hash": config.config_hash,
        "config": config.core_dict(),
        "seed": int(seed),
        "lr": float(lr),
        "epochs": epochs,
        "batch_size": batch_size,
        "n_params": n_params,
        "window_split": window_split,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "n_vars": n_vars,
        "created_at": utc_now_iso(),
    }
    payload = {"state_dict": state_dict, "metadata": metadata}
    fd, tmp_name = tempfile.mkstemp(prefix=ckpt_path.name + ".", suffix=".tmp", dir=str(ckpt_dir))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, ckpt_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass

    return TrainedCheckpoint(
        config_id=config.config_id,
        config_hash=config.config_hash,
        config=config,
        seed=int(seed),
        lr=float(lr),
        checkpoint_path=str(ckpt_path),
        wall_seconds=wall_seconds,
        n_params=n_params,
        device=str(dev),
        epoch_seconds=epoch_seconds,
        peak_gpu_memory_mb=peak_mb,
        train_wall_seconds=wall_seconds,
    )


def load_checkpoint_metadata(checkpoint_path: str | Path) -> dict:
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "metadata" not in ckpt:
        raise ValueError("invalid checkpoint structure")
    return ckpt["metadata"]


def load_model_from_checkpoint(
    checkpoint_path: str | Path, device: str | None = None, expected_hash: str | None = None, expected_seed: int | None = None
) -> tuple[nn.Module, dict]:
    dev = _resolve_device(device)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "metadata" not in ckpt:
        raise ValueError("invalid checkpoint structure")
    meta = ckpt["metadata"]
    if expected_hash is not None and meta.get("config_hash") != expected_hash:
        raise ValueError("checkpoint config_hash mismatch")
    if expected_seed is not None and int(meta.get("seed", -1)) != int(expected_seed):
        raise ValueError("checkpoint seed mismatch")
    model = build_model(
        SimpleNamespace(**meta["config"]),
        seq_len=int(meta.get("seq_len", 96)),
        pred_len=int(meta.get("pred_len", 96)),
        n_vars=int(meta.get("n_vars", 7)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model, meta


def predict_array(model: nn.Module, X: np.ndarray, device: str | None = None, batch_size: int = 256) -> np.ndarray:
    """Batch inference for a [N,96,7] array (eval + inference_mode, no shuffling)."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or X.shape[1:] != (96, 7):
        raise ValueError(f"predict_array expects [N,96,7], got {X.shape}")
    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    model.eval()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(dev)
            out = model(xb)
            outs.append(out.detach().cpu().numpy().astype(np.float64))
    if not outs:
        return np.zeros((0, 96, 7), dtype=np.float64)
    return np.concatenate(outs, axis=0)


def predict_one(model: nn.Module, input_window: np.ndarray) -> np.ndarray:
    """Single-window inference: only accepts [96,7], returns [96,7]; batch input raises ValueError."""
    arr = np.asarray(input_window)
    if arr.ndim != 2 or arr.shape != (96, 7):
        raise ValueError(f"predict_one expects a single window of shape [96,7], got {arr.shape}")
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        x = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).to(dev)
        with torch.inference_mode():
            out = model(x)[0].detach().cpu().numpy().astype(np.float64)
    finally:
        if was_training:
            model.train()
    return out


def model_state_hash(model: nn.Module) -> str:
    """Hash of all parameters and buffers (to verify inference leaves the model unchanged)."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().astype(np.float64).tobytes())
    return h.hexdigest()
