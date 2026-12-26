"""ModelConfig, canonical config hash and deterministic config pool partitioning (02 §1)."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any

from common.fs import canonical_json, sha256_text

BASELINE_CONFIG_ID = "ma25_ind0_none_mlp0"
VALID_MOVING_AVG = (9, 13, 25, 49)
VALID_NORM_MODES = ("none", "nlinear", "revin_no_affine")
VALID_MLP_HIDDEN = (0, 32, 64)
FIXED_DROPOUT = 0.1
MODEL_SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class ModelConfig:
    moving_avg: int
    individual: bool
    norm_mode: str
    residual_mlp_hidden: int
    residual_mlp_dropout: float = FIXED_DROPOUT
    model_schema_version: str = MODEL_SCHEMA_VERSION
    config_id: str = ""
    config_hash: str = ""

    def core_dict(self) -> dict:
        return {
            "moving_avg": int(self.moving_avg),
            "individual": bool(self.individual),
            "norm_mode": str(self.norm_mode),
            "residual_mlp_hidden": int(self.residual_mlp_hidden),
            "residual_mlp_dropout": float(self.residual_mlp_dropout),
            "model_schema_version": str(self.model_schema_version),
        }

    def four_fields(self) -> dict:
        return {
            "moving_avg": int(self.moving_avg),
            "individual": bool(self.individual),
            "norm_mode": str(self.norm_mode),
            "residual_mlp_hidden": int(self.residual_mlp_hidden),
        }

    def to_log_dict(self) -> dict:
        return {
            **self.four_fields(),
            "config_id": self.config_id,
            "config_hash": self.config_hash,
        }


def compute_config_hash(config: ModelConfig) -> str:
    payload = {
        "moving_avg": int(config.moving_avg),
        "individual": bool(config.individual),
        "norm_mode": str(config.norm_mode),
        "residual_mlp_hidden": int(config.residual_mlp_hidden),
        "residual_mlp_dropout": float(config.residual_mlp_dropout),
        "model_schema_version": str(config.model_schema_version),
    }
    return sha256_text(canonical_json(payload))


def make_config(
    moving_avg: int,
    individual: bool,
    norm_mode: str,
    residual_mlp_hidden: int,
    residual_mlp_dropout: float = FIXED_DROPOUT,
    model_schema_version: str = MODEL_SCHEMA_VERSION,
) -> ModelConfig:
    if moving_avg not in VALID_MOVING_AVG:
        raise ValueError(f"invalid moving_avg: {moving_avg}")
    if not isinstance(individual, bool):
        raise ValueError("individual must be bool")
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"invalid norm_mode: {norm_mode}")
    if residual_mlp_hidden not in VALID_MLP_HIDDEN:
        raise ValueError(f"invalid residual_mlp_hidden: {residual_mlp_hidden}")
    config_id = f"ma{moving_avg}_ind{1 if individual else 0}_{norm_mode}_mlp{residual_mlp_hidden}"
    tmp = ModelConfig(
        moving_avg=moving_avg,
        individual=individual,
        norm_mode=norm_mode,
        residual_mlp_hidden=residual_mlp_hidden,
        residual_mlp_dropout=float(residual_mlp_dropout),
        model_schema_version=str(model_schema_version),
        config_id=config_id,
        config_hash="",
    )
    config_hash = compute_config_hash(tmp)
    return ModelConfig(
        moving_avg=tmp.moving_avg,
        individual=tmp.individual,
        norm_mode=tmp.norm_mode,
        residual_mlp_hidden=tmp.residual_mlp_hidden,
        residual_mlp_dropout=tmp.residual_mlp_dropout,
        model_schema_version=tmp.model_schema_version,
        config_id=config_id,
        config_hash=config_hash,
    )


def config_from_dict(payload: dict) -> ModelConfig:
    """Build a full ModelConfig from the four-field dict (used to match shortlist entries)."""
    if not isinstance(payload, dict):
        raise ValueError("config payload must be a dict")
    required = {"moving_avg", "individual", "norm_mode", "residual_mlp_hidden"}
    if set(payload.keys()) != required:
        raise ValueError(f"config keys must be exactly {sorted(required)}")
    return make_config(
        payload["moving_avg"],
        payload["individual"],
        payload["norm_mode"],
        payload["residual_mlp_hidden"],
    )


def all_model_configs(config: Any) -> list[ModelConfig]:
    space = config.model_space
    configs = []
    for ma, ind, norm, hidden in itertools.product(
        space.moving_avg, space.individual, space.norm_mode, space.residual_mlp_hidden
    ):
        configs.append(
            make_config(
                int(ma),
                bool(ind),
                str(norm),
                int(hidden),
                float(space.residual_mlp_dropout),
                str(space.model_schema_version),
            )
        )
    configs.sort(key=lambda c: c.config_id)
    if len(configs) != 72 or len({c.config_id for c in configs}) != 72:
        raise ValueError(f"expected 72 unique configs, got {len(configs)}")
    if len({c.config_hash for c in configs}) != 72:
        raise ValueError("config hashes are not unique")
    return configs


@dataclass
class ConfigPools:
    baseline: ModelConfig
    meta_validation: list[ModelConfig]
    meta_audit: list[ModelConfig]
    search_pool: list[ModelConfig]
    all_configs: list[ModelConfig]
    bank_seed: int


def build_config_pools(config: Any) -> ConfigPools:
    """Deterministic 72 -> baseline(1) + MetaVal(12) + MetaAudit(6) + Search(53) split."""
    all_configs = all_model_configs(config)
    by_id = {c.config_id: c for c in all_configs}
    if BASELINE_CONFIG_ID not in by_id:
        raise ValueError("baseline config missing from model space")
    baseline = by_id[BASELINE_CONFIG_ID]
    remaining = [c for c in all_configs if c.config_id != BASELINE_CONFIG_ID]
    rng = random.Random(int(config.pools.bank_seed))
    rng.shuffle(remaining)
    n_mv = int(config.pools.meta_validation_size)
    n_ma = int(config.pools.meta_audit_size)
    meta_validation = sorted(remaining[:n_mv], key=lambda c: c.config_id)
    meta_audit = sorted(remaining[n_mv : n_mv + n_ma], key=lambda c: c.config_id)
    search_pool = sorted(remaining[n_mv + n_ma :], key=lambda c: c.config_id)

    # invariants: mutually exclusive and collectively exhaustive
    sets = [set(c.config_hash for c in pool) for pool in (meta_validation, meta_audit, search_pool)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("config pools overlap")
    union = sets[0] | sets[1] | sets[2] | {baseline.config_hash}
    if union != {c.config_hash for c in all_configs}:
        raise ValueError("config pools do not cover all 72 configs")
    if baseline.config_hash in (sets[0] | sets[1] | sets[2]):
        raise ValueError("baseline must not be inside any bank or search pool")
    if (len(meta_validation), len(meta_audit), len(search_pool)) != (12, 6, 53):
        raise ValueError("pool size mismatch")
    return ConfigPools(
        baseline=baseline,
        meta_validation=meta_validation,
        meta_audit=meta_audit,
        search_pool=search_pool,
        all_configs=all_configs,
        bank_seed=int(config.pools.bank_seed),
    )


def config_pools_to_dict(pools: ConfigPools) -> dict:
    def _entry(c: ModelConfig) -> dict:
        return {"config_id": c.config_id, "config_hash": c.config_hash, **c.four_fields()}

    return {
        "baseline": _entry(pools.baseline),
        "meta_validation": [_entry(c) for c in pools.meta_validation],
        "meta_audit": [_entry(c) for c in pools.meta_audit],
        "search_pool": [_entry(c) for c in pools.search_pool],
        "counts": {
            "all": len(pools.all_configs),
            "meta_validation": len(pools.meta_validation),
            "meta_audit": len(pools.meta_audit),
            "search_pool": len(pools.search_pool),
        },
        "bank_seed": pools.bank_seed,
    }
