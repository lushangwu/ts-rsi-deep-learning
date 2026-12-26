"""Core dataclasses and serialization helpers shared across modules (05 §1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evaluator.metrics import RunMetrics, average_metrics, metrics_from_dict
from loop.config_space import ModelConfig, make_config


@dataclass
class RunResult:
    run_id: str
    config_id: str
    config_hash: str
    seed: int
    split: str
    metrics: RunMetrics
    checkpoint_path: str
    wall_seconds: float
    n_params: int
    agent_version_id: str | None
    agent_version_hash: str | None
    eval_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "config_id": self.config_id,
            "config_hash": self.config_hash,
            "seed": int(self.seed),
            "split": self.split,
            "metrics": self.metrics.to_dict(),
            "checkpoint_path": self.checkpoint_path,
            "wall_seconds": float(self.wall_seconds),
            "n_params": int(self.n_params),
            "agent_version_id": self.agent_version_id,
            "agent_version_hash": self.agent_version_hash,
            "eval_seconds": float(self.eval_seconds),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RunResult":
        return cls(
            run_id=d["run_id"],
            config_id=d["config_id"],
            config_hash=d["config_hash"],
            seed=int(d["seed"]),
            split=d["split"],
            metrics=metrics_from_dict(d["metrics"]),
            checkpoint_path=d["checkpoint_path"],
            wall_seconds=float(d["wall_seconds"]),
            n_params=int(d["n_params"]),
            agent_version_id=d.get("agent_version_id"),
            agent_version_hash=d.get("agent_version_hash"),
            eval_seconds=float(d.get("eval_seconds", 0.0)),
        )


@dataclass
class BestState:
    config: ModelConfig
    checkpoints: dict[int, str]
    per_seed_metrics: dict[int, RunMetrics]
    mean_metrics: RunMetrics
    source: str = "baseline"  # "baseline" or the promoted candidate_id

    def seed0(self) -> RunMetrics:
        return self.per_seed_metrics[0]

    def to_dict(self) -> dict:
        return {
            "config": self.config.to_log_dict(),
            "checkpoints": {str(k): v for k, v in sorted(self.checkpoints.items())},
            "per_seed_metrics": {str(k): v.to_dict() for k, v in sorted(self.per_seed_metrics.items())},
            "mean_metrics": self.mean_metrics.to_dict(),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BestState":
        cfg = d["config"]
        config = make_config(
            int(cfg["moving_avg"]),
            bool(cfg["individual"]),
            str(cfg["norm_mode"]),
            int(cfg["residual_mlp_hidden"]),
        )
        return cls(
            config=config,
            checkpoints={int(k): v for k, v in d["checkpoints"].items()},
            per_seed_metrics={int(k): metrics_from_dict(v) for k, v in d["per_seed_metrics"].items()},
            mean_metrics=metrics_from_dict(d["mean_metrics"]),
            source=d.get("source", "baseline"),
        )


def build_best_state(config: ModelConfig, checkpoints: dict[int, str], per_seed: dict[int, RunMetrics], source: str) -> BestState:
    ordered = [per_seed[s] for s in sorted(per_seed.keys())]
    mean = average_metrics(ordered)
    return BestState(config=config, checkpoints=dict(checkpoints), per_seed_metrics=dict(per_seed), mean_metrics=mean, source=source)


@dataclass
class SearchSummary:
    group: str
    valid_candidate_count: int
    candidate_attempt_count: int
    failed_candidate_count: int
    failed_promotion_count: int
    invalid_proposal_count: int
    best_state: BestState
    candidates: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    duplicate_proposal_count: int = 0

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "valid_candidate_count": int(self.valid_candidate_count),
            "candidate_attempt_count": int(self.candidate_attempt_count),
            "failed_candidate_count": int(self.failed_candidate_count),
            "failed_promotion_count": int(self.failed_promotion_count),
            "invalid_proposal_count": int(self.invalid_proposal_count),
            "duplicate_proposal_count": int(self.duplicate_proposal_count),
            "best_state": self.best_state.to_dict(),
            "candidates": self.candidates,
            "stop_reason": self.stop_reason,
        }


@dataclass
class TournamentResult:
    decision: str  # promoted / rejected / inconclusive
    parent_mean_best_mse: float
    child_mean_best_mse: float
    improve_pct: float | None
    per_episode_parent: list[float]
    per_episode_child: list[float]
    parent_valid_choices: int
    child_valid_choices: int
    parent_tokens: int
    child_tokens: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "parent_mean_best_mse": self.parent_mean_best_mse,
            "child_mean_best_mse": self.child_mean_best_mse,
            "improve_pct": self.improve_pct,
            "per_episode_parent": self.per_episode_parent,
            "per_episode_child": self.per_episode_child,
            "parent_valid_choices": self.parent_valid_choices,
            "child_valid_choices": self.child_valid_choices,
            "parent_tokens": self.parent_tokens,
            "child_tokens": self.child_tokens,
            "reason": self.reason,
        }
