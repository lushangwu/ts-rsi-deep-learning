"""`make smoke`: Fake LLM + fake trainer/evaluator end-to-end state-flow smoke test (NOT formal results)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from common.fs import atomic_write_json, utc_now_iso
from evaluator.config import load_default_config
from evaluator.metrics import HORIZON_GROUPS, HORIZON_ORDER, VARIABLE_NAMES, RunMetrics
from llm.provider import FakeProvider
from loop.budget import BudgetTracker
from loop.config_space import build_config_pools, config_pools_to_dict
from loop.events import EventLogger
from loop.search import AgentStoreAdapter, SearchRuntime, run_search_group
from loop.types import BestState, build_best_state
from meta_rsi.agent_store import AGENT_V0000_ID, ensure_agent_v0000, get_active_agent, load_agent_version
from meta_rsi.coordinator import MetaRSICoordinator
from meta_rsi.tournament import load_benchmark, run_meta_audit
from pipeline.train import TrainedCheckpoint

SMOKE_ROOT = ROOT / ".smoke"
SMOKE_ARCHIVE = SMOKE_ROOT / "archive"
SMOKE_VERSIONS = SMOKE_ROOT / "agent_versions"


def rmtree_force(path: Path) -> None:
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


class FakeTrainer:
    def __init__(self):
        self.fits = 0

    def train(self, config, seed, lr, artifacts, *, archive_dir):
        self.fits += 1
        ckpt_dir = Path(archive_dir) / "fake_checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{config.config_id}__seed{seed}.json"
        atomic_write_json(path, {"config_id": config.config_id, "config_hash": config.config_hash, "seed": seed})
        return TrainedCheckpoint(
            config_id=config.config_id,
            config_hash=config.config_hash,
            config=config,
            seed=int(seed),
            lr=float(lr),
            checkpoint_path=str(path),
            wall_seconds=0.01,
            n_params=1000,
            device="cpu",
            epoch_seconds=[0.001],
            peak_gpu_memory_mb=0.0,
            train_wall_seconds=0.01,
        )


def fake_metrics(config_id: str, seed: int, split: str) -> RunMetrics:
    digest = hashlib.sha256(config_id.encode("utf-8")).hexdigest()
    quality = int(digest[:8], 16) % 1000 / 1000.0 * 0.03
    split_offset = {"search": 0.0, "meta_validation": 0.35, "meta_audit": 0.38}.get(split, 0.0)
    seed_shift = 0.0001 * seed
    mse = 0.70 - quality + split_offset + seed_shift
    mae = 0.57 - quality * 0.5 + split_offset * 0.2 + seed_shift
    hg = {}
    factors = {"h01_24": 0.85, "h25_48": 1.0, "h49_72": 1.08, "h73_96": 1.15}
    for g in HORIZON_ORDER:
        hg[g] = {"mse": mse * factors[g], "mae": mae * factors[g] * 0.98}
    variables = {}
    for i, v in enumerate(VARIABLE_NAMES):
        f = 0.9 + 0.03 * i
        variables[v] = {"mse": mse * f, "mae": mae * f}
    fd = {
        "pred_mean": 0.01,
        "pred_std": 0.8,
        "target_mean": 0.0,
        "target_std": 0.85,
        "std_ratio": 0.8 / (0.85 + 1e-8),
        "mean_bias": 0.01,
        "residual_std": float(np.sqrt(max(mse, 1e-8))),
    }
    return RunMetrics(mse=float(mse), mae=float(mae), horizon_groups=hg, variables=variables, forecast_distribution=fd)


class FakeEvaluator:
    def evaluate_checkpoint_with_predictions(self, checkpoint, split):
        m = fake_metrics(checkpoint.config_id, checkpoint.seed, split)
        return m, np.zeros((1, 96, 7)), {"eval_seconds": 0.001, "n_params": 1000}

    def check_predict_one(self, checkpoint, split="train"):
        return None


def main() -> int:
    cfg = load_default_config()
    rmtree_force(SMOKE_ROOT)
    SMOKE_ARCHIVE.mkdir(parents=True, exist_ok=True)
    SMOKE_VERSIONS.mkdir(parents=True, exist_ok=True)
    pools = build_config_pools(cfg)

    # fake sealed meta_bank for tournament / meta-audit state flow
    bank = config_pools_to_dict(pools)
    for entry in bank["meta_validation"]:
        entry["seed0_metrics"] = fake_metrics(entry["config_id"], 0, "meta_validation").to_dict()
        entry["checkpoint_path"] = None
    for entry in bank["meta_audit"]:
        entry["seed0_metrics"] = fake_metrics(entry["config_id"], 0, "meta_audit").to_dict()
        entry["checkpoint_path"] = None
    bank["baseline_benchmark_metrics"] = {
        "meta_validation": fake_metrics(pools.baseline.config_id, 0, "meta_validation").to_dict(),
        "meta_audit": fake_metrics(pools.baseline.config_id, 0, "meta_audit").to_dict(),
    }
    bank["smoke"] = True
    atomic_write_json(SMOKE_ARCHIVE / "meta_bank.json", bank)

    # fake baseline BestState
    fake_ckpts = {}
    for s in range(3):
        p = SMOKE_ARCHIVE / "fake_checkpoints" / f"{pools.baseline.config_id}__seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, {"fake": True})
        fake_ckpts[s] = str(p)
    baseline = build_best_state(
        pools.baseline,
        fake_ckpts,
        {s: fake_metrics(pools.baseline.config_id, s, "search") for s in range(3)},
        source="baseline",
    )

    events = EventLogger(SMOKE_ARCHIVE)
    budget = BudgetTracker(cfg, SMOKE_ARCHIVE)
    provider = FakeProvider()
    trainer = FakeTrainer()
    evaluator = FakeEvaluator()

    ensure_agent_v0000(repo_root=ROOT, versions_dir=SMOKE_VERSIONS, archive_dir=SMOKE_ARCHIVE, config=cfg)
    coordinator = MetaRSICoordinator(
        config=cfg,
        archive_dir=SMOKE_ARCHIVE,
        provider=provider,
        budget=budget,
        events=events,
        versions_dir=SMOKE_VERSIONS,
        pools=pools,
        repo_root=ROOT,
    )
    summaries = {}
    for group in cfg.search.groups:
        runtime = SearchRuntime(
            experiment=cfg,
            pools=pools,
            baseline=baseline,
            trainer=trainer,
            evaluator=evaluator,
            events=events,
            memory=events,
            budget=budget,
            provider=None if group == "A" else provider,
            agent_store=None if group == "A" else AgentStoreAdapter(versions_dir=SMOKE_VERSIONS, archive_dir=SMOKE_ARCHIVE, config=cfg),
            meta_coordinator=coordinator if group == "C" else None,
            artifacts=None,
            lr=0.001,
            archive_dir=SMOKE_ARCHIVE,
            versions_dir=SMOKE_VERSIONS,
            resume=False,
            verify_checkpoint_metadata=False,
            repo_root=ROOT,
        )
        summary = run_search_group(group, runtime)
        summaries[group] = summary
        print(
            f"[smoke] group {group}: valid={summary.valid_candidate_count} attempts={summary.candidate_attempt_count} "
            f"failed_run={summary.failed_candidate_count} failed_promotion={summary.failed_promotion_count} "
            f"invalid_terminals={summary.invalid_proposal_count} stop={summary.stop_reason} "
            f"best={summary.best_state.config.config_id} source={summary.best_state.source}"
        )

    active = get_active_agent(versions_dir=SMOKE_VERSIONS, archive_dir=SMOKE_ARCHIVE, config=cfg)
    coord_state = json.loads((SMOKE_ARCHIVE / "state" / "meta_coordinator.json").read_text(encoding="utf-8"))
    print(f"[smoke] active agent={active.agent_version_id} revision_outcome={coord_state.get('revision_outcome')}")
    assert (SMOKE_ARCHIVE / "state" / "group_C.json").exists()
    assert any(
        json.loads(line).get("event_type") == "tournament"
        for line in (SMOKE_ARCHIVE / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ), "C-group meta tournament event must be emitted after 2nd valid candidate"

    if coord_state.get("revision_outcome") == "promoted":
        parent = load_agent_version(AGENT_V0000_ID, versions_dir=SMOKE_VERSIONS, config=cfg)
        benchmark = load_benchmark("meta_audit", pools=pools, archive_dir=SMOKE_ARCHIVE)
        audit = run_meta_audit(
            parent,
            active,
            benchmark,
            [],
            provider=provider,
            archive_dir=SMOKE_ARCHIVE,
            budget=budget,
            config=cfg,
            events=events,
            repo_root=ROOT,
        )
        print(f"[smoke] meta_audit status={audit['status']} final_best={audit['versions']['final_c_agent']['final_best_mse']:.6f}")
    else:
        print("[smoke] child not promoted -> meta_audit would be skipped (not_applicable_no_promoted_child)")

    llm_lines = [l for l in (SMOKE_ARCHIVE / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[smoke] fake physical calls logged={len(llm_lines)} fake fits={trainer.fits} (temp dir .smoke/, NOT formal)")
    print("SMOKE OK (Fake LLM + fake trainer/evaluator state flow; mock results are NOT real experimental results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
