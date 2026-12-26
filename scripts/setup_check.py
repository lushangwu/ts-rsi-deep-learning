"""`make setup`: verify conda env ts-rsi, Python version, dependencies, GPU and frozen files."""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    errors: list[str] = []
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    prefix = str(sys.prefix)
    exec_path = str(Path(sys.executable))
    in_ts_rsi = (conda_env == "ts-rsi") or ("ts-rsi" in Path(prefix).parts) or ("ts-rsi" in Path(exec_path).parts)
    print(f"conda_env={conda_env!r} prefix={prefix} executable={exec_path}")
    if not in_ts_rsi:
        errors.append(
            "当前解释器不属于 conda 环境 ts-rsi；请执行 conda activate ts-rsi 或使用 conda run -n ts-rsi <command>"
        )
    py_ver = platform.python_version()
    print(f"python={py_ver}")
    if sys.version_info[:2] != (3, 10):
        errors.append(f"Python version must be 3.10.x, got {py_ver}")

    deps = ["torch", "numpy", "pandas", "yaml", "sklearn", "jsonschema", "pytest"]
    for dep in deps:
        try:
            mod = __import__(dep)
            ver = getattr(mod, "__version__", "unknown")
            print(f"dependency {dep}: OK ({ver})")
        except Exception as exc:  # pragma: no cover
            errors.append(f"missing dependency {dep}: {exc}")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"torch={torch.__version__} cuda_version={torch.version.cuda} cudnn={torch.backends.cudnn.version()}")
        print(f"torch.cuda.is_available()={cuda_ok}")
        if cuda_ok:
            print(f"gpu={torch.cuda.get_device_name(0)} count={torch.cuda.device_count()}")
        else:
            errors.append("torch.cuda.is_available() is False; GPU runtime is required by the protocol")
    except Exception as exc:
        errors.append(f"torch check failed: {exc}")

    required_files = [
        "configs/experiment.yaml",
        "prompts/immutable_core.md",
        "prompts/meta_core.md",
        "prompts/initial_proposer_strategy.md",
        "schemas/proposer_response.schema.json",
        "schemas/strategy_policy.schema.json",
        "templates/initial_strategy.yaml",
        "data_private/ETTh1.csv",
    ]
    root = Path(__file__).resolve().parent.parent
    for rel in required_files:
        if not (root / rel).exists():
            errors.append(f"missing required file: {rel}")

    # config loads and exposes the frozen blocks required by Gate R0
    try:
        from evaluator.config import load_experiment_config

        cfg = load_experiment_config(root / "configs" / "experiment.yaml")
        for key in ["splits", "selector", "simple_baselines", "determinism", "evaluation"]:
            assert hasattr(cfg, key)
        assert hasattr(cfg.llm, "max_network_retries")
        print(
            f"config OK: groups={cfg.search.groups} target_valid={cfg.search.target_valid_candidates} "
            f"max_llm_calls={cfg.budget.max_llm_calls} max_total_model_fits={cfg.budget.max_total_model_fits}"
        )
    except Exception as exc:
        errors.append(f"experiment config check failed: {exc}")

    if errors:
        print("\nSETUP CHECK FAILED:")
        for e in errors:
            print(f" - {e}")
        return 1
    print("\nSETUP CHECK PASSED (conda env ts-rsi, Python 3.10, deps, CUDA GPU, frozen files, config).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
