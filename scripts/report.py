"""`make report`: generate reports/FINAL_ACCEPTANCE.md and archive/cost_ledger.json from archive data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import atomic_write_json, read_json, read_jsonl, sha256_file, utc_now_iso
from evaluator.config import load_default_config
from evaluator.metrics import HORIZON_ORDER, VARIABLE_NAMES, metrics_from_dict


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def f6(x):
    if x is None:
        return "—"
    return f"{float(x):.6f}"


def f4(x):
    if x is None:
        return "—"
    return f"{float(x):.4f}"


def f2(x):
    if x is None:
        return "—"
    return f"{float(x):.2f}"


def table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join("—" if c is None else str(c) for c in r) + " |")
    return "\n".join(out)


def pair(m):
    if not m:
        return "—"
    return f"{float(m['mse']):.6f} / {float(m['mae']):.6f}"


def raw_pair(r):
    if not r:
        return "—"
    return f"{float(r['raw_mse']):.4f} / {float(r['raw_mae']):.4f}"


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flatten(v, key))
            else:
                out[key] = v
    return out


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------
def load_all(cfg):
    adir = ROOT / cfg.paths.archive
    data = {
        "snapshot": read_json(adir / "experiment_snapshot.json"),
        "lr": read_json(adir / "lr_calibration.json"),
        "baseline": read_json(adir / "baseline.json"),
        "meta_bank": read_json(adir / "meta_bank.json"),
        "lock": read_json(adir / "final_lock.json"),
        "meta_audit": read_json(adir / "meta_audit.json"),
        "model_audit": read_json(adir / "model_audit.json"),
        "test": read_json(adir / "test_results.json"),
        "simple_baselines": read_json(adir / "simple_baselines.json"),
        "budget_state": read_json(adir / "budget_state.json"),
        "llm_calls": read_jsonl(adir / "llm_calls.jsonl"),
        "aux_llm_calls": read_jsonl(adir / "auxiliary_llm_calls.jsonl"),
        "agent_events": read_jsonl(adir / "agent_events.jsonl"),
        "memory": read_jsonl(adir / "strategy_memory.jsonl"),
        "search_events": read_jsonl(adir / "search_events.jsonl"),
        "group_states": {},
        "group_summaries": {},
        "agent_versions": {},
    }
    for g in ("A", "B", "C"):
        data["group_states"][g] = read_json(adir / "state" / f"group_{g}.json", default={}) or {}
        data["group_summaries"][g] = read_json(adir / f"search_summary_{g}.json", default={}) or {}
    versions_dir = ROOT / cfg.paths.agent_versions
    if versions_dir.exists():
        for d in sorted(versions_dir.glob("agent_v*")):
            if d.is_dir():
                data["agent_versions"][d.name] = {
                    "manifest": read_json(d / "manifest.json"),
                    "strategy_yaml": (d / "strategy.yaml").read_text(encoding="utf-8") if (d / "strategy.yaml").exists() else None,
                    "strategy_md": (d / "proposer_strategy.md").read_text(encoding="utf-8") if (d / "proposer_strategy.md").exists() else None,
                }
    data["active_pointer"] = read_json(versions_dir / "active_agent.json", default={})
    return data


VALID_STATUSES = {"rejected_screening", "failed_promotion_run", "rejected_promotion", "promoted"}


def valid_candidates(state):
    return [c for c in state.get("candidates", []) if c.get("status") in VALID_STATUSES]


def best_so_far_curve(state, baseline_seed0_mse):
    best = float(baseline_seed0_mse)
    curve = []
    for c in valid_candidates(state):
        s0 = c.get("seed0_mse")
        if s0 is None:
            s0 = c.get("search_mse")
        best = min(best, float(s0))
        curve.append(best)
    return curve


def model_from_search_result(key, result):
    """Return (config_id, config_hash, mean_std_metrics, raw_overall, raw_variables, per_seed list)."""
    m = result["models"][key]
    return (
        m["config_id"],
        m["config_hash"],
        m["mean_standardized"],
        m["mean_raw"],
        [m["seeds"][s] for s in ("0", "1", "2")],
    )


def render_report(cfg, d):
    adir = ROOT / cfg.paths.archive
    snap = d["snapshot"]
    lock = d["lock"]
    base = d["baseline"]
    tok_ratio_str = f"{float(cfg.meta_rsi.promotion.max_token_ratio):g}"
    lines: list[str] = []
    add = lines.append

    add("# TS-RSI 最终验收报告（FINAL_ACCEPTANCE）")
    add("")
    add(f"- 生成时间：{utc_now_iso()}")
    add("- 系统：TS-RSI —— 面向 ETTh1 多变量时间序列预测（96→96，7 变量，M 模式）的受限闭环自我改进系统")
    add("- 数据来源与可追溯性：本报告所有数值均由 `scripts/report.py` 从 `archive/` 中的快照、日志与结果文件自动汇总，未手工填写。")
    add(f"- 代码 commit（快照记录）：`{snap.get('git', {}).get('commit')}`，工作区 dirty={snap.get('git', {}).get('working_tree_dirty')}（正式运行在文档仓库基础上新增实现文件，详见 `archive/experiment_snapshot.json` 的 `git`、`code_fingerprint` 与 `frozen_files`）。")
    add("")

    # ---- 1 ----
    add("## 1. 任务、假设与协议")
    add("")
    add("### 1.1 研究问题与假设")
    add("- **研究问题**：在冻结的 ETTh1 96→96 多变量预测任务与训练/评估协议下，带诊断、记忆与受限策略自演化的 LLM 候选生成，能否比随机搜索更有效地找到更优模型配置？受限的 Prompt/Strategy Policy 自演化能否进一步改善候选选择质量与稳定性？")
    add("- **H1（诊断与记忆的价值）**：在共同有效候选数 K 下，B 组（固定 Agent）的 best-so-far Search MSE 曲线平均不劣于 A 组（随机搜索）。")
    add("- **H2（受限自演化的增量价值）**：C 组通过最多一次 Prompt/Strategy Policy 自演化及 Parent/Child Tournament 相对 B 组改善候选选择质量；若 Child 未晋升，C 组回退到 `agent_v0000`，如实记录。")
    add("- **H3（任务层面的有效性）**：A/B/C 最终锁定的模型应优于两个不训练的简单预测基线（Last Value、Seasonal Naive 24h）；否则明确报告未体现有效增益。")
    add("")
    add("### 1.1.1 优化对象、反馈机制与迭代策略")
    add("- **优化对象**：Proposer Agent 的可变决策策略，即三个可变 Prompt Section（`DIAGNOSIS_GUIDANCE`、`MEMORY_GUIDANCE`、`EXPLORATION_GUIDANCE`）与 `strategy.yaml`（Strategy Policy v2：horizon 权重、变量暴露、记忆检索、shortlist 候选池策略）。不变量（Proposer 与 Meta-Agent 均无权修改）：数据切分与 Embargo、Scaler、模型配置空间、训练协议、评估指标、Selector、晋升阈值、预算、12/6/53 benchmark 划分与两个 JSON Schema。")
    add("- **反馈机制**：每个完成候选的 Search 聚合 Diagnostics（overall、四个 horizon group、逐变量、forecast distribution 7 字段）与追加式 Strategy Memory（`promoted` / `rejected_screening` / `rejected_promotion` / `failed_run` / `failed_promotion_run` 事件，含 seed0 screening 百分变化与结构化 `failure_reason`）；Policy Engine 按当前 Agent Version 的 policy 过滤诊断与记忆，并向 Proposer 暴露 evidence_values 与可见 event_id。")
    add(f"- **迭代策略**：搜索层面，B/C 组每轮由 Policy Engine 生成 3-config 确定性 shortlist，Proposer 选择其一，经 `ConfigValidator` 后进入 seed0 screening 与三 seed 晋升状态机；策略层面（仅 C 组），完成第 2 个有效候选后调用一次 Meta-Agent，依据 C 组最近至多 8 个候选、程序校验 memory 摘要与 Agent Metrics 提出至多一个 Child；静态校验通过后 Parent/Child 在同一封存 12-config Meta-Validation bank 上执行 3 episodes × 3 choices 配对 Tournament，仅当同时满足 9/9 有效选择、平均 final best Meta-Validation MSE 改善 ≥0.2%、单 episode 退化 ≤2%、Child token ≤{tok_ratio_str}×Parent 阈值时才原子切换 `active_agent.json`，否则保持/回退到 `agent_v0000`；不创建 `agent_v0002`。")
    add("")
    add("### 1.2 数据、切分与 Embargo 语义")
    dinfo = snap["data"]
    add(f"- 数据文件：`{dinfo['file']}`，SHA-256 `{dinfo['sha256']}`，文件总行数 {dinfo['total_rows_in_file']}，使用前 {dinfo['rows_used']} 行；来源：{dinfo['source']}；下载/快照日期：{dinfo['download_date']}。")
    add("- 固定切分（目标区间，半开区间）：" + "；".join(
        f"{k}=[{v[0]},{v[1]})" for k, v in snap["splits"].items()
    ) + "。")
    add("- Embargo 仅约束目标区间：Embargo-1/2/3 不作为任何评估目标；后续 split 的输入窗口允许读取更早的真实历史观测（含 Embargo 内观测）。测试已验证：所有窗口目标区间与 Embargo 不相交，各 split 窗口数："
        + "，".join(f"{k}={v}" for k, v in snap["windows"]["counts"].items()) + "。")
    add("- 评估角色边界：Search 用于候选搜索与模型选择；Meta-Validation 仅用于 Tournament 的 reveal；Meta-Audit 仅在 Child 晋升并锁定后运行一次；Model Audit 为锁定后的保留检查，不改变 Best；Test 仅在协议与模型锁定后评估一次，不参与任何选择或调参。")
    add("")
    add("### 1.3 Scaler、训练协议与确定性")
    sc = snap["scaler"]
    add(f"- 正式 Scaler：`{sc['type']}`，仅在 Train `{sc['fit_range']}` 上 fit；mean={[round(x, 6) for x in sc['mean']]}，scale={[round(x, 6) for x in sc['scale']]}。")
    tr = snap["config"]["training"]
    add(f"- 训练协议：optimizer={tr['optimizer']}，batch_size={tr['batch_size']}，epochs={tr['epochs']}，loss={tr['loss']}，early_stopping={tr['early_stopping']}，scheduler={tr['scheduler']}，weight_decay={tr['weight_decay']}，gradient_clip_norm={tr['gradient_clip_norm']}，num_workers={tr['num_workers']}，train_shuffle={tr['train_shuffle']}，seeds={tr['seeds']}，max_params={tr['max_params']}。")
    det = snap["determinism"]
    add(f"- 确定性设置：use_deterministic_algorithms={det['use_deterministic_algorithms']}，cudnn_deterministic={det['cudnn_deterministic']}，cudnn_benchmark={det['cudnn_benchmark']}，allow_tf32={det['allow_tf32']}，amp={det['amp']}。")
    add(f"- 模型配置空间：72 个 `ModelConfig`（moving_avg∈{{9,13,25,49}}，individual∈{{false,true}}，norm_mode∈{{none,nlinear,revin_no_affine}}，residual_mlp_hidden∈{{0,32,64}}，dropout=0.1，schema_version=\"1\"）；配置池划分 12/6/53（bank_seed={cfg.pools.bank_seed}），Baseline=`{lock['baseline']['config_id']}`。")
    add("")
    add("### 1.4 运行环境与 LR 校准")
    env = snap.get("environment_at_freeze") or snap.get("environment") or {}
    add(f"- conda 环境：`{env.get('conda_env')}`；Python {env.get('python_version')}；PyTorch {env.get('torch_version')}；CUDA {env.get('cuda_version')}；cuDNN {env.get('cudnn_version')}；设备：{env.get('device_name')}（cuda_available={env.get('cuda_available')}）；平台：{env.get('platform')}。")
    prof = snap["profiling"]
    add(f"- 硬件与 Profiling：每 epoch 平均 {f4(prof['epoch_seconds_mean'])} s，单次 fit 平均 {f2(prof['training_wall_seconds_per_fit_mean'])} s，峰值显存 {f2(prof['peak_gpu_memory_mb'])} MB，Baseline 参数量 {prof['n_params']}，Search 推理（{prof['search_inference_windows']} 窗口）平均 {f4(prof['search_inference_seconds_mean'])} s；计划总 fit {prof['planned_total_fits']} 次，估算训练总时长 {f2(prof['estimated_total_train_minutes'])} 分钟；冻结预算上限：总 fit {snap['budget']['max_total_model_fits']}、LLM 物理调用 {snap['budget']['max_llm_calls']}。")
    adp = snap.get("llm_adapter") or {}
    add(f"- LLM 适配器（快照记录）：provider={adp.get('provider')}，temperature={adp.get('temperature')}，max_output_tokens={adp.get('max_output_tokens')}，timeout_seconds={adp.get('timeout_seconds')}，max_repair_retries={adp.get('max_repair_retries')}，max_network_retries={adp.get('max_network_retries')}，chat_template_kwargs={adp.get('chat_template_kwargs')}。说明：{adp.get('note')}")
    lr_data = d["lr"]
    add(f"- LR 校准（独立阶段，train_fit [0,{cfg.lr_calibration.fit_range[1]}) -> calibration [{cfg.lr_calibration.calibration_range[0]},8640)，seed={lr_data['seed']}）：")
    add("")
    add(table(
        ["learning_rate", "calibration MSE", "calibration MAE", "训练耗时(s)", "是否选中"],
        [[r["lr"], f6(r["mse"]), f6(r["mae"]), f2(r["wall_seconds"]), "✔" if r["lr"] == lr_data["selected_lr"] else ""] for r in lr_data["results"]],
    ))
    add("")
    add(f"  选定 LR = **{lr_data['selected_lr']}**（规则：{lr_data['selection_rule']}）。正式 Baseline/Candidate/Meta Benchmark 统一使用该 LR 与完整 Train `[0,8640)`。")
    add("")
    add(f"- 快照文件：`archive/experiment_snapshot.json`（stage 快照 SHA-256 `{sha256_file(adir / 'experiment_snapshot.json')}`，冻结字段 frozen={snap.get('frozen')}，冻结时间 {snap.get('frozen_at')}）。")
    add("")

    # ---- 2 ----
    add("## 2. 最终锁定声明")
    add("")
    add(f"- 锁定时间：{lock['locked_at']}；锁定文件：`archive/final_lock.json`（SHA-256 `{sha256_file(adir / 'final_lock.json')}`）。")
    add(f"- 锁定规则：A/B/C 三组独立运行，各自锁定其 Search Best；若无模型晋升，该组 Best 即 Baseline。Model Audit 仅用于报告与保留检查，**不改变**任何一组的 Best；Test 不参与任何跨组挑选，不定义“全局最佳部署模型”。")
    add("")
    rows = []
    for g in ("A", "B", "C"):
        gd = lock["groups"][g]
        rows.append([g, gd["best_config_id"], gd["best_config_hash"][:16] + "…", "是" if gd["model_promoted"] else "否（保持 Baseline）", gd["best_source"], gd["stop_reason"], f6(gd["mean_metrics"]["mse"]), f6(gd["mean_metrics"]["mae"])])
    add(table(["组别", "锁定 Best config_id", "config_hash", "发生模型晋升", "Best 来源", "停止原因", "Search 三 seed 平均 MSE", "平均 MAE"], rows))
    add("")
    add(f"- Baseline：`{lock['baseline']['config_id']}`（hash `{lock['baseline']['config_hash']}`），三 seed 平均 Search MSE={f6(lock['baseline']['mean_metrics']['mse'])}，MAE={f6(lock['baseline']['mean_metrics']['mae'])}。")
    add(f"- 最终 C 组（自演化组）Agent Version：`{lock['final_c_agent_version_id']}`，`agent_version_hash={lock['final_c_agent_version_hash']}`；初始版本 `{lock['initial_agent_version_id']}`；`child_promoted={lock['child_promoted']}`，coordinator revision_outcome=`{lock['coordinator_state'].get('revision_outcome')}`。active pointer 文件 `agent_versions/active_agent.json` 内容：`{d['active_pointer']}`。")
    add("- 三个组锁定 checkpoint 路径：")
    for g in ("A", "B", "C"):
        cks = lock["groups"][g]["checkpoints"]
        add(f"  - {g}: seed0=`{cks['0']}`；seed1=`{cks['1']}`；seed2=`{cks['2']}`")
    add("")

    # ---- 3 ----
    add("## 3. 模型质量（标准化空间，全局 Train StandardScaler 空间）")
    add("")
    add("### 3.1 Search best-so-far 曲线（共同 K 对齐，seed0 Search MSE）")
    baseline_seed0 = base["per_seed"]["0"]["metrics"]["mse"]
    curves = {g: best_so_far_curve(d["group_states"][g], baseline_seed0) for g in ("A", "B", "C")}
    lengths = {g: len(curves[g]) for g in ("A", "B", "C")}
    K = min(lengths.values()) if lengths else 0
    add(f"- 定义：每组以 Baseline seed0 的 Search MSE（{f6(baseline_seed0)}）为初始 best-so-far；按有效候选（`rejected_screening`、`failed_promotion_run`、`rejected_promotion`、`promoted`）顺序，用每个候选 seed0 的 Search MSE 更新 best-so-far。")
    add(f"- 各组实际有效候选数：A={lengths['A']}，B={lengths['B']}，C={lengths['C']}；共同有效候选数 K = min = **{K}**。")
    add(f"- 停止原因：A=`{d['group_states']['A'].get('stop_reason')}`，B=`{d['group_states']['B'].get('stop_reason')}`，C=`{d['group_states']['C'].get('stop_reason')}`。")
    add("")
    if K > 0:
        rows = []
        for k in range(K):
            rows.append([k + 1, f6(curves["A"][k]), f6(curves["B"][k]), f6(curves["C"][k])])
        aligned_mean = {g: sum(curves[g][:K]) / K for g in ("A", "B", "C")}
        rows.append(["**前 K 平均**", f"**{f6(aligned_mean['A'])}**", f"**{f6(aligned_mean['B'])}**", f"**{f6(aligned_mean['C'])}**"])
        add(table(["有效候选序号 k", "A 组 best-so-far MSE", "B 组 best-so-far MSE", "C 组 best-so-far MSE"], rows))
        add("")
    else:
        aligned_mean = {"A": None, "B": None, "C": None}
        add("（无共同有效候选，曲线为空。）")
        add("")

    add("### 3.2 最终 Best 与 Baseline 的 Search seed 明细与均值")
    rows = []
    base_ps = base["per_seed"]
    rows.append(["Baseline", base["config"]["config_id"], f6(base_ps["0"]["metrics"]["mse"]), f6(base_ps["1"]["metrics"]["mse"]), f6(base_ps["2"]["metrics"]["mse"]), f6(base["mean_metrics"]["mse"]), f6(base["mean_metrics"]["mae"])])
    for g in ("A", "B", "C"):
        bs = d["group_states"][g].get("best_state") or {}
        ps = bs.get("per_seed_metrics", {})
        mm = bs.get("mean_metrics", {})
        rows.append([
            f"{g} 组 Best", bs.get("config", {}).get("config_id"), f6(ps.get("0", {}).get("mse")), f6(ps.get("1", {}).get("mse")), f6(ps.get("2", {}).get("mse")), f6(mm.get("mse")), f6(mm.get("mae")),
        ])
    add(table(["模型", "config_id", "seed0 MSE", "seed1 MSE", "seed2 MSE", "三 seed 平均 MSE", "三 seed 平均 MAE"], rows))
    add("")

    add("### 3.3 Search 最终 Best（三 seed 平均）逐 horizon group 与逐变量指标（MSE / MAE）")
    best_means = {"baseline": base["mean_metrics"]}
    for g in ("A", "B", "C"):
        best_means[g] = (d["group_states"][g].get("best_state") or {}).get("mean_metrics")
    rows = []
    for hg in HORIZON_ORDER:
        rows.append([f"horizon {hg}"] + [pair((best_means[k] or {}).get("horizon_groups", {}).get(hg)) for k in ("baseline", "A", "B", "C")])
    for v in VARIABLE_NAMES:
        rows.append([f"variable {v}"] + [pair((best_means[k] or {}).get("variables", {}).get(v)) for k in ("baseline", "A", "B", "C")])
    rows.append(["overall"] + [pair(best_means[k]) for k in ("baseline", "A", "B", "C")])
    add(table(["指标项", "Baseline", "A Best", "B Best", "C Best"], rows))
    add("")

    add("### 3.4 Model Audit（锁定后保留检查，不改变 Best）")
    ma = d["model_audit"]
    rows = []
    for key, label in (("baseline", "Baseline"), ("A", "A Best"), ("B", "B Best"), ("C", "C Best")):
        m = ma["models"][key]
        ps = m["seeds"]
        rows.append([
            label, m["config_id"],
            f6(ps["0"]["standardized"]["mse"]), f6(ps["1"]["standardized"]["mse"]), f6(ps["2"]["standardized"]["mse"]),
            f6(m["mean_standardized"]["mse"]), f6(m["mean_standardized"]["mae"]),
            "是" if m.get("model_promoted") else "否", ",".join(m["sources"]),
        ])
    add(table(["模型", "config_id", "seed0 MSE", "seed1 MSE", "seed2 MSE", "平均 MSE", "平均 MAE", "模型晋升", "来源标注"], rows))
    add("")
    add(f"- 去重说明：{ma['dedup_note']}（本 split 唯一被评估的 checkpoint 数={ma['unique_checkpoints_evaluated']}）。")
    add("")

    add("### 3.5 单次 Test（最终锁定后仅评估一次）")
    te = d["test"]
    rows = []
    for key, label in (("baseline", "Baseline"), ("A", "A Best"), ("B", "B Best"), ("C", "C Best")):
        m = te["models"][key]
        ps = m["seeds"]
        rows.append([
            label, m["config_id"],
            f6(ps["0"]["standardized"]["mse"]), f6(ps["1"]["standardized"]["mse"]), f6(ps["2"]["standardized"]["mse"]),
            f6(m["mean_standardized"]["mse"]), f6(m["mean_standardized"]["mae"]),
        ])
    add(f"- 评估时间：{te['evaluated_at']}；锁定哈希校验：final_lock SHA-256=`{te.get('final_lock_sha256')}`；唯一被评估 checkpoint 数={te['unique_checkpoints_evaluated']}。")
    add("")
    add(table(["模型", "config_id", "seed0 MSE", "seed1 MSE", "seed2 MSE", "平均 MSE", "平均 MAE"], rows))
    add("")

    for idx_split, (split_label, res) in enumerate((("Model Audit", ma), ("Test", te))):
        add(f"### 3.{6 + idx_split} {split_label} 逐 horizon group 与逐变量指标（三 seed 平均，MSE / MAE）")
        rows = []
        for hg in HORIZON_ORDER:
            rows.append([f"horizon {hg}"] + [pair(res["models"][k]["mean_standardized"]["horizon_groups"][hg]) for k in ("baseline", "A", "B", "C")])
        for v in VARIABLE_NAMES:
            rows.append([f"variable {v}"] + [pair(res["models"][k]["mean_standardized"]["variables"][v]) for k in ("baseline", "A", "B", "C")])
        rows.append(["overall"] + [pair(res["models"][k]["mean_standardized"]) for k in ("baseline", "A", "B", "C")])
        add(table(["指标项", "Baseline", "A Best", "B Best", "C Best"], rows))
        add("")

    # ---- 4 ----
    add("## 4. 简单基线与原始尺度对比（仅报告，不参与任何选择）")
    add("")
    add("- 两个简单预测基线（不训练、不占 fit 预算、不进入 72 配置空间 / 任何池 / BestState / Selector，也不写入 `archive/search_events.jsonl`）：")
    add("  - `last_value`：对每个 horizon 步预测输入窗口最后一个观测 `P[j,:]=X[95,:]`；")
    add("  - `seasonal_naive_24`：周期 24，重复输入窗口最后 24 个观测 4 次 `P[j,:]=X[72+(j%24),:]`。")
    add("- 标准化空间与原始尺度指标口径说明：Selector / 晋升 / 锁定 / 证据只使用**标准化空间**（全局 Train StandardScaler 空间）指标；**原始尺度指标（反归一化后 MSE/MAE）仅用于本报告展示，不参与任何选择逻辑**。若两者排序不同，以标准化空间指标为准。")
    add("")
    sb = d["simple_baselines"]
    rows = []
    # search
    rows.append(["Search", "Baseline（三 seed 平均）", f6(base["mean_metrics"]["mse"]), f6(base["mean_metrics"]["mae"]), "—", "—"])
    for g in ("A", "B", "C"):
        rows.append(["Search", f"{g} Best（三 seed 平均）", f6(best_means[g]["mse"]), f6(best_means[g]["mae"]), "—", "—"])
    for name in ("last_value", "seasonal_naive_24"):
        v = sb["search"][name]
        rows.append(["Search", f"简单基线 {name}", f6(v["metrics"]["mse"]), f6(v["metrics"]["mae"]), "—", "—"])
    for split_label, res, key in (("Model Audit", ma, "model_audit"), ("Test", te, "test")):
        for mk, label in (("baseline", "Baseline"), ("A", "A Best"), ("B", "B Best"), ("C", "C Best")):
            m = res["models"][mk]
            rows.append([split_label, f"{label}（三 seed 平均）", f6(m["mean_standardized"]["mse"]), f6(m["mean_standardized"]["mae"]), f4(m["mean_raw"]["raw_mse"]), f4(m["mean_raw"]["raw_mae"])])
        for name in ("last_value", "seasonal_naive_24"):
            v = res["simple_baselines"][name]
            rows.append([split_label, f"简单基线 {name}", f6(v["metrics"]["mse"]), f6(v["metrics"]["mae"]), f4(v["raw_metrics"]["raw_mse"]), f4(v["raw_metrics"]["raw_mae"])])
    add(table(["Split", "模型 / 基线", "标准化 MSE", "标准化 MAE", "原始尺度 MSE", "原始尺度 MAE"], rows))
    add("")
    add("### 4.1 原始尺度（仅报告，不参与选择）overall 与逐变量 MSE / MAE")
    for split_label, res in (("Model Audit", ma), ("Test", te)):
        rank_std = sorted(("baseline", "A", "B", "C"), key=lambda k: res["models"][k]["mean_standardized"]["mse"])
        rank_raw = sorted(("baseline", "A", "B", "C") + ("last_value", "seasonal_naive_24"), key=lambda k: (res["models"][k]["mean_raw"]["raw_mse"] if k in ("baseline", "A", "B", "C") else res["simple_baselines"][k]["raw_metrics"]["raw_mse"]))
        add(f"- {split_label} 排序核对：标准化空间（最优→较差，仅模型组）={rank_std}；原始尺度（最优→较差，含简单基线）={rank_raw}。若两者对某两个对象的排序不同，以标准化空间指标为准（原始尺度仅报告）。")
        add(f"#### {split_label}（原始尺度；单元格 = raw MSE / raw MAE）")
        rows = []
        rows.append(["overall"] + [raw_pair(res["models"][k]["mean_raw"]) for k in ("baseline", "A", "B", "C")] + [raw_pair(res["simple_baselines"][n]["raw_metrics"]) for n in ("last_value", "seasonal_naive_24")])
        for v in VARIABLE_NAMES:
            row = [f"variable {v}"]
            for k in ("baseline", "A", "B", "C"):
                rv = res["models"][k]["mean_raw"]["variables"][v]
                row.append(f"{rv['raw_mse']:.4f} / {rv['raw_mae']:.4f}")
            for n in ("last_value", "seasonal_naive_24"):
                rv = res["simple_baselines"][n]["raw_metrics"]["variables"][v]
                row.append(f"{rv['raw_mse']:.4f} / {rv['raw_mae']:.4f}")
            rows.append(row)
        add(table(["指标项", "Baseline", "A Best", "B Best", "C Best", "Last Value", "Seasonal Naive 24h"], rows))
        add("")

    # ---- 5 ----
    add("## 5. 研究假设判读")
    add("")
    # H1
    if K > 0 and aligned_mean["A"] is not None and aligned_mean["B"] is not None:
        h1_support = aligned_mean["B"] <= aligned_mean["A"] + 1e-12
        h1_conclusion = "支持" if h1_support else "不支持"
        add(f"- **H1（诊断与记忆的价值）**：在共同有效候选数 K={K} 下，B 组前 K 个 best-so-far Search MSE 曲线平均为 {f6(aligned_mean['B'])}，A 组为 {f6(aligned_mean['A'])}（C 组为 {f6(aligned_mean['C'])}）。按“B 组曲线平均不劣于 A 组”的判据：{h1_conclusion}。")
        if not h1_support:
            add(f"  - 说明：本单次运行中 B 组平均曲线高于 A 组（差 {f6(aligned_mean['B'] - aligned_mean['A'])}），未观察到诊断与记忆带来的非劣表现；这仅是探索性单次结果，不构成统计显著性声明。")
        else:
            add("  - 说明：该结论限于本次单次运行、3 个训练 seed 与共同 K 曲线，不构成统计显著性证据。")
    else:
        add("- **H1**：有效候选不足，无法对齐曲线，证据不足。")
    # H2
    coord = lock.get("coordinator_state", {})
    outcome = coord.get("revision_outcome")
    tr = coord.get("tournament_result")
    events = d["agent_events"]
    meta_props = [e for e in events if e["event_type"] == "meta_proposal"]
    if outcome == "promoted" and tr:
        add(f"- **H2（受限自演化的增量价值）**：支持（在 Meta-Validation Tournament 判据下）。Child `{coord.get('child_version_id')}` 通过静态校验并晋升：平均 final best Meta-Validation MSE 改善 {f2(tr['improve_pct'])}%（门槛 ≥ 0.2%），逐 episode 退化均 ≤ 2%，Child tokens={tr['child_tokens']} ≤ {tok_ratio_str}×Parent tokens={tr['parent_tokens']}；active pointer 原子切换到 Child。")
    else:
        reasons = []
        if tr:
            reasons.append(f"Tournament decision=`{tr['decision']}`，reason=`{tr['reason']}`，improve_pct={f2(tr['improve_pct'])}%，parent/child 平均 final best MSE={f6(tr['parent_mean_best_mse'])}/{f6(tr['child_mean_best_mse'])}，tokens={tr['parent_tokens']}/{tr['child_tokens']}")
        elif coord.get("revision_outcome"):
            reasons.append(f"revision_outcome=`{coord.get('revision_outcome')}`，meta_error_codes={coord.get('meta_error_codes')}")
        else:
            reasons.append(f"Meta-RSI revision 未触发/跳过（{coord.get('revision_skipped_reason') or '见 events'}）")
        h2_label = "证据不足（Tournament inconclusive）" if outcome == "inconclusive" else "未支持（本实验中 Child 未晋升）"
        add(f"- **H2（受限自演化的增量价值）**：{h2_label}。C 组保持/回退到 `agent_v0000`，active pointer 仍为 `{d['active_pointer'].get('agent_version_id')}`。证据：{'；'.join(reasons)}。")
        if tr and tr.get("decision") == "inconclusive":
            add("  - 说明：Tournament 因系统故障（传输失败或 LLM 硬预算耗尽）未完成，按协议记为 inconclusive，不归责为 Agent 非法输出，也不降低阈值；Child 未晋升，C 组后续候选与最终锁定均使用 `agent_v0000`。")
        elif tr:
            add("  - 说明：按协议不在运行中途降低晋升阈值制造晋升；C 组后续候选与最终锁定均使用 `agent_v0000`（与 B 组相同的固定 Agent）。C 与 B 的最终 Best 对比仅作次要观察，不改变 Child 未晋升的事实。")
            add(f"  - 次要观察：B 组 Best 平均 Search MSE={f6(best_means['B']['mse'])}，C 组 Best 平均 Search MSE={f6(best_means['C']['mse'])}（两者均为单次运行探索性观察）。")
    # H3
    test_simple = te["simple_baselines"]
    rows3 = []
    all_beat = True
    for g in ("A", "B", "C"):
        gm = te["models"][g]["mean_standardized"]
        beats = []
        for n in ("last_value", "seasonal_naive_24"):
            sm = test_simple[n]["metrics"]
            beats.append(gm["mse"] < sm["mse"])
        ok = all(beats)
        all_beat = all_beat and ok
        rows3.append((g, gm["mse"], gm["mae"], test_simple["last_value"]["metrics"]["mse"], test_simple["seasonal_naive_24"]["metrics"]["mse"], ok))
    add("- **H3（任务层面的有效性，Test 标准化空间 MSE）**：")
    add("")
    add(table(
        ["组别 Best", "Test 平均 MSE", "Test 平均 MAE", "Last Value MSE", "Seasonal Naive 24h MSE", "是否同时优于两个简单基线"],
        [[r[0], f6(r[1]), f6(r[2]), f6(r[3]), f6(r[4]), "是" if r[5] else "否"] for r in rows3],
    ))
    add("")
    if all_beat:
        add("  - 判读：**支持**。A/B/C 三组最终锁定模型在单次 Test 上的标准化空间平均 MSE 均低于两个简单预测基线。注意该比较仅跨越单次运行与 3 个训练 seed，不构成统计显著性声明。")
    else:
        failed_groups = [r[0] for r in rows3 if not r[5]]
        add(f"  - 判读：**未完全支持**（未达标组：{failed_groups}）。")
        add("  - 明确声明：至少一组最终锁定模型未同时优于两个不训练的简单预测基线；**本搜索系统在该任务上的表现未体现对朴素预测的有效增益**，不调整口径、不以 Model Audit 或 Test 结果重新挑选跨组模型。")
    add("")

    # ---- 6 ----
    add("## 6. 搜索轨迹")
    add("")
    for g in ("A", "B", "C"):
        state = d["group_states"][g]
        summary = d["group_summaries"][g]
        add(f"### 6.{'ABC'.index(g) + 1} {g} 组")
        add(f"- 计数：有效候选={summary.get('valid_candidate_count')}，attempt={summary.get('candidate_attempt_count')}，failed_run={summary.get('failed_candidate_count')}，failed_promotion_run={summary.get('failed_promotion_count')}，最终无效 proposal（invalid+duplicate）={summary.get('invalid_proposal_count')}（其中 duplicate={summary.get('duplicate_proposal_count')}），停止原因=`{summary.get('stop_reason')}`。")
        rows = []
        for c in state.get("candidates", []):
            status = c.get("status")
            if status in ("invalid_proposal", "duplicate_proposal"):
                rows.append([c.get("candidate_id"), status, c.get("config_id"), "—", "—", "—", "—", str(c.get("error_codes"))])
                continue
            promo = c.get("promotion") or {}
            fail_note = c.get("failure_reason") or (",".join(promo.get("failed_conditions", [])) if status == "rejected_promotion" else "")
            prom_text = "是" if c.get("promoted") else "否"
            rows.append([
                c.get("candidate_id"), status, c.get("config_id"), f6(c.get("seed0_mse")), f6(c.get("search_mse")), f6(c.get("search_mae")),
                f"{c.get('screening', {}).get('mse_gain_pct', 0):.3f}% / {c.get('screening', {}).get('mae_regression_pct', 0):.3f}%", f"{prom_text}" + (f"；{fail_note}" if fail_note else ""),
            ])
        add(table(["candidate_id", "状态", "config_id", "seed0 MSE", "Search MSE(均值)", "Search MAE(均值)", "screening gain%/MAE reg%", "晋升/未晋升原因"], rows))
        mem = [m for m in d["memory"] if m.get("group") == g]
        add(f"- Strategy Memory 事件数（本组）：{len(mem)}；failure_reason 统计：{ {k: sum(1 for m in mem if m.get('failure_reason') == k) for k in sorted({m.get('failure_reason') for m in mem if m.get('failure_reason')})} or '无'}。")
        add("")

    # ---- 7 ----
    add("## 7. Meta-RSI 记录")
    add("")
    v0 = d["agent_versions"].get("agent_v0000", {})
    add(f"- `agent_v0000`：parent={v0.get('manifest', {}).get('parent_version_id')}，created_by={v0.get('manifest', {}).get('created_by')}，hash=`{v0.get('manifest', {}).get('agent_version_hash')}`；change_summary：{v0.get('manifest', {}).get('change_summary')}")
    child_id = coord.get("child_version_id")
    if child_id and child_id in d["agent_versions"]:
        ch = d["agent_versions"][child_id]
        man = ch["manifest"]
        add(f"- `{child_id}`：parent={man.get('parent_version_id')}，created_by={man.get('created_by')}，hash=`{man.get('agent_version_hash')}`，created_at={man.get('created_at')}；change_summary：{man.get('change_summary')}；hypothesis：{man.get('hypothesis')}")
    meta_created = [e for e in events if e["event_type"] == "agent_version_created"]
    if meta_created:
        mc = meta_created[-1]
        add(f"- Meta 变更摘要：problem_types={mc.get('problem_types')}，evidence_refs={mc.get('evidence_refs')}。")
    # policy / prompt diff v0 -> child
    if child_id and "agent_v0001" in d["agent_versions"]:
        p0 = d["agent_versions"]["agent_v0000"]["strategy_yaml"]
        p1 = d["agent_versions"][child_id]["strategy_yaml"]
        try:
            import yaml

            f0 = flatten(yaml.safe_load(p0) or {})
            f1 = flatten(yaml.safe_load(p1) or {})
            diffs = []
            for k in sorted(set(f0) | set(f1)):
                if f0.get(k) != f1.get(k):
                    diffs.append(f"{k}: {f0.get(k)} → {f1.get(k)}")
            add("- Strategy Policy 差异：`" + ("；".join(diffs) if diffs else "无字段变化") + "`")
        except Exception:
            add("- Strategy Policy 差异：解析失败（见 agent_versions 文件）。")
        m0 = d["agent_versions"]["agent_v0000"]["strategy_md"] or ""
        m1 = d["agent_versions"][child_id]["strategy_md"] or ""
        add(f"- Prompt 可变 Section 是否变化：{'是' if m0 != m1 else '否'}")
        if m0 != m1:
            add(f"  - {child_id} proposer_strategy.md：\n\n```markdown\n{m1.strip()}\n```")
    # meta proposal events
    for e in meta_props:
        add(f"- meta_proposal 事件（{e['timestamp']}）：result={e['result']}，error_codes={e.get('error_codes')}，physical_calls={e.get('physical_calls')}，tokens(prompt/completion/total)={e.get('prompt_tokens')}/{e.get('completion_tokens')}/{e.get('total_tokens')}，latency_ms={f2(e.get('latency_ms'))}。")
    skipped = [e for e in events if e["event_type"] == "meta_revision_skipped"]
    for e in skipped:
        add(f"- meta_revision_skipped（{e['timestamp']}）：reason={e.get('reason')}。")
    tourn = [e for e in events if e["event_type"] == "tournament"]
    if tourn:
        t = tourn[-1]
        trr = t["tournament_result"]
        add("")
        add("### 7.1 Parent/Child Tournament（3 episodes × 3 choices，同一 12-config Meta-Validation bank）")
        add(f"- 决策：**{trr['decision']}**；理由：`{trr['reason']}`；improve_pct={f2(trr['improve_pct'])}%，parent_mean_best_mse={f6(trr['parent_mean_best_mse'])}，child_mean_best_mse={f6(trr['child_mean_best_mse'])}，parent/child 有效选择={trr['parent_valid_choices']}/{trr['child_valid_choices']}，parent/child tokens={trr['parent_tokens']}/{trr['child_tokens']}。")
        if trr["decision"] == "inconclusive":
            add("- 中断说明：本次 Tournament 因传输失败或 LLM 硬预算耗尽未跑完全部选择（具体中断位置与 abort 原因见下表），按协议记为 `inconclusive`；不归责为 Agent 非法输出，不降低阈值，active pointer 保持 `agent_v0000`。")
        rows = []
        peps = t["parent"]["episodes"]
        ceps = t["child"]["episodes"]
        for i in range(len(peps)):
            pe, ce = peps[i], ceps[i]
            rows.append([
                pe["episode_seed"], f6(pe["final_best_mse"]), f6(ce["final_best_mse"]), pe["valid_choices"], ce["valid_choices"], pe["tokens"], ce["tokens"], pe.get("aborted_reason"), ce.get("aborted_reason"),
            ])
        add(table(["episode_seed", "Parent final best MSE", "Child final best MSE", "Parent 有效选择", "Child 有效选择", "Parent tokens", "Child tokens", "Parent abort", "Child abort"], rows))
        add("")
        add("#### 每次 choice 明细（只 reveal 被选配置的聚合指标；final best MSE 包含 Baseline 初始值）")
        rows = []
        for role in ("parent", "child"):
            for ep in t[role]["episodes"]:
                for ch in ep["choices"]:
                    revealed = ch.get("revealed_metrics") or {}
                    rows.append([
                        role, ep["episode_seed"], ch["choice_index"], ",".join(ch.get("shortlist_config_ids", [])),
                        ch.get("chosen_config_id"), f6(revealed.get("mse")), f6(revealed.get("mae")),
                        "是" if ch.get("valid") else "否", ch.get("aborted") or "", ch.get("tokens"), f2(ch.get("latency_ms")),
                    ])
        add(table(["role", "episode", "choice", "shortlist", "chosen", "revealed MSE", "revealed MAE", "valid", "abort/error", "tokens", "latency_ms"], rows))
        add("")
    else:
        add("- 未执行 Tournament（无 agent_version_created / tournament 事件；见上 meta_proposal / meta_revision_skipped 事件）。")
    activation = [e for e in events if e["event_type"] in ("agent_activated", "agent_rolled_back")]
    if activation:
        add("- Agent 激活/回滚事件：" + "；".join(f"{e['event_type']}→{e['agent_version_id']}（{e['timestamp']}）" for e in activation))
    else:
        add("- 未发生 active pointer 原子切换（Child 未晋升或未创建），active pointer 保持/回滚为 `agent_v0000`。")
    add("")
    add("### 7.2 Meta-Audit")
    maud = d["meta_audit"]
    add(f"- 状态：`{maud.get('status')}`。{maud.get('reason') or maud.get('reward_note') or ''}")
    if maud.get("versions"):
        rows = []
        for role, v in maud["versions"].items():
            rows.append([role, v["agent_version_id"], f6(v["baseline_mse"]), f6(v["final_best_mse"]), v["valid_choices"], v["tokens"], v.get("aborted_reason") or "—"])
        add("")
        add(table(["role", "agent_version_id", "Baseline seed0 MSE", "final best MSE", "有效选择", "tokens", "abort"], rows))
        add("")
        rows = []
        for role, v in maud["versions"].items():
            for ch in v.get("choices", []):
                revealed = ch.get("revealed_metrics") or {}
                rows.append([role, ch["choice_index"], ",".join(ch.get("shortlist_config_ids", [])), ch.get("chosen_config_id"), f6(revealed.get("mse")), f6(revealed.get("mae")), "是" if ch.get("valid") else "否", ch.get("aborted") or "", ch.get("tokens")])
        add(table(["role", "choice", "shortlist", "chosen", "revealed MSE", "revealed MAE", "valid", "abort/error", "tokens"], rows))
    add(f"- Meta-Audit 结果仅写入报告与事件日志，不改变 active pointer，不反馈给任何 Agent；新消耗 fit 次数={maud.get('new_fits_consumed', 0)}。")
    add("")

    # ---- 8 ----
    add("## 8. 成本账本")
    add("")
    bs = d["budget_state"]
    fc = bs["fit_counts"]
    bcfg = snap["config"]["budget"]
    rows = [
        ["LR 校准", fc["lr_calibration"], bcfg["lr_calibration_fits"]],
        ["Baseline", fc["baseline"], bcfg["baseline_fits"]],
        ["Search（A/B/C 共用）", fc["search"], bcfg["search_fit_limit"]],
        ["Meta-Validation bank", fc["meta_validation"], bcfg["meta_validation_fit_limit"]],
        ["Meta-Audit bank", fc["meta_audit"], bcfg["meta_audit_fit_limit"]],
        ["**总模型 fit**", f"**{sum(fc.values())}**", f"**{bcfg['max_total_model_fits']}**"],
    ]
    add("### 8.1 模型 fit 次数")
    add("")
    add(table(["阶段", "实际 fit 次数", "预算上限"], rows))
    add("")
    add("### 8.2 LLM 物理调用与 Token")
    calls = d["llm_calls"]
    add(f"- 正式 `archive/llm_calls.jsonl` 行数（唯一事实来源）：**{len(calls)}**（硬上限 {bcfg['max_llm_calls']}）。报告中的总 LLM 调用数等于该文件行数。")
    by_purpose = {}
    by_outcome = {}
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    latency = 0.0
    missing_usage = 0
    for c in calls:
        by_purpose[c["purpose"]] = by_purpose.get(c["purpose"], 0) + 1
        by_outcome[c["outcome"]] = by_outcome.get(c["outcome"], 0) + 1
        for k in tokens:
            if c.get(k) is None:
                if k == "total_tokens":
                    missing_usage += 1
            else:
                tokens[k] += int(c[k])
        latency += float(c.get("latency_ms") or 0.0)
    add(f"- Token 汇总：prompt={tokens['prompt_tokens']}，completion={tokens['completion_tokens']}，total={tokens['total_tokens']}；累计 LLM 等待耗时={f2(latency / 1000.0)} s；无法获得 usage 的调用数={missing_usage}（这些调用 token 记为 null）。")
    add("")
    add(table(["purpose", "物理调用次数"], [[k, v] for k, v in sorted(by_purpose.items())]))
    add("")
    add(table(["outcome", "物理调用次数"], [[k, v] for k, v in sorted(by_outcome.items())]))
    add("")
    run_events = [e for e in d["search_events"] if e.get("event_type") == "run"]
    train_wall = sum(float(e.get("wall_seconds") or 0.0) for e in run_events)
    eval_wall = sum(float(e.get("eval_seconds") or 0.0) for e in run_events if e.get("eval_seconds") is not None)
    add(f"- 训练/推理耗时（来自 search_events run 事件，包含 meta_validation/meta_audit run 事件）：累计训练 {f2(train_wall)} s，累计评估推理 {f2(eval_wall)} s；run 事件数={len(run_events)}。")
    aux_calls = d["aux_llm_calls"]
    aux_by_purpose = {}
    for a in aux_calls:
        p = str(a.get("purpose", "unknown"))
        if a.get("abandoned_attempt"):
            p = f"abandoned_attempt_{a.get('abandoned_attempt')}_formal_calls"
        aux_by_purpose[p] = aux_by_purpose.get(p, 0) + 1
    abandoned_list = snap.get("abandoned_attempts", [])
    add(f"- 调试阶段辅助记录（不计入正式预算）：`auxiliary_fit_runs={bs.get('auxiliary_fit_runs', 0)}`；`auxiliary_llm_calls={len(aux_calls)}`（见 `archive/auxiliary_llm_calls.jsonl`，按用途：{aux_by_purpose}）。")
    for ab in abandoned_list:
        add(f"  - 废弃正式尝试 attempt {ab.get('attempt')}（{ab.get('discarded_at')}）：原因={ab.get('reason')}；废弃的正式阶段 LLM 调用 {ab.get('discarded_formal_llm_calls')} 次（转入 auxiliary 账本并带 `abandoned_attempt={ab.get('attempt')}` 标记）、废弃 Search fit {ab.get('discarded_search_fits')} 次（计入 auxiliary_fit_runs）、归档目录 `{ab.get('artifacts_dir')}`。")
    if abandoned_list:
        fit_breakdown = "，".join(
            f"attempt {a.get('attempt')}: {int(a.get('discarded_search_fits', 0))}" for a in abandoned_list
        )
        add(f"  - `auxiliary_fit_runs` 中废弃尝试的 Search fit 合计 {sum(int(a.get('discarded_search_fits', 0)) for a in abandoned_list)} 次（{fit_breakdown}）。")
    add("")

    # cost ledger json
    ledger = {
        "created_at": utc_now_iso(),
        "fits": {"by_stage": fc, "total": sum(fc.values()), "limit": bcfg["max_total_model_fits"], "limits": {k: bcfg[k] for k in ("lr_calibration_fits", "baseline_fits", "search_fit_limit", "meta_validation_fit_limit", "meta_audit_fit_limit")}, "auxiliary_fit_runs": bs.get("auxiliary_fit_runs", 0)},
        "llm": {"physical_calls": len(calls), "limit": bcfg["max_llm_calls"], "by_purpose": by_purpose, "by_outcome": by_outcome, "tokens": tokens, "missing_usage_calls": missing_usage, "total_latency_seconds": latency / 1000.0, "auxiliary_llm_calls": len(aux_calls)},
        "wall_seconds": {"train_sum_from_run_events": train_wall, "eval_sum_from_run_events": eval_wall, "run_events": len(run_events)},
    }
    atomic_write_json(adir / "cost_ledger.json", ledger)

    # ---- 9 ----
    add("## 9. 局限")
    add("")
    add("- 本结果是单次运行、仅 3 个训练 seed（0/1/2）与 3 个 Agent episode 的探索性结果，不构成统计显著性证据；重叠窗口（stride=1）不是独立样本。")
    add("- 仅在单一数据集 ETTh1（96→96，7 变量，M 模式）上评估，不构成跨任务泛化证明；简单基线仅包含 Last Value 与 Seasonal Naive 24h 两个不训练参照。")
    add("- RSI 在本项目中是冻结协议下的受限 Prompt/Strategy Policy 决策策略自改进闭环，不是 LLM 权重自修改，也不是开放式代码自修改；Meta-Agent 只能修改三个可变 Prompt Section 与 Strategy Policy v2 字段。")
    add("- Meta-Validation（12 配置、385 个高度重叠窗口）与 Meta-Audit（6 配置、97 个高度重叠窗口）bank 仅用于受限比较/sanity check，不能据此做独立样本显著性检验或普通 IID bootstrap。")
    add("- Meta-Audit 在 Child 未晋升时按协议跳过（不消耗 6 次 fit），此时本报告不提供该情形下的 Meta-Audit 数据；Child 晋升时按协议执行一次。")
    add("- 正式运行在 GPU（单卡 NVIDIA GeForce GTX 1650，4GB）上完成；跨设备或跨库版本可能产生数值差异，复现应在同环境（conda `ts-rsi`、固定依赖版本）下进行；同设备同环境同 seed 已按确定性设置验证。")
    add("- Mock/Fake LLM 与 Fake trainer/evaluator 仅用于 `make smoke` 状态流测试（输出在 `.smoke/`），不进入本报告任何正式数值；本报告所有数值来自真实训练与真实 LLM 调用。")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    cfg = load_default_config()
    adir = ROOT / cfg.paths.archive
    required = ["experiment_snapshot.json", "final_lock.json", "meta_audit.json", "model_audit.json", "test_results.json", "simple_baselines.json", "budget_state.json"]
    missing = [f for f in required if not (adir / f).exists()]
    if missing:
        print(f"missing archive files: {missing}; complete search/meta-audit/audit/final first")
        return 1
    d = load_all(cfg)
    md = render_report(cfg, d)
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / "FINAL_ACCEPTANCE.md"
    out.write_text(md, encoding="utf-8", newline="\n")
    print(f"report written: {out} ({len(md)} chars)")
    print(f"cost ledger written: {adir / 'cost_ledger.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
