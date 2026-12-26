# TS-RSI：面向时间序列预测的受限自我改进闭环系统

本仓库是《深度学习》课程研究论文 **《时间序列预测的受限自我改进闭环系统研究》** 的完整复现代码。系统面向多变量时间序列预测（ETTh1 96→96）任务，实现了一个在**冻结协议**下运行、对象受限、全程可审计的递归自我改进（Recursive Self-Improvement, RSI）最小闭环。

> 本项目中 RSI 的边界：被改进的对象是候选提议 Agent 的三个可变 Prompt Section（`DIAGNOSIS_GUIDANCE`、`MEMORY_GUIDANCE`、`EXPLORATION_GUIDANCE`）与 `strategy.yaml`（Strategy Policy v2），**不修改 LLM 权重，也不修改训练代码、评估脚本、数据切分或选择阈值**。每次策略自演化都必须经过独立的封存验证集锦标赛与 Token 成本约束验证。

## 1. 三组对照实验设计

| 组别 | 名称 | 行为与约束 |
|---|---|---|
| **A 组** | Random Search | 固定种子 `42` 打乱主搜索池后顺序选择配置训练；不调用 LLM，不读取诊断与记忆 |
| **B 组** | 固定 LLM Proposer | 全程固定使用初始版本 `agent_v0000`；Policy Engine 提供 3 个候选的 shortlist、误差诊断与检索记忆，LLM 从中选 1 个 |
| **C 组** | 受限自演化 Proposer | 初始同样使用 `agent_v0000`；在完成第 2 个有效候选并写入记忆后触发**唯一一次** Meta-Agent 修订（最多生成 `agent_v0001`），经静态校验与父子锦标赛决定是否原子切换激活版本；最多修订一次，不创建 `agent_v0002` |

三组共用同一套不可变协议：
- **任务与数据**：`data_private/ETTh1.csv` 前 14400 行，7 个变量（M 模式），输入 96 步预测未来 96 步；StandardScaler 只在 Train `[0, 8640)` 上 fit。
- **切分与 Embargo**：Train `[0,8640)`、Search `[8640,9840)`、Meta-Validation `[9936,10416)`、Meta-Audit `[10512,10704)`、Model Audit `[10800,11520)`、Test `[11520,14400)`；相邻评估区间之间保留 96 步 Embargo（Embargo 不作为评估目标，后续区间输入窗口允许读取历史观测）。
- **候选空间**：72 个模型配置（`moving_avg`×`individual`×`norm_mode`×`residual_mlp_hidden`），Baseline 固定为 `ma25_ind0_none_mlp0`（纯 DLinear）。其余 71 个配置划分为 12 个 Meta-Validation bank、6 个 Meta-Audit bank 与 53 个主搜索池，互斥且不含 Baseline。所有模型前向顺序统一为：输入归一化 → 移动平均分解 → DLinear 趋势/季节分支 + 季节项残差 MLP → 单次逆归一化。
- **训练协议**：Adam、`batch_size=32`、10 epochs、MSE loss、无 early stopping / scheduler；学习率由独立校准固定为 `0.001`；训练种子 `seeds=[0, 1, 2]`；开启确定性算法、关闭 TF32 与 AMP。

### 筛选与晋升阈值（冻结）

| 环节 | 通过条件 |
|---|---|
| Seed-0 screening | 相对当前 Best 的 seed-0 Search MSE 改善 ≥ 0.5%，MAE 退化 ≤ 1%（通过后才训练 seed 1、2） |
| 三 seed 晋升 | 三 seed 平均 MSE 改善 ≥ 0.5%，MAE 退化 ≤ 1%，至少 2 个 seed 的 MSE 严格更优，任一 horizon group 退化 ≤ 10% |
| 停止条件 | 每组达到 6 个有效候选，或达到 8 次 attempt，或 B/C 组达到 3 个最终无效 proposal，或预算耗尽 |
| Agent 锦标赛晋升 | 3 episodes × 3 choices；双方均 9/9 有效选择；Child 平均 final best MSE 改善 ≥ 0.2%；单 episode 退化 ≤ 2%；**Child 总 Token ≤ 1.5 × Parent 总 Token** |
| 预算硬上限 | 总模型 fit ≤ 96 次，物理 LLM 调用 ≤ 100 次 |

## 2. 仓库目录结构

```text
├── configs/experiment.yaml         # 唯一事实来源：冻结协议配置
├── prompts/                        # 不可变铁律、初始 Proposer 策略、Meta-Agent 核心提示词
├── schemas/                        # Proposer 输出与 Strategy Policy 的 JSON Schema
├── templates/                      # 初始 strategy.yaml 与协议配置模板
├── common/                         # 原子写文件、SHA-256、JSONL 事件与快照工具
├── evaluator/                      # 数据切分、Embargo、Scaler、指标与简单基线评估
├── pipeline/                       # DLinear 家族模型定义、确定性训练与 checkpoint 管理
├── loop/                           # 配置空间与 12/6/53 分池、Policy Engine、Proposer 校验、Selector、搜索状态机
├── meta_rsi/                       # Meta-Agent 静态校验、不可变版本库、父子锦标赛、Meta-RSI 协调器
├── llm/                            # OpenAI 兼容接口适配器与物理调用账本
├── scripts/                        # 各阶段 CLI 入口（与 Makefile 目标一一对应）
├── tests/                          # pytest 单元与状态机测试（152 个用例，fixtures/ 为自带测试样例）
├── data_private/ETTh1.csv          # 公开 ETTh1 数据集快照（用于离线数据校验与训练）
├── Makefile                        # 命令入口汇总
└── requirements.txt
```

**运行产物目录（默认不入库）**：正式运行会在本地自动创建 `archive/`（事件日志、预算账本、checkpoint、锁定文件）、`agent_versions/`（版本库与 `active_agent.json`）和 `reports/`（自动生成的 `FINAL_ACCEPTANCE.md` 与成本账本）。初始版本 `agent_v0000` 和激活指针在首次搜索前由 `scripts/search.py` 根据 `templates/initial_strategy.yaml` 与 `prompts/initial_proposer_strategy.md` 自动创建，无需手工准备。

## 3. 环境准备

- 推荐 conda 环境名 `ts-rsi`：Python 3.10、PyTorch（实验使用 2.5.1+cu121，CUDA 12.1）、numpy、pandas、scikit-learn、PyYAML、jsonschema、pytest（依赖版本见 `requirements.txt`）。
- 完整训练与搜索需要支持 CUDA 的 GPU（`scripts/setup_check.py` 会检查 `torch.cuda.is_available()` 与冻结文件完整性）。
- 单元测试与 `smoke` 状态流测试使用 Fake LLM / Fake trainer，不消耗真实 LLM 调用，也不写入正式 `archive/`。

## 4. LLM 接口配置

系统通过 OpenAI 兼容接口调用大语言模型。正式实验使用的模型为 **DeepSeekV4.1 Flash 1214**（推理模型，开启思考模式），冻结调用参数为 `temperature=0.0`、`max_output_tokens=131072`、`timeout_seconds=1800`、`enable_thinking=true`。

凭证通过以下任一方式提供（**请勿将真实密钥提交到仓库**，`.gitignore` 已忽略）：

1. 设置环境变量（优先级最高）：
   - `TS_RSI_BASE_URL`：OpenAI 兼容接口的基础地址（通常以 `/v1` 结尾）
   - `TS_RSI_API_KEY`：接口密钥
   - `TS_RSI_MODEL_ID`：模型标识
2. 或在项目根目录创建未跟踪的 `LLM.env` 文件，内容格式：
   ```text
   BASE_URL=你的接口基础地址
   API_KEY=你的接口密钥
   MODEL_ID=你的模型标识
   ```

## 5. 快速验证（不需要 LLM 接口）

```bash
# 1. 环境检查（验证 ts-rsi 环境、Python 3.10、依赖、GPU 与冻结文件）
conda run -n ts-rsi python scripts/setup_check.py

# 2. 单元测试（预期 152 passed）
conda run -n ts-rsi python -m pytest tests -q

# 3. 离线状态流冒烟测试（Fake LLM + Fake trainer/evaluator，仅写 .smoke/，输出 SMOKE OK）
conda run -n ts-rsi python scripts/smoke.py
```

Windows 未安装 GNU `make` 时，直接运行上述等效 `python scripts/<名称>.py` 命令即可；有 `make` 的环境也可使用 `make setup` / `make test` / `make smoke`。

## 6. 完整正式复现流程

正式运行需要真实 LLM 接口与 CUDA GPU，请**严格按以下顺序执行**（前一阶段成功后方可进入下一阶段）：

| 顺序 | 命令（conda run -n ts-rsi python ...） | make 目标 | 说明 |
|---|---|---|---|
| 1 | `python scripts/setup_check.py` | `make setup` | 环境与冻结文件检查 |
| 2 | `python scripts/data_check.py` | `make data-check` | 数据 SHA-256、窗口数、Embargo 与 Scaler 校验，生成阶段快照 |
| 3 | `python scripts/calibrate_lr.py` | `make calibrate-lr` | 独立学习率校准（3 次 fit），选定 0.001 |
| 4 | `python scripts/baseline.py` | `make baseline` | 训练 Baseline 三 seed 并 Profiling（3 次 fit） |
| 5 | `python scripts/prepare_meta_bank.py` | `make prepare-meta-bank` | 训练并封存 12 个 Meta-Validation bank 模型（12 次 fit） |
| 6 | `python scripts/search.py` | `make search` | 冻结快照哈希，依次运行 A、B、C 组搜索（含一次 Meta 修订与锦标赛），写入 `final_lock.json` |
| 7 | `python scripts/meta_audit.py` | `make meta-audit` | 若 Child 已晋升则训练 6 个 Meta-Audit bank 并做一次保留检查；未晋升则按协议跳过（0 次 fit） |
| 8 | `python scripts/audit.py` | `make audit` | 锁定后的 Model Audit 与简单基线评估（不改变任何 Best） |
| 9 | `python scripts/final_test.py` | `make final` | **单次 Test 评估**：只在最终锁定后运行一次，重复执行会被运行锁拒绝 |
| 10 | `python scripts/report.py` | `make report` | 自动汇总生成 `reports/FINAL_ACCEPTANCE.md` 与 `archive/cost_ledger.json` |

注意事项：
- 搜索过程支持断点恢复（读取 `archive/state/group_*.json` 与已写 run 记录复用 checkpoint，不重复训练）。
- 若要**从零重新做一次全新正式实验**，请先自行备份并清空本地生成的 `archive/`、`agent_versions/` 和 `reports/` 目录后再按顺序运行；切勿在保留旧 `final_lock.json` / `test_results.json` 的情况下重跑锁定后阶段。
- 所有指标选择与晋升均使用只在 Train 上 fit 的标准化空间 MSE/MAE；原始尺度指标只出现在报告中，不参与选择。Test 结果仅用于报告，不回传给任何 Agent。

## 7. 正式实验结果汇总

以下结果来自一次完整正式运行（ETTh1 96→96，提议模型 DeepSeekV4.1 Flash 1214，协议阈值如第 1 节）。所有选择均由程序自动统计，详细逐项数据可在按第 6 节复现后由 `scripts/report.py` 生成。

### 7.1 三组锁定结果与单次 Test

Baseline 为 `ma25_ind0_none_mlp0`（Search 三 seed 平均 MSE = 0.704486，MAE = 0.573888，seed-0 MSE = 0.706803）。三组都正常达到 6 个有效候选后停止（`target_valid_candidates_reached`），无组因预算耗尽提前中止；三组均没有候选通过三 seed 晋升门槛，最终锁定的 Best 均为 Baseline：

| 模型 / 组别 | Search 平均 MSE | Model Audit 平均 MSE | Test 平均 MSE（标准化） | Test 平均 MAE（标准化） | Test 原始尺度 MSE（仅报告） |
|---|---|---|---|---|---|
| Baseline / A Best / B Best / C Best | 0.704486 | 0.581817 | 0.385578 | 0.397556 | 8.5920 |
| Last Value（不训练基线） | 1.749488 | 1.148781 | 1.294371 | 0.713181 | 31.2160 |
| Seasonal Naive 24h（不训练基线） | 0.861198 | 0.722341 | 0.512225 | 0.433303 | 10.3825 |

三组 Test 标准化 MSE 均显著低于两个简单预测基线，**H3 获支持**（该结论反映强基线框架本身有效，不表示搜索找到了优于 Baseline 的新模型）。

### 7.2 Best-so-far 曲线与 H1

按前 K=6 个有效候选的 seed-0 best-so-far Search MSE 对齐（初始值 Baseline seed-0 = 0.706803）：

| 有效候选序号 k | A 组（随机） | B 组（固定 LLM） | C 组（自演化组） |
|---|---|---|---|
| 1 | 0.706803 | 0.706803 | 0.701155 |
| 2 | 0.706803 | 0.706803 | 0.701155 |
| 3 | 0.706803 | 0.706803 | 0.701155 |
| 4 | 0.704949 | 0.701412 | 0.701155 |
| 5 | 0.704356 | 0.701412 | 0.701155 |
| 6 | 0.704356 | 0.701412 | 0.701155 |
| **前 K 平均** | **0.705678** | **0.704108** | **0.701155** |

- B 组前 K 平均曲线（0.704108）优于 A 组（0.705678），**H1 获支持**。
- 曲线更好但未晋升的典型例子：B 组第 4 候选 `ma13_ind1_none_mlp0`（seed-0 MSE 0.701412，三 seed 均值 0.709347）和 C 组首候选 `ma13_ind1_none_mlp64`（seed-0 MSE 0.701155，三 seed 均值 0.707950）都通过了 seed-0 筛选，但因三 seed 平均 MSE 高于 Baseline 被 `mean_mse_gain` 拒绝，体现了跨 seed 稳定性门槛的过滤作用。

### 7.3 Meta-RSI 锦标赛、Meta-Audit 与 H2

C 组前 2 个有效候选未提升 Best 后，Meta-Agent 提出子版本 `agent_v0001`：候选池模式 `diverse → best_neighbor`，探索比例 `0.5 → 0.35`，`h73_96` 权重 `0.40 → 0.45`、`h25_48` 权重 `0.20 → 0.15`，`variable_top_k` `3 → 4`，记忆检索模式改为 `coverage`（`top_k` 5 → 4），并改写三个可变 Prompt Section（强化指标化诊断与校准核对、显式 `memory_refs` 引用与区分两类拒绝原因、保留适度探索的 best-neighbor 探测）。子代一次通过静态校验，锦标赛结果如下：

| Episode | Parent 最终 best MSE | Child 最终 best MSE | Parent Token | Child Token | 有效选择（P/C） |
|---|---|---|---|---|---|
| 101 | 1.081148 | 1.077862 | 11050 | 18504 | 3/3 |
| 202 | 1.083111 | 1.078620 | 11972 | 14781 | 3/3 |
| 303 | 1.083111 | 1.083111 | 10836 | 14779 | 3/3 |
| **平均/合计** | **1.082457** | **1.079864** | **33858** | **48064** | **9/9** |

- 子代平均 final best MSE 改善约 **0.24%**（≥ 0.2% 门槛），无单 episode 退化；Child Token 为 Parent 的约 **1.42 倍**（低于 **1.5 倍**上限 50787）。四项条件全部满足，决策为 **promoted**，系统原子切换 `active_agent.json` 至 `agent_v0001`。
- 晋升后的实际使用与代理外推表现：C 组第 3–6 个候选均由 `agent_v0001` 提出（全程无效提议为 0），但 4 个候选均未通过 seed-0 筛选（最好的 `ma13_ind0_none_mlp0` seed-0 MSE 为 0.704949，增益 0.262% 低于 0.5%）。随后的 **Meta-Audit**（6 配置 bank，1 episode × 3 choices）正常执行，父模板与子代的 final best MSE 均为 Baseline 初始值 **0.328469**（有效选择均 3/3，Token 分别为 17017 与 19300），子代未在独立小池上复现锦标赛收益。
- **H2 判读**：按照预注册的“通过锦标赛收益、稳定性与 Token 成本门槛并晋升”判据，**H2 在锦标赛验证判据下获得支持**（策略层自改进有效并实际部署到后续搜索）；但在当前预算、候选池与剩余轮次内，**该策略层收益未能转化为 Search 上超越 Baseline 的新模型**，这也是论文重点讨论的代理指标与最终任务指标之间的边界。

### 7.4 正式成本账本

| 项目 | 实际消耗 / 上限 |
|---|---|
| 模型 fit（LR 校准 3 + Baseline 3 + Search 22 + Meta-Validation bank 12 + Meta-Audit bank 6） | **46 / 96** |
| 物理 LLM 调用（37 次直接成功，2 次 invalid_schema 经 1 次修复后成功，无网络失败） | **39 / 100** |
| Token 总量（提示 121684 + 生成 53574） | **175258** |
| LLM 累计等待耗时 | 331.91 s |
| 模型训练累计耗时 / 累计评估推理耗时 | 511.40 s / 1.61 s |

## 8. 局限与边界声明

- 本实验为单一 ETTh1 数据集、单一 96→96 预测长度、一次正式运行、3 个训练 seed 与有限锦标赛 episode 的探索性结果，重叠窗口不是独立样本，**不构成统计显著性声明，也不证明跨任务泛化**。
- 系统属于**受限的 Prompt / Strategy Policy 层自我改进闭环**，不是 LLM 权重自修改，也不是开放式代码自修改。
- Meta-Validation（12 配置、385 个重叠窗口）与 Meta-Audit（6 配置、97 个重叠窗口）规模较小，锦标赛每次仅 reveal 所选配置的聚合指标，小池代理收益存在方差，不应直接等同于主搜索池最终模型收益。
- 本系统仅在课程研究的复现实验语境下评估模型选择闭环；若需实际复现，请使用固定依赖版本并保证 GPU 确定性设置一致。
