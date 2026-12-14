# HF MFU 优化

```bash
./run.sh /path/to/new-output [/path/to/source]
```

启动脚本在 `hzk-1201` 设置 Python 与依赖路径。默认源码为 `/home/hzk/rsi-1130/hyper-parallel`，输出目录必须是新目录，并与源码目录分开。任务参数和约束正文统一保存在 `task.json`，约束正文的字段名为 `constraints`，`constraints_file` 保留原始输入路径。

## 运行时目录

```text
<output>/
├── task.json
├── precision/
│   ├── adapter.py
│   ├── plan.json
│   ├── stages.json
│   ├── BLOCKED.md                    # 有阻塞时生成
│   ├── evidence/                     # S0–S3 的报告和证据
│   └── source/                       # 精度对齐后的候选源码
├── chat/<session_id>/
│   ├── prompt.md
│   ├── chat.jsonl
│   ├── stderr.log
│   ├── delivery.json
│   └── outputs/
└── performance/
    ├── run/                          # 首次 Co-RSI Run
    │   ├── prices.yaml               # Co-RSI 计费快照
    │   ├── executions/
    │   ├── snapshots/
    │   ├── evaluations/
    │   ├── target-outputs/
    │   ├── grading-evidence/         # 评分器通过 Co-RSI 归档的清单和精度报告
    │   └── logs/runtime.log
    └── benchmark/<execution_id>/    # 每次评测一个目录
        ├── request.json
        ├── evidence.json             # 内含 split，Train 在此登记 profile 文件
        └── precision.json            # Val 或 Test 的精度报告

```

精度阶段在 `precision/` 调用一次 Codex，按 [HF 模型嵌入技能](../../../.agent/skills/hf-model-integration/SKILL.md) 的 S0–S3 修改 `precision/source/`。控制器检查计划、阶段清单和证据文件，通过后把源码副本和计划交给性能 Run。

`EvaluationPlan` 生成填写样例并嵌入精度提示词。Agent 把填好的计划写入 `precision/plan.json`，供控制器读成计划对象。数据模型校验执行依赖的字段，并保留额外的 JSON 字段。`PerformanceRecipe` 直接构建 Co-RSI 配方。

## Agent 调用协议

精度准备、诊断和优化共用 `agent.py`。精度准备使用 Co-RSI 生成的 Agent 命令，并通过标准输入传入完整提示词。诊断和优化由 Co-RSI 提供后端参数和提示词文件。工作目录由调用方指定，Python、依赖和网络环境由启动环境提供。

| 角色 | 交付 | 校验 |
|---|---|---|
| `prepare` | S0–S3 报告、执行适配器、计划和阶段清单。 | 精度入口检查阻塞标记、计划字段、四个阶段的主报告和清单引用。 |
| `diagnose` | `.diagnosis/REPORT.md`。 | 调用层要求报告存在；Co-RSI 校验诊断交付及工作区改动。 |
| `optimize` | 修改允许范围内的候选源码或配方。 | Co-RSI 校验可编辑范围、变更和候选快照；无改动由搜索编排记录。 |

所有 Agent 调用统一写入 `<output>/chat/<session_id>/`，由交付记录中的 `role` 标识精度、诊断或优化。每次会话包含以下记录。

- `prompt.md` 保存实际输入。
- `chat.jsonl` 保存事件流，重连事件标记为 `transport.retry`，调用方仍检查退出状态和终态。
- `stderr.log` 保存 Agent 和执行入口的标准错误。
- `delivery.json` 保存 `session_id`、`role`、`exit_code` 和 `files`。每条文件记录包含相对工作区的 `path` 和 `operation`，操作为 `add`、`modify` 或 `delete`。修改检查比较文件内容和模式位。新增或修改的普通文件另有 `artifact` 指向本次调用的 `outputs/`。所有阶段统一保存交付文件副本。进程被强制中止时可能只有部分归档。

精度 Agent 在 `precision/` 工作，直接写入适配器、计划、阶段清单和 `evidence/`，候选源码位于 `precision/source/`。诊断和优化产物按 Co-RSI 的执行记录和源码快照归档。

## 性能 Run 内部流程

| 步骤 | 文件传递和判定 |
|---|---|
| 准备 | 从精度源码建立根快照。Benchmark 将 `task.json` 和已校验的精度计划登记到各 split。性能评测直接执行 `precision/adapter.py`，运行及恢复期间须保留该文件的原始内容。 |
| 基线 Val | 从根快照运行 Val。精度或评测失败时停止，成功时作为同条件比较的起点。MFU 达标时立即执行完整验收；验收失败仍保留基线继续优化。 |
| 父版本与 Train | 选择保留版本中的最佳父版本。有相同父版本和任务批次的有效 profile 时复用；若原始文件已清理，则重新采集。源码快照本身应保留，缺失快照无法重跑训练。 |
| Diagnose / Optimize | 诊断读取 Train 的 profile 反馈，交付 `.diagnosis/REPORT.md`。优化读取诊断并修改候选。Co-RSI 校验交付范围，保存修改清单并登记候选快照。Agent 单轮失败由 Co-RSI 记录，后续轮次仍可继续。 |
| Filter / Gate | 资源过滤通过后运行候选 Val，并与父版本已归档的 Val 比较；严格提升才晋级。先提交晋级记录，Val 达标时立即尝试完整验收，避免完整验收耗尽预算时丢失候选的提升。 |
| 完整验收 | 以 `split=val`、`verification=true` 按 Test 标准运行。执行或精度失败、MFU 未达标时继续优化，有 Val 提升的候选仍可晋级。保留版本通过完整验收后结束优化，直接使用这次验收记录。 |
| 最终 Test | 仅配置时间预算时，在搜索结束后审计 Val 选出的版本。配置 MFU 目标时，成功结果关联已完成的完整验收记录。 |

完整验收的普通执行失败、精度失败或超时记为未通过。配置错误和共享执行设施错误继续向上传播，已提交的晋级记录保留。恢复时会重新经过晋级后的处理入口，补齐中断前尚未记录结果的验收。

所有阶段共用入口的计时起点。配置 MFU 目标时，搜索和完整验收共用剩余预算，预算用尽前必须有保留版本通过验收。仅配置时间预算时，预留剩余时间的 10% 给最终 Test，最多预留 300 秒。没有显式预算时，单阶段超时为 7 天。

```python
from main import optimize_performance, optimize_precision


def run_after_task_archive(task, started):
    precision = optimize_precision(task, started)
    return optimize_performance(task, precision, started)
```

性能请求顶层包含 `snapshot_id`、`task_id`、`content_id`、`repetition`、`seed`、`public_input`、`execution_input`。普通任务 ID 为 `train`、`val`、`test`。完整验收任务 ID 为 `val-verification`，`split` 为 `val`，公开输入带有 `verification=true`。`public_input` 还包含解析后的 `task`、`plan`、`alignment=false` 和 `evidence_root`。生成产物时，用 `session_id` 查 Agent 提示词和修改清单，用 `snapshot_id` 查源码，用 Co-RSI 的 `execution_id` 查本次测量。

## 适配器与证据

Co-RSI 以候选快照为工作目录执行 `precision/adapter.py`。适配器从 stdin 读取 `snapshot_id` 和 `public_input`（含 `task`、`split`、`evidence_root`、`alignment` 和 `plan`），使用候选源码与指定训练依赖运行。从环境变量 `CORSI_EXECUTION_ID` 读取 Co-RSI 为本次评测执行分配的标识。在 `evidence_root/<execution_id>/` 写 `request.json` 和 `evidence.json`，标准输出返回包含 `execution_id` 的 JSON 对象。证据须含 `split`、`execution_id`、`snapshot_id`、`workload`（`gbs`、`mbs`、`seq`）、`world_size`、`engaged`、逐 rank 完成状态及每步微批哈希，并以 `artifacts=[{path,sha256}]` 登记请求、日志、原始记录和报告。`path` 相对于本次执行目录。固定初始权重、优化器、输入、掩码和标签，参考与候选均禁用 eager。缺失证据标记 BLOCKED。

Co-RSI 允许通过 `evaluation.repetitions` 对同一个任务执行多次，默认值是 `1`。同一 split 的每次执行各有 `execution_id`，执行请求和评测记录同时保存 `repetition`。同一次执行中的训练步数由计划和 split 决定。

评分器在 `performance/benchmark/` 校验原始文件的摘要，并对照框架请求校验已归档的 `request.json`。通过 Co-RSI 的评分工件接口将请求、`evidence.json` 和适用的 `precision.json` 写入该 Run 的 `grading-evidence/`。Train 的反馈保留原始 profile 的位置，供诊断和复用。外部适配器在执行前及评分时核对登记的 SHA-256。


### 精度对齐

精度准备直接调用 Codex。按 HF 模型嵌入技能执行 S0–S3，归档迁移规格、released-layout pin、单节点原生 HF bitwise parity 和 smoke loss。S3 仅验证 S0 推荐的并行配置，并归档精度报告。性能调试采用其他并行配置时，由对应候选通过 Co-RSI 的精度评测。使用 `precision/stages.json` 登记各阶段的状态和证据，清单中的证据路径相对于 `precision/`。控制器校验交付后再启动性能 Run。

### 性能评测

| Split | 运行与归档 |
|---|---|
| Train | warmup 后采集至少两步实际 profile。提交各 rank 的 `profiled_steps`、`profile_artifacts` 和不超过 64 KiB 的 `profile_summary`，覆盖热点、形状、dtype、调用位置、最慢 rank、关键路径、通信、空闲及 Host 开销，缺失项标为 unknown。 |
| Val | 单次三步，首步比较精度，第 2、3 步计时，不启用 profiler。 |
| Val 完整验收 | 设置 `verification=true`，独立按 Test 的完整步数和精度标准执行，证据记录同一标志。 |
| Test | 从相同初始状态独立跑 `final_steps`，每步比较精度并计时，禁用 profiler。至少 10 步，完整 mfu-riser 验收至少 20 步。 |

Val/Test 按精度技能与计划容差检查 loss、裁剪前 FP32 global grad norm、初始状态、学习率及输入哈希。将判定器输出保存为执行目录下的 `precision.json`，状态须为 PASS。提交 `profiler_during_timing=false`、`timed_steps` 和各步最慢 rank 的 `step_seconds`。计时覆盖完整更新、优化器和同步，精度比较及日志导出在计时外，并归档逐 rank 原始计时。

`ranks` 为长度等于 `world_size` 的列表。每项包含 `rank`、`completed`、按步号字符串分组的 `microbatch_hashes`，计时任务另含按步号字符串分组的 `step_seconds`。评分器检查 rank 完整性、输入哈希覆盖和全局耗时与最慢 rank 的一致性。

`precision.json` 的 `checked_steps` 列出精度检查步骤，`tolerances` 包含计划要求的 `loss_rtol` 和 `grad_norm_rtol`。`checks` 包含实际比较得到的 `loss`、`grad_norm`、`initial_state`、`learning_rate` 和 `input_hashes` 五项布尔结果，全部为真才能验收。普通 Val 覆盖第 1 步，Test 与完整验收覆盖全部步骤。

完整验收使用 `full-verification:<snapshot_id>` 作为 Co-RSI 评测键，绑定独立的任务内容身份和冻结的评测条件。成功与失败结果均可在恢复时复用。最终结果中的 `selected_evaluation` 指向短测 Val，`acceptance_evaluation` 指向完整验收。

`independent_work` 记录 `convention="causal_useful_training"`、`global_model_flops`、`global_model_tokens`、`derivation` 和 `derived_from_reported_mfu=false`。按实际架构及因果键计算每步固定有效工作量，排除 padding、重计算和额外优化器工作。工作量不固定则 BLOCKED。峰值使用实际设备、dtype 和 dense/per-die 口径，计划须附来源及估算限制。宿主用最慢 rank 步耗时的均值算 MFU。
