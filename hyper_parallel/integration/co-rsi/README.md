# HF MFU 优化

```bash
./run.sh /path/to/new-output [/path/to/source]
```

启动脚本在 `hzk-1201` 设置 Python 与依赖路径。默认源码为 `/home/hzk/rsi-1130/hyper-parallel`，输出目录必须是新目录，并与源码目录分开。任务参数和约束正文统一保存在 `task.json`，约束正文的字段名为 `constraints`，`constraints_file` 保留原始输入路径。

## 运行时目录

```text
<output>/
├── task.json
├── prec/
│   ├── adapter.py
│   ├── plan.json
│   ├── stages.json
│   ├── BLOCKED.md                    # 有阻塞时生成
│   ├── chat.jsonl
│   ├── stderr.log
│   ├── prompts/<session_id>/
│   │   ├── prompt.md
│   │   ├── chat.jsonl
│   │   ├── delivery.json
│   │   └── outputs/
│   └── source/                       # 精度工作区与清单引用的证据
│       └── hf_mfu_artifacts/          # 保留候选运行所需的相对路径
└── performance/
    ├── run/                          # 首次 Co-RSI Run
    │   ├── preparation/public/
    │   │   ├── adapter.py
    │   │   └── benchmark.json
    │   ├── prompts/<session_id>/
    │   │   ├── prompt.md
    │   │   ├── chat.jsonl
    │   │   ├── delivery.json
    │   │   └── outputs/
    │   ├── executions/
    │   ├── snapshots/
    │   ├── evaluations/
    │   ├── target-outputs/
    │   ├── logs/runtime.log
    │   └── runtime/hf_mfu/measurements/<execution_id>/
    │       ├── request.json
    │       ├── evidence.json
    │       ├── profile/              # Train
    │       └── precision/<split>.json # Val 或 Test
    ├── retry-001/                    # Test 未通过且有剩余预算时
    └── sources/retry-001/             # 该次重试的交接快照
```

`prec/` 直接调用一次 Codex，在 `prec/source/` 完成 [HF 模型嵌入技能](../../../.agent/skills/hf-model-integration/SKILL.md) 的 S0–S3。控制器检查计划、阶段清单和证据文件。通过后把源码副本和计划交给性能 Run。`adapter.py`、`plan.json` 和 `stages.json` 在 `prec/` 根目录有归档副本。

三类 Agent 调用共用 [Agent 调用协议](agent.md)。`delivery.json` 记录工作区中新增、修改和删除的文件；候选源码和报告保留在原工作区交付或 Co-RSI 的快照与执行归档中。

## 性能 Run 内部流程

| 步骤 | 文件传递和判定 |
|---|---|
| 准备 | 从精度源码建立根快照。Benchmark 读取 `task.json`，归档已冻结的适配器和配置。配置包含 `task_file`、`adapter_file`、`plan`、`timeout`、`evidence_root`、`run_dir`。 |
| 基线 Val | 从根快照运行 Val。精度或评测失败时停止，成功时作为同条件比较的起点。 |
| 父版本与 Train | 选择保留版本中的最佳父版本。有相同父版本和任务批次的有效 profile 时复用；若原始文件已清理，则重新采集。源码快照本身应保留，缺失快照无法重跑训练。 |
| Diagnose / Optimize | 诊断读取 Train 的 profile 反馈，交付 `.diagnosis/REPORT.md`。优化读取诊断并修改候选。Co-RSI 校验交付范围，保存修改清单并登记候选快照。Agent 单轮失败由 Co-RSI 记录，后续轮次仍可继续。 |
| Filter / Gate | 资源过滤通过后运行候选 Val，并与父版本已归档的 Val 比较；严格提升才晋级。 |
| Test | 选中版本达到 Val 目标或本轮搜索结束后，通过 Co-RSI 正式审计执行 Test。Test 失败且还有预算时，从该快照建立下一次 Run。重试根快照本身不会因旧 Val 分数达标而触发提前验收。 |

所有阶段共用入口的计时起点。有显式预算时，每次搜索从剩余时间预留 10% 给 Test，最多预留 300 秒。首次 Run 和重试都受同一个任务截止时间约束。没有显式预算时，单阶段超时为 7 天。

```python
from main import _search
from alignment import prepare_alignment


def run_after_task_archive(task, precision_prompt, started):
    source, plan = prepare_alignment(task, precision_prompt, started)
    return _search(task, source, plan, started)
```

性能请求顶层包含 `snapshot_id`、`task_id`、`content_id`、`repetition`、`seed`、`public_input`、`execution_input`。`task_id` 直接使用 `train`、`val`、`test`，与 `split` 同值。`public_input` 包含解析后的 `task`、`plan`、`split`、`alignment=false`、`evidence_root` 和 `run_dir`。生成产物时，用 `session_id` 查 Agent 提示词和修改清单，用 `snapshot_id` 查源码，用 Co-RSI 的 `execution_id` 查本次测量。

## 适配器与证据

Co-RSI 在候选快照执行 `adapter.py`。适配器从 stdin 读取 `snapshot_id` 和 `public_input`（含 `task`、`split`、`evidence_root`、`alignment` 和 `plan`），使用候选源码与指定训练依赖运行。从环境变量 `CORSI_EXECUTION_ID` 读取 Co-RSI 为本次评测执行分配的标识。在 `evidence_root/<execution_id>/` 写 `request.json` 和 `evidence.json`，标准输出只返回 `{"execution_id":"..."}`。证据须含 `split`、`execution_id`、`snapshot_id`、`workload`（`gbs`、`mbs`、`seq`）、`world_size`、`engaged`、逐 rank 完成状态及每步微批哈希，并以 `artifacts=[{path,sha256}]` 登记请求、日志、原始记录和报告。固定初始权重、优化器、输入、掩码和标签，参考与候选均禁用 eager。缺失证据标记 BLOCKED。


### 精度对齐

精度准备直接调用 Codex。按 HF 模型嵌入技能执行 S0–S3，归档迁移规格、released-layout pin、单节点原生 HF bitwise parity 和 smoke loss，以及分布式等价矩阵。使用 `hf_mfu_artifacts/stages.json` 登记各阶段的状态和证据路径，控制器校验交付后再启动性能 Run。交付文件归档在 `prec/`，清单中的证据路径相对于 `prec/source/`。

### 性能评测

| Split | 运行与归档 |
|---|---|
| Train | warmup 后采集至少两步实际 profile。提交各 rank 的 `profiled_steps`、`profile_artifacts` 和不超过 64 KiB 的 `profile_summary`，覆盖热点、形状、dtype、调用位置、最慢 rank、关键路径、通信、空闲及 Host 开销，缺失项标为 unknown。 |
| Val | 单次三步，首步比较精度，第 2、3 步计时，不启用 profiler。 |
| Test | 从相同初始状态独立跑 `final_steps`，每步比较精度并计时，禁用 profiler。至少 10 步，完整 mfu-riser 验收至少 20 步。 |

Val/Test 按精度技能与计划容差检查 loss、裁剪前 FP32 global grad norm、初始状态、学习率及输入哈希。归档判定器输出的 `precision/<split>.json`，状态须为 PASS。提交 `profiler_during_timing=false`、`timed_steps` 和各步最慢 rank 的 `step_seconds`。计时覆盖完整更新、优化器和同步，精度比较及日志导出在计时外，并归档逐 rank 原始计时。

`independent_work` 记录 `convention="causal_useful_training"`、`global_model_flops`、`global_model_tokens`、`derivation` 和 `derived_from_reported_mfu=false`。按实际架构及因果键计算每步固定有效工作量，排除 padding、重计算和额外优化器工作。工作量不固定则 BLOCKED。峰值使用实际设备、dtype 和 dense/per-die 口径，计划须附来源及估算限制。宿主用最慢 rank 步耗时的均值算 MFU。
