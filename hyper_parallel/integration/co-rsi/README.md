# HF MFU 优化

```bash
./run.sh /path/to/new-output [/path/to/source]
```

入口使用 `hzk-1201` 中的 Python、Co-RSI 和训练依赖。输出目录必须是新目录。模型、源码路径和约束从任务参数读取，任务正文归档在 `progress.jsonl` 启动事件中。实验共用一份时间预算。

## 编排

| 步骤 | 执行与校验 |
|---|---|
| `baseline_hf` | 运行原生 HF，校验连续 20 步的参考数据。单卡放不下时尝试可行的多卡布局。失败或产物不完整时继续重试。 |
| `prepare_model_analysis` | 校验迁移规格、推荐并行配置和硬件峰值资料。 |
| `prepare_model_integration` | 在候选源码内生成模型实现、训练配方和 `adapter.py`，校验布局。 |
| `prepare_single_device_check` | 独立重试同进程 forward parity 和 smoke loss。单卡实测 OOM 时记录证据和覆盖范围。 |
| `prepare_distributed_check` | 独立重试分布式对齐，复用原生 HF 数据。对齐通过后在同一个 Run 内执行正式基线。 |
| 性能搜索 | 从基线成功的快照和评分继续。按需采集 profile，调用诊断和优化，测量候选并决定是否晋级。 |

阶段重试始终在当前阶段内完成。正式基线失败时，编排器将原始错误和执行记录传给修补 Agent，最多修补三次。每次修补后登记新的源码快照，再测正式基线。第一次成功的正式短测就是搜索基线。准备阶段只运行对应的正确性检查，profile 和长步测量由性能编排触发。搜索期间达到 MFU 目标时会执行长步验证。搜索正常结束后，编排器对选中快照执行最终 Test 审计，由审计结果决定退出码。配置时间预算时，编排器会为最终审计预留时间。

## 运行产物

```text
<output>/
├── progress.jsonl
├── baseline_hf/
│   └── reference.json
├── prepare_model_analysis/
│   ├── migration.md
│   ├── parallel.json
│   └── hardware.json
├── prepare_model_integration/
│   └── layout.json
├── prepare_single_device_check/
│   └── precision.json
├── prepare_distributed_check/
│   └── replay.json
├── source/
│   ├── adapter.py
│   ├── hyper_parallel/
│   ├── recipes/
│   └── ...
├── chat/<session_id>/
│   ├── prompt.md
│   ├── chat.jsonl
│   ├── stderr.log
│   ├── delivery.json
│   └── outputs/
├── run/
│   ├── snapshots/
│   ├── evaluations/
│   ├── executions/
│   ├── target-outputs/
│   ├── grading-evidence/
│   └── logs/runtime.log
└── benchmark/<execution_hash>/
    ├── request.json
    ├── evidence.json
    ├── training.log
    ├── precision.json
    └── profile/
```

`progress.jsonl` 每行一个事件。可通过 `session_id` 找本次 prompt 和文件清单，通过 `snapshot_id` 找候选源码，通过 `execution_id` 找原始评测记录。会话的 `delivery.json` 和 `outputs/` 归档 prompt 声明的必需产物。候选源码、训练配置和 adapter 随 Co-RSI 快照保存。完整测量字段以 Co-RSI 评测报告为准。

### Prompt 交付声明

每份 prompt 在 `## 必需产物` 下用 JSON 数组声明文件。`path` 是相对路径，本轮须创建或修改对应文件，交付内容须非空。`scope` 默认是 `workspace`，文件保留在当前工作区，并复制到会话的 `outputs/`。`scope` 为 `session` 时，Agent 直接写入提示词给出的 `chat/<session_id>/outputs/` 下的绝对路径。

`checks` 可引用 `json_object`、`layout_pass`、`optimization_report` 和 `python_compile`。Python 文件还可以用 `required_functions` 列出必须定义的顶层函数，框架通过静态语法树检查。需要对照多个文件的精度检查由编排器执行。

## 评测协议

Benchmark 执行对应快照内的 `adapter.py`。工作目录为该快照，完整请求从标准输入读取。请求包含 `snapshot_id`、`task_id`、`content_id`、`repetition`、`seed`、`public_input` 和 `execution_input`。

`public_input` 的常用字段如下：

- `task` 包含模型、训练负载和约束。
- `evaluation` 包含精度容差、硬件峰值、步数和固定分配器配置。
- `hf_reference` 指向已归档的原生 HF 参考。
- `execution` 包含任务名称 `name`、总步数 `steps`、是否采集 `profile`、精度检查步号 `checked_steps` 和计时步号 `timed_steps`。采集任务还有 `profiled_steps`。
- `split` 供 Co-RSI 关联搜索角色，adapter 按 `execution` 执行。任务名称为 `capture_profile`、`measure_candidate` 或 `verify_performance`。同一快照的完整验收请求带有 `verification=true`。
- `evidence_root` 是本次实验的评测目录。环境变量 `CORSI_EXECUTION_ID` 的格式为 `evaluation:<execution_hash>`，子目录名取冒号后的 64 位小写十六进制哈希。

在该子目录完整写入 `request.json` 与 `evidence.json`，并把 worker 日志保存为 `training.log`。成功时 stdout 输出包含 `execution_id` 的 JSON，训练或交付失败时额外返回 `error` 并以非零状态退出。`evidence.json` 和 stdout 中的 `execution_id` 保留完整的 `CORSI_EXECUTION_ID`。`error` 保留原始训练错误。训练日志只归档供排查。

`evidence.json` 记录 `split`、`execution_id`、`snapshot_id`、`verification`、`workload`（`gbs`、`mbs`、`seq`）、`world_size`、`engaged` 和 `ranks`。`artifacts` 用相对路径 `path` 和 `sha256` 登记原始请求、日志和实际产物。每个 rank 包含唯一 `rank`、`completed`、按步号分组的 `microbatch_hashes`，以及 `memory`。显存证据记录 `peak_allocated_bytes`、`peak_reserved_bytes` 和实际 `allocator_conf`，统一在第一步前重置峰值，在最后一步同步设备后读取。 各 rank 在退出前记录工作进程的 `peak_host_rss_bytes`。Linux 可读取 `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` 并乘以 1024。评分只在所有 rank 都上报时给出最大单 rank RSS，不能将它用作整机内存峰值。

- 采集 profile 时记录实际 `profile_artifacts`、`profile_summary` 和 `profiled_steps`，所有采样步都要有微批哈希。
- 测量步时需提供各 rank 的 `step_seconds`，全局用每步最慢 rank 的耗时。记录 `timed_steps` 和 `profiler_during_timing=false`。
- `precision.json` 包含 `status`、`checked_steps`、`tolerances`（`loss_rtol` 和 `grad_norm_rtol`）、`checks`（`loss`、`grad_norm`、`initial_state`、`learning_rate` 和 `input_hashes`）。
- `independent_work` 提供 `convention="causal_useful_training"`、`global_model_flops`、`global_model_tokens`、`derivation` 和 `derived_from_reported_mfu=false`。评分器用实际设备数量、设备峰值及平均步时计算 MFU。

## 代码组织

`orchestrator/` 管准备流程、运行时、Gate 和 profile 复用。`benchmark/` 管任务执行、评测配置和证据评分。`agent.py` 管命令入口、会话和交付校验。`prompts/` 存放各阶段模板。
