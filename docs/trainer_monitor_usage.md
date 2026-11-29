# Trainer monitor 配置与字段速查

用于 [诊断指南](trainer_monitor_diagnostics.md) 中的具体排查：选择采集项、找到记录、复算数值、沿源码检查。
配置定义以 [MonitorConfig](../hyper_parallel/trainer/config/monitor.py) 为准；以下样例说明当前格式，不代表本次训练的实测结果。

## 按问题开启采集

保留用户原训练配方，合并需要的字段；以下基础配置使用本地输出：

```yaml
monitor:
  enabled: true
  timing: true
  log_tflops: false
  local_loss: false
  local_grad_norm: false
  sinks: [console, jsonl]
  output_dir: ./outputs/metrics
```

表中点号表示 YAML 嵌套层级。一次只补充当前问题需要的证据：

| 问题 | 配置变化 | 应出现的证据 |
| --- | --- | --- |
| 启动或分段耗时 | `monitor.timing: true` | 启动/保存的 `timing:` 日志，step 的 `timing/host/*` |
| 监督量、长度分布、特殊 token | `monitor.datasets.sampler_steps: 1`，`token_distribution: true`，`top_n_tokens: 20` | `datasets` 的 counts、长度统计和 Top-N |
| Packing 边界 | `monitor.datasets.sampler_steps: 1`，`packing_stats: true`，`packing_boundary_check: true` | 检查次数、失败原因、段长；同时检查 unavailable |
| 首次模板或数据构建 | `monitor.datasets.log_first_rendered_template: true`，需要时 `log_level: debug` | 模板与 dataset logger 日志；不写入 JSONL |
| Local loss / 梯度异常 | `monitor.local_loss: true`、`monitor.local_grad_norm: true` | 逐 rank 的 micro/step loss、规约后裁剪前 norm |
| EP 倾斜 | `monitor.moe.enabled: true`、`sampler_steps: 1` | 逐层负载摘要；需要 expert ID 时加 `record_distribution: true` |
| EP 指定层 | `monitor.moe.layers: [0, 5, 10]` | 仅选中层，层号从 0 开始；`null` 表示全部层 |
| Muon 更新 | `monitor.optimizer.ns_norm.enabled: true`、`sampler_steps: 1` | NS 后、缩放前的矩阵范数及参数归属；AdamW 不适用 |
| 每卡 TFLOP/s | `monitor.log_tflops: true` | `flops_coverage`；覆盖完整且计时有效时输出 `performance/tflops_per_device` |

`monitor.enabled: true` 和 `monitor.log_tflops: true` 同时开启时，使用
`runtime/monitor/flops.py` 的标准模块公式计算每卡 TFLOP/s，并保存 `flops_coverage` 明细。
CP 下保留全局 packing 边界，attention 按各独立序列的长度平方和计算，不按整条 packed row 的长度平方计算。

- 输出频次由 `training.logging_steps` 控制；local loss/norm 跟随它。monitor 没有另一个 logging_steps。
- datasets 默认 `sampler_steps=100`，长度分布、Top-20、packing 统计和边界校验默认开启。
  模板输出默认关闭；数据未到采样步时没有 `datasets` 事件。
- moe 和 ns_norm 默认关闭，默认采样间隔为 100；层筛选只适用于 EP，local loss/norm 没有 modules 配置。
- `monitor.enabled: false` 关闭这套采集与分段计时；原有基础训练日志仍由外部配置控制。
- 旧 `debug.log_first_rendered_template` / `debug.check_dataset` 改用 datasets 的对应项；
  原有 FSDP 检查独立保留。旧 `wandb.enabled/project/entity` 改用 sinks、`monitor.wandb.project`、`WANDB_ENTITY`。

## 输出到哪里

| 输出 | 身份与内容 | 排查时的用法 |
| --- | --- | --- |
| `Training: …` | global rank0，基础 loss/norm/lr、计数、吞吐、显存和 step 耗时，保留 ETA | 找最早异常 step，与基线对齐 |
| `training metrics: …` | global rank0，每日志 step 一行，含 rank 与原始 step | 看 local loss/norm、EP、数据标量和 Muon 摘要 |
| `timing: …` | 各 rank，启动/保存的已完成区间，异步持久化含原始提交 step 和 outcome | 查启动、保存耗时；未完成区间没有耗时行 |
| `<output_dir>/<run_id>/rank_N.jsonl` | 各 rank 的本地明细；train_step 基础事件在 rank0 | console 没显示的 rank、micro 和向量以各自文件为准 |
| W&B / TensorBoard | 选中 sink 后仅 rank0 输出；JSONL 同时留底 | 对照 SDK 字段与同一步 JSONL，区分采集与远端写入问题 |

基础行和监控行示意：

```text
Training: 3/20 [ETA 02:50] | step=3 epoch=0 training/total_loss=10.6 ...
training metrics: step=3 rank=0 training/local_foundation_loss=10.6 ...
timing: rank=0 step=3 phase=checkpoint_persist duration_seconds=2.100000 outcome=ok
```

### JSONL 样例与对齐

公共身份为 `schema_version/run_id/event/rank/step`。异步明细可能晚到，按原始 step 对齐，不能拿文件行序当训练顺序。
下列数值是可复算的格式示例：两个 micro 的加权 loss 为 `(2×3 + 4×1) / 4 = 2.5`。

```jsonl
{"schema_version":1,"run_id":"example","event":"local_micro_loss","rank":0,"step":3,"micro_step":0,"name":"foundation_loss","values":[2.0,3.0]}
{"schema_version":1,"run_id":"example","event":"local_micro_loss","rank":0,"step":3,"micro_step":1,"name":"foundation_loss","values":[4.0,1.0]}
{"schema_version":1,"run_id":"example","event":"local_step_loss","rank":0,"step":3,"name":"foundation_loss","loss":2.5,"tokens":4.0,"metrics":{"training/local_foundation_loss":2.5}}
{"schema_version":1,"run_id":"example","event":"unavailable","rank":0,"step":3,"metric":"ns_norm","reason":"no instrumented Muon NS call on this rank"}
{"schema_version":1,"run_id":"example","event":"monitor_closed","rank":0,"step":3,"dropped_summaries":0}
```

非有限数值序列化为字符串，例如 `"nan"`、`"inf"`；解析成功不代表数值有效。
启动和保存耗时直接写日志，step 耗时仍在 `train_step.metrics`，没有独立 `timing` JSONL 事件。

### W&B / TensorBoard 对账

只有将 `wandb` 加入 sinks 才启用 SDK；项目和 entity 按运行环境确定。离线诊断配置示例：

```yaml
monitor:
  sinks: [console, jsonl, wandb]
  wandb:
    mode: offline
```

rank0 在输出指标时直接调用官方 W&B SDK 和 TensorBoard writer，不额外创建输出队列或线程。
先写 JSONL，再调用 SDK；结束时调用 `run.finish()` / `writer.close()`，等待 SDK 完成收尾。
SDK 初始化、Table 构造、写入调用及收尾的耗时由调用方承担，排查性能时需单独测量。

上面的 local_step_loss 事件映射为一次 `run.log()`：

```json
{"global_step":3,"training/local_foundation_loss/rank_0/all":2.5}
```

| 内容 | SDK 字段 / 格式 | 核对方式 |
| --- | --- | --- |
| 基础标量 | `training/total_loss` 等原指标名，`global_step` 为横轴 | 对照 `train_step.metrics` |
| Local / EP / NS 标量 | 原指标名追加 `/rank_N/<module或call或all>` | 对照对应事件的 metrics 和身份，不与全局值混比 |
| Top-N Table | `data/top_tokens_rank_0`，列为 `step/token_id/count/fraction` | 对照 `datasets.top_tokens` |
| Expert Table | `moe/distribution_rank_0` 或 `moe/local_distribution_rank_0`，列为 `step/scope/module/expert_id/assignments` | 对照 `expert_load.counts` 或 `expert_load_local.values` |
| TensorBoard | 同样的标量 key，事件 step 为横轴；不写分布 Table | 对照对应 JSONL 标量 |
| 远端缺记录 | JSONL 有，SDK 无 | 查 `WandB unavailable`、`Monitor ... output failed` 和 SDK 自身日志；确认 online/offline 模式及 run 身份 |

micro loss、FLOPs 块清单和不可用原因保留在 JSONL。全量 expert Table 增加 CPU/SDK 工作；
排查开销时分别对照标量与分布输出。原生 offline run 可用 `wandb sync <offline-run-directory>` 上传；
JSONL 不是 W&B 离线 run，不能直接交给 sync。需要上传时沿用用户授权的目标。

## 字段索引

排查动作见 [诊断指南](trainer_monitor_diagnostics.md)。此表用于在 JSONL 中找到对应证据，不列未实现的候选指标。
事件公共身份为 `run_id/rank/step`；有 micro、module、call 时再按相应字段对齐。

| JSONL 位置 | 含义与诊断用途 |
| --- | --- |
| `train_step.metrics.training/*` | 当前训练目标的 loss、lr、裁剪开启时的全局 grad norm；用于关联收敛、调度和裁剪异常，loss 名称取决于模型目标 |
| `local_micro_loss.values` | `[原始 loss 均值, 有效 token 数]`，按 `name/micro_step` 定位异常 micro |
| `local_step_loss.loss/tokens` | 当前 rank 按 token 加权的 step loss；用于复算累积权重 |
| `local_grad_norm.metrics.training/local_grad_norm` | 每 rank 一个规约后、裁剪前 L2；用于观察本地梯度整体变化，不按 module 拆分 |
| `ns_norm.values/matrix_owners/call` | Muon NS 后、缩放前矩阵范数及参数归属；`metrics.optimizer/ns_norm_mean/max/min` 是本次调用内汇总 |
| `train_step.metrics.data/step_tokens`、`data/consumed_tokens` | 当前步和累计有效监督 token 数；用于检查监督量与续训计数 |
| `train_step.metrics.data/step_samples`、`data/consumed_samples` | 当前步与累计训练样本计数；packed 行不能直接解释成原始 document 数 |
| `train_step.metrics.data/step_input_tokens` | 当前步输入计算规模；与有效监督 token 分开解释 |
| `datasets.counts` | 本采样步源 batch 的 rows、slots、input/valid tokens、target_slots、segments、packing_checks/failures 等；计数不跨 rank 聚合 |
| `datasets.input_lengths/supervised_lengths/segment_lengths` | min/max/mean、P50/P90/P99 和精确直方图；用于识别长度变化与长尾 |
| `datasets.top_tokens` | token ID/count/fraction；用于识别特殊 token 或重复模式，不能证明样本重复 |
| `datasets.padding_fraction/segments_per_row` | 有 padding mask 时的填充比例及平均每行 segment 数；无元数据不能推断利用率 |
| `datasets.packing_failures/unavailable` | 有界失败原因列表与缺失证据；完整失败次数看 `counts.packing_failures`，零失败须联查检查覆盖 |
| `expert_load_local.values`、`expert_load.counts` | 启用 `record_distribution` 后的本地/聚合 expert assignment 分布；按 module 定位热点 |
| `expert_load.summary` | max、mean、max_vio、empty_expert_fraction、attempted/accepted/dropped_assignments；用于观察路由倾斜和容量丢弃 |
| `expert_load_summary.metrics.moe/max_vio` | 当前 PP stage 选中且实际观测到的层的最大 max_vio；不能解释成全模型跨 stage 汇总 |
| `timing:` 日志中的 `phase/duration_seconds/outcome` | 启动、保存和恢复等已结束阶段的主机墙钟耗时；不表示正在阻塞的阶段 |
| `train_step.metrics.timing/host/*` | step 内阶段主机耗时；数据等待、前后向、梯度准备/裁剪、optimizer、scheduler，不能替代设备 profiler |
| `train_step.metrics.performance/step_time`、`tokens_per_second`、`input_tokens_per_second` | step 时间、有效监督吞吐、输入吞吐；用于区分工作量变化与执行变慢 |
| `train_step.metrics.memory/device_max_allocated_gb`、`memory/device_max_reserved_gb` | 既有累计显存峰值；不直接表示当前占用或持续增长 |
| `flops_coverage.complete/blocks/missing_blocks` | 标准块覆盖、逐块 FLOPs 与缺失块；字段随是否完整而变化 |
| `train_step.metrics.performance/tflops_per_device` | monitor.log_tflops 开启时的实际每卡 TFLOP/s；模型 FLOPs / step 耗时 / 设备数；未覆盖完整模型时不输出部分模型值 |
| `unavailable.metric/reason` | 未支持或缺少观察点的原因；同原因可能只记录一次，要搜索整个 run |
| `train_step.metrics.monitor/dropped_summaries`、`monitor_closed.dropped_summaries` | 设备摘要待传输队列的丢弃计数；用于排查采集背压，不是训练数值错误 |

`log_first_rendered_template` 输出到模板 logger，不是 JSONL 指标。
当前不采集 post-clip norm、token 重复度、截断/丢弃 token 数、物理 dispatch padding 槽位、
NS 输入 norm/相对变化或队列峰值；worker transform/collate 也没有独立计时。
需要这些证据时单独复现或使用相应 profiler，不按“应有字段缺失”判断 monitor 故障。

## 复算与源码入口

| 指标 | 复算边界 |
| --- | --- |
| Local step loss | 同名 micro 的 `Σ(loss × tokens) / Σtokens`；跨 rank 规约还需核对 DP/CP/TP 副本关系 |
| EP max_vio | `max(counts) / mean(counts) - 1`，分母为 0 时为 null，不解释为均衡；无前向观测时查 unavailable；counts 是 token→expert assignment 次数 |
| EP 聚合 | 只对独立 token 域求和，CP/sequence-parallel TP 与复制副本区别对待；local 向量不得无条件跨全 world 相加 |
| 每卡 TFLOP/s | 完整模型块 FLOPs / `performance/step_time` / world_size / 10¹²；不是硬件峰值利用率 |
| 耗时 | host wall-clock，嵌套阶段不能相加；meter step_time 不含后续指标处理/输出，sink 开销需完整循环墙钟对照 |

| 定位对象 | 源码入口 | 重点检查 |
| --- | --- | --- |
| 开关与采样 | [config/monitor.py](../hyper_parallel/trainer/config/monitor.py)、[MonitorSession](../hyper_parallel/trainer/runtime/monitor/session.py) | 实际配置、sampled、begin_step、缺失原因 |
| 取数与 packing | [get_batch.py](../hyper_parallel/data/batching/get_batch.py)、[datasets.py](../hyper_parallel/trainer/runtime/monitor/datasets.py) | CPU 源 batch、CP 前后边界、source target 元数据、检查覆盖 |
| 前向与 loss | [BaseTrainer](../hyper_parallel/trainer/base.py) | on_micro_step_begin、postforward、token 权重和 backward 前的 EP 采集关闭 |
| EP 负载 | [experts.py](../hyper_parallel/trainer/runtime/monitor/experts.py)、[GroupedExperts](../hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py) | bind_model 的层筛选、显式接收者、全局 expert ID、真实前向计数与聚合组 |
| Local norm | [clip_grad.py](../hyper_parallel/core/utils/clip_grad.py)、[MonitorSession](../hyper_parallel/trainer/runtime/monitor/session.py) | Partial-reduced norm 输入、gradient_callback、裁剪前采集及 main_grad |
| Muon NS | [muon.py](../hyper_parallel/core/optimizer/muon.py)、[MonitorSession](../hyper_parallel/trainer/runtime/monitor/session.py) | bind_optimizer、ns_inputs 参数归属、ns_norm 时点 |
| 耗时与吞吐 | [timers.py](../hyper_parallel/trainer/runtime/timers.py)、[EnvironMeterCallback](../hyper_parallel/trainer/callbacks/environ_meter_callback.py) | start/stop 边界、micro 累加、计时是否覆盖输出开销 |
| FLOPs 缺块或重复 | [flops.py](../hyper_parallel/trainer/runtime/monitor/flops.py) | 模型适配、父子模块排他记账、GDN/attention 块与输入几何 |
| 日志缺失或变慢 | [session.py](../hyper_parallel/trainer/runtime/monitor/session.py)、[detach.py](../hyper_parallel/trainer/runtime/monitor/detach.py)、[output.py](../hyper_parallel/trainer/runtime/monitor/output.py) | 小摘要就绪、原始 step、采样与丢弃、同步 JSONL flush、SDK 调用耗时与告警 |
