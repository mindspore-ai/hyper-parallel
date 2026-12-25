# Trainer monitor 配置与字段速查

用于 [诊断指南](trainer_monitor_diagnostics.md) 中的排查；配置定义以
[MonitorConfig](../hyper_parallel/trainer/config/monitor.py) 为准。下列数值是格式示例。

## 架构与配置

```mermaid
flowchart TB
    A[启动 / 权重与 checkpoint / 数据构建] -->|monitor.enabled| B[具名 timer start / stop]
    B --> C[各 rank 的 timing 日志]
    D[CPU 源 batch / local loss / EP / Muon] --> E[MonitorSession 采样]
    F[参数 register_hook<br/>每次 micro backward 规约前梯度] --> G[原 dtype 计算参数 L2 norm]
    G --> H[step 内 micro norm 的 mean / max]
    H --> E
    E --> I[step-end callback<br/>小摘要合并为 FP32，一次同步拷回 CPU]
    I --> J[各 rank 的 JSONL 诊断文件]
    I --> K[report_rank：默认最后一个 rank]
    K --> L[W&B / TensorBoard 官方 SDK]
    style B fill:#e3f2fd
    style E fill:#fff3e0
    style I fill:#fff3e0
    style J fill:#e8f5e9
    style L fill:#e8f5e9
```

```yaml
monitor:
  enabled: true
  datasets:
    sampler_steps: 100
    token_distribution: true
    top_n_tokens: 20
    packing_stats: true
    packing_boundary_check: true
    log_first_rendered_template: false
  local_loss: false
  local_grad_norm: false  # true：所有可训练参数；也可填权重名正则或正则列表
  moe:
    enabled: false
    sampler_steps: 100
    record_distribution: false
    layers: null  # 全部层；例如 [0, 5, 10]，从 0 开始
  optimizer:
    ns_norm:
      enabled: false
      sampler_steps: 100
  log_tflops: false
  report_to: [console, jsonl]  # 可选 tensorboard、wandb
  report_rank: null     # SDK 写入 rank；null 为 world_size - 1，只接受一个整数
  output_dir: ./outputs/metrics  # TensorBoard 的事件文件目录
  wandb:
    project: hyper-parallel
    mode: online
```

- `training.logging_steps` 控制日志频次，local loss/norm 跟随它；其他 recorder 使用各自的 `sampler_steps`。
  需要逐步核对时，两者都设为 1；未命中的步没有对应采集记录。
- `monitor.enabled` 默认 `false`；显式设为 `true` 后才启用额外采集、SDK 输出和分段计时，基础训练日志不受影响。
  开启 monitor 后默认打印启动/持久化耗时，没有独立的 timing 开关。
  数据准备统一输出 `data_build`：从 tokenizer/processor 加载到数据管线初始化完成，包含转换、dataset、collator 和 dataloader 构建。
- `report_to` 支持 console、jsonl、tensorboard、wandb，默认仅 console。W&B 只有被选中才初始化。
- `report_rank` 指全局 rank，必须小于 world size。PP 默认选择最后一个 rank；特殊调度下设为实际持有 loss 的 rank。
  此配置选择写入者，不会把其他 PP stage 的 loss 或局部指标搬到该 rank。

### Local gradient norm

```yaml
monitor:
  local_grad_norm: ['model\.layers\.0\.', 'lm_head\.weight$']
```

匹配方式为对完整参数名执行正则 `search`，列表取并集；`true` 选择全部可训练参数，`false` 不注册 hook。
在 `bind_model` 注册参数 hook，HSDP 在训练首次 unshard 时通过已有 `ParameterHookMigrator` 迁移。
采样开关在 hook 内判断；采集的是该 micro backward 交给参数的梯度，包含训练本身的 loss 权重/缩放。
它发生在梯度规约和裁剪之前，不读取 `.grad` / `main_grad` 的累计结果，不增加梯度通信。

对参数 `p`，设本 step 的 micro 梯度为 `g₁ … gₘ`：

| 字段 | 定义 | 定位用途 |
| --- | --- | --- |
| `training/local_grad_norm` → 参数名 → `mean` | `mean(‖g₁‖₂, …, ‖gₘ‖₂)` | 参数在本 rank 的典型梯度规模 |
| `training/local_grad_norm` → 参数名 → `max` | `max(‖g₁‖₂, …, ‖gₘ‖₂)` | 某个 micro 的梯度尖峰 |

JSONL 每步至多写入一次 `training/local_grad_norm`，值按参数名组织；`mean/max` 表示 step 内各 micro 梯度 norm 的均值/最大值。
W&B/TensorBoard 保留逐参数的 `mean/max` 标量 key，便于分别绘图。

这两个 norm 都不是 `‖Σgᵢ‖₂`，也不是跨 rank 全局 norm。未参与的参数不补零。
共享参数在重入 backward 中多次触发时，计数对应 hook 观测次数；诊断前需核对实际调度。
大梯度按原 dtype 计算 norm；仅小摘要在打包时统一为 FP32。采样仍增加本地归约与同步开销，
FP16/BF16 的精度和数值范围也适用于该指标；建议先筛选可疑权重。

## 日志和后端分别输出什么

| 输出 | 写入者 | 内容 |
| --- | --- | --- |
| `timing:` | 各 rank | monitor 开启时默认输出启动、初始化、构建、加载与保存的主机墙钟耗时；不送 SDK |
| `Training: …` | 各 rank | 进度、ETA、全局 loss/norm/lr、吞吐、显存、整步耗时 |
| `jsonl` | 各 rank | 每个日志步或额外采样步写一条记录，包含 step、epoch、rank、训练指标和当前采样的诊断信息 |
| W&B / TensorBoard | `report_rank` | 基础标量，以及该 rank 持有的局部/EP/NS 标量；W&B 额外支持 Top-N 和 expert Table |

torchrun 启动时，Trainer 默认把各进程日志写到 checkpoint 目录同级的
`logs/<run>/attempt_<n>/rank_<global_rank>.log`，可用 `training.log_dir` 指定日志根目录。
终端默认显示 rank 0。各 rank 根据 `training.logging_steps` 写入进度，缺失的标准指标显示为 `None`。
若需额外保留原生 stdout/stderr 和异常栈，在训练脚本名前加
`torchrun --log-dir ./worker-streams --redirects 3 --tee 0:3` 的日志参数（每台机器的 local rank 0 会回显）。
不要将各 rank 的局部值误认为全局值。
同步 D2H 在 step-end callback 完成后立即解码，不创建 Event、pinned-memory 队列或延迟轮询。
训练 step 内不再添加细粒度 timer；forward/backward、数据等待和 optimizer 的耗时使用 profiler 查看。

```text
timing: Data pipeline initialization completed in 1.235s (rank=7 step=0)
Training:  15%|###                 | 3/20 [ETA 02:50] | Rank 0 | Epoch 0 | Loss 2.50000 | Grad Norm 1.00000 | LR 3.0000e-05 | Step Tokens 384 | Input Tokens 512 | 320.00 ms/step | 1200.00 tokens/s | 12.00 GFLOPS/device | Peak Allocated 0.07 GiB | Peak Reserved 0.12 GiB
```

`Step Tokens` 为本步有效 token 数，与吞吐量口径一致。`Input Tokens` 为监控开启时统计的本步输入 token 数。
`Peak Allocated` 和 `Peak Reserved` 分别为已分配和保留的显存峰值，单位为 GiB。
开启 `log_tflops` 且估算可用时，首次打印进度时附带该步模型计算摘要。计算吞吐按单卡自动选择 GFLOPS/device、TFLOPS/device 等单位。
摘要使用逻辑参数量，按等大小专家和每个 token 的 top-k 估算激活参数量；流水线分段等无法确定全模型参数量的情况显示 Unavailable。
摘要不计重计算，输入形状变化时各步算力仍用本步估算值。JSONL 的 `performance.tflops_per_device` 始终使用 TFLOPS/device。

开启 `jsonl` 后，诊断文件位于 `<monitor.output_dir>/<monitor_run_id>/attempt_<n>/rank_<global_rank>.jsonl`。
启动日志给出具体路径。monitor 的 run ID 可随 checkpoint 恢复，与 torchrun 的目录名可能不同。
以下路径以斜杠分隔 JSON 对象层级，例如 `jq 'select(.step == 20) | .training.total_loss' rank_0.jsonl`。
不输出逐 micro batch 指标。非有限浮点数写为 null 并告警。

| 本地字段 | 含义与检查方向 |
| --- | --- |
| `training/local_<loss名>` | 本 rank 的 `Σ(loss × tokens) / Σtokens`；不能用 micro 算术平均替代 |
| `data/valid_tokens`、`input_tokens`、`rows`、`segments` | CPU 源 batch 的监督量、输入量、行数和 packing 段数，未跨 rank 求和 |
| `data/input_lengths`、`supervised_lengths`、`segment_lengths` | 长度统计与直方图，用于检查长尾和工作量变化 |
| `data/top_tokens` | token ID、count、fraction；用于识别特殊 token 或重复模式 |
| `data/packing_checks`、`packing_failures` | 实际检查次数与失败原因；零失败需同时确认有检查覆盖 |
| `data/padding_fraction` | 有现成 token 级 padding mask 时输出；缺少时省略，不打印缺失提示 |
| `moe/layers/<层名>/max`、`mean`、`max_vio` | token→expert assignment 负载；`max_vio = max / mean - 1` |
| `moe/layers/<层名>/empty_expert_fraction`、`attempted/accepted/dropped_assignments` | 空 expert 比例、尝试/接收/丢弃路由数量 |
| `moe/local_distribution/<层名>`、`moe/expert_distribution/<层名>` | `record_distribution` 开启时的本地/聚合 expert 向量；数组下标为 expert ID |
| `moe/max_vio` | 本 PP stage 实际观测层的最大不均衡度，不是跨 stage 全模型汇总 |
| `optimizer/ns_norm_{mean,max,min}[N]` | Muon NS 后、缩放前的矩阵范数；AdamW 不适用 |
| `performance/flops_complete`、`flops_missing_blocks` | 标准模块公式覆盖；缺块时不发布部分模型 TFLOP/s |
| `unavailable/<指标>` | 未支持或没有观察点的原因，同原因可能只打印一次 |

`performance.flops_blocks` 和 `optimizer.ns_norm_matrix_owners` 首次或变化时写入。
未变化时只写对应的 `flops_blocks_step`、`ns_norm_matrix_owners_step`，指向同一文件中最近一次包含完整明细的 step。
动态吞吐、算力、NS 范数等数值仍随当前步计算。Packing 失败、路由丢弃和非有限 NS 范数会告警。

数据的 `packing_failures` 计数单独打印为 `data/packing_failure_count`，失败原因列表为
`data/packing_failures`，避免同名字段覆盖。模板由数据 logger 单独输出。

### W&B / TensorBoard 对账

将 `wandb` 加入 `report_to`，离线保存时设 `monitor.wandb.mode: offline`。
认证和 `WANDB_ENTITY` 由外部环境提供；原生 offline run 可用 `wandb sync <offline-run-directory>` 上传。
SDK 初始化、写入及收尾直接调用官方接口，monitor 不创建额外线程/队列。

| SDK 字段 | 内容与对账 |
| --- | --- |
| `training/total_loss` 等基础 key | 对照写入 rank 的 `Training:`，横轴 `global_step` |
| `training/local_foundation_loss/rank_7/all` | 对照 rank 7 日志的同一步 local loss |
| `training/local_grad_norm/<参数名>/mean/rank_7/all`、`max/rank_7/all` | 对照 rank 7 同参数的 micro mean/max |
| `data/top_tokens_rank_7` | W&B Table：step、token_id、count、fraction |
| `moe/distribution_rank_7`、`moe/local_distribution_rank_7` | W&B Table：step、scope、module、expert_id、assignments |
| TensorBoard 标量 | 同样的标量 key 与 step；不写 W&B Table |

rank 后缀随 `report_rank` 改变；其他 rank 的明细查看其 JSONL。
远端缺图时检查写入 rank、online/offline、SDK 初始化/写入告警和 SDK 日志。

## 实现边界与源码入口

| 模块 | 入口及检查点 |
| --- | --- |
| 采样、hook、同步摘要、每 rank 日志 | [session.py](../hyper_parallel/trainer/runtime/monitor/session.py)：`bind_model`、`_record_gradient`、`end_step`、`_flush_summaries` |
| 梯度 hook 迁移 | [hsdp_param.py](../hyper_parallel/core/fully_shard/hsdp_param.py)：`ParameterHookMigrator`；不改 reduce-scatter 与 clip_grad_norm |
| 数据和 packing | [datasets.py](../hyper_parallel/trainer/runtime/monitor/datasets.py)、[get_batch.py](../hyper_parallel/data/batching/get_batch.py)：只校验 CPU batch 已有 cu_seq_lens 的类型、顺序、覆盖范围和行边界；不校验 position reset、padding target 或 attention kernel，不新增 collator 元数据 |
| EP | [experts.py](../hyper_parallel/trainer/runtime/monitor/experts.py)：前向计数、全局 expert ID 和 DP/CP/sequence-TP 聚合；本地向量在规约前保存 |
| 分段耗时 | [timers.py](../hyper_parallel/trainer/runtime/timers.py)：直接输出日志；数据准备合并为 `data_build` 总耗时；同步保存总耗时并入完成日志，异步 DCP 在持久化回调中报告耗时 |
| TFLOP/s | [flops.py](../hyper_parallel/trainer/runtime/monitor/flops.py)：完整模型 FLOPs / step 时间 / world size / 10¹²；动态 packing 使用独立序列长度平方和 |
| 日志 / SDK | [logging_callback.py](../hyper_parallel/trainer/callbacks/logging_callback.py)、[output.py](../hyper_parallel/trainer/runtime/monitor/output.py)：单写入 rank、日志频次、SDK 告警 |

验收时逐项核对实际日志、rank/step、mean/max 的手算与 SDK 标签；hook 还应核对梯度不变及 HSDP 迁移。
性能对照需包含完整训练循环墙钟：meter 的 step_time 不含其后的摘要处理与输出。
