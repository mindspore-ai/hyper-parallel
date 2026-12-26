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
    I --> J[各 rank 的 training metrics 日志]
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
  report_to: [console]  # 可选 tensorboard、wandb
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
- `report_to` 仅支持 console、tensorboard、wandb；没有 JSONL 输出。W&B 只有被选中才初始化。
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
| `training/local_grad_norm` → 参数名 → `micro_batches` | 本 step 对该参数采到的梯度次数 | 检查参数参与和采集覆盖 |

控制台只打印一次 `training/local_grad_norm`，值按参数名组织；`mean/max` 表示 step 内各 micro 梯度 norm 的均值/最大值。
W&B/TensorBoard 保留逐参数的 `micro_mean/micro_max` 标量 key，便于分别绘图。

这两个 norm 都不是 `‖Σgᵢ‖₂`，也不是跨 rank 全局 norm。未参与的参数不补零。
共享参数在重入 backward 中多次触发时，计数对应 hook 观测次数；诊断前需核对实际调度。
大梯度按原 dtype 计算 norm；仅小摘要在打包时统一为 FP32。采样仍增加本地归约与同步开销，
FP16/BF16 的精度和数值范围也适用于该指标；建议先筛选可疑权重。

## 日志和后端分别输出什么

| 输出 | 写入者 | 内容 |
| --- | --- | --- |
| `timing:` | 各 rank | monitor 开启时默认输出启动、初始化、构建、加载与保存的主机墙钟耗时；不送 SDK |
| `Training: …` | `report_rank`（monitor 关闭时为最后一个 rank） | 进度、ETA、全局 loss/norm/lr、计数、吞吐、显存、整步耗时 |
| `training metrics: …` | 各 rank | 每日志 step 一行，含 step/rank；local loss、逐参数 norm、数据分布、EP 和 NS 摘要 |
| W&B / TensorBoard | `report_rank` | 基础标量，以及该 rank 持有的局部/EP/NS 标量；W&B 额外支持 Top-N 和 expert Table |

通过启动器保留每个 rank 的 stdout/stderr。不要将各 rank 的局部值误认为全局值。
同步 D2H 在 step-end callback 完成后立即解码，不创建 Event、pinned-memory 队列或延迟轮询。
训练 step 内不再添加细粒度 timer；forward/backward、数据等待和 optimizer 的耗时使用 profiler 查看。

```text
timing: rank=7 step=0 phase=data_build duration_seconds=1.234567 outcome=ok
Training: 3/20 [ETA 02:50] | step=3 epoch=0 training/total_loss=2.5 ...
training metrics: step=3 rank=0 training/local_foundation_loss=2.5 training/local_grad_norm={"lm_head.weight": {"mean": 2, "max": 3, "micro_batches": 2}} ...
```

| 本地字段 | 含义与检查方向 |
| --- | --- |
| `training/local_micro_loss/<loss名>/micro_N`、`/tokens` | 规约前每 micro 的 loss 均值与有效监督量 |
| `training/local_<loss名>` | 本 rank 的 `Σ(loss × tokens) / Σtokens`；不能用 micro 算术平均替代 |
| `data/valid_tokens`、`input_tokens`、`rows`、`segments` | CPU 源 batch 的监督量、输入量、行数和 packing 段数，未跨 rank 求和 |
| `data/input_lengths`、`supervised_lengths`、`segment_lengths` | 长度统计与直方图，用于检查长尾和工作量变化 |
| `data/top_tokens` | token ID、count、fraction；用于识别特殊 token 或重复模式 |
| `data/packing_checks`、`packing_failures` | 实际检查次数与失败原因；零失败需同时确认有检查覆盖 |
| `data/padding_fraction` | 有现成 token 级 padding mask 时输出；缺少时省略，不打印缺失提示 |
| `moe/<层名>/max`、`mean`、`max_vio` | token→expert assignment 负载；`max_vio = max / mean - 1` |
| `moe/<层名>/empty_expert_fraction`、`attempted/accepted/dropped_assignments` | 空 expert 比例、尝试/接收/丢弃路由数量 |
| `moe/local_distribution/<层名>`、`moe/distribution/<层名>` | `record_distribution` 开启时的本地/聚合 expert 向量；数组下标为 expert ID |
| `moe/max_vio` | 本 PP stage 实际观测层的最大不均衡度，不是跨 stage 全模型汇总 |
| `optimizer/ns_norm_mean/max/min/call_N` | Muon NS 后、缩放前的矩阵范数；AdamW 不适用 |
| `performance/flops_complete`、`flops_missing_blocks` | 标准模块公式覆盖；缺块时不发布部分模型 TFLOP/s |
| `unavailable/<指标>` | 未支持或没有观察点的原因，同原因可能只打印一次 |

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
| `training/local_grad_norm/<参数名>/micro_mean/rank_7/all`、`micro_max/rank_7/all` | 对照 rank 7 同参数的 micro mean/max |
| `data/top_tokens_rank_7` | W&B Table：step、token_id、count、fraction |
| `moe/distribution_rank_7`、`moe/local_distribution_rank_7` | W&B Table：step、scope、module、expert_id、assignments |
| TensorBoard 标量 | 同样的标量 key 与 step；不写 W&B Table |

rank 后缀随 `report_rank` 改变；其他 rank 的明细查看其本地日志。
远端缺图时检查写入 rank、online/offline、SDK 初始化/写入告警和 SDK 日志。

## 实现边界与源码入口

| 模块 | 入口及检查点 |
| --- | --- |
| 采样、hook、同步摘要、每 rank 日志 | [session.py](../hyper_parallel/trainer/runtime/monitor/session.py)：`bind_model`、`_record_gradient`、`end_step`、`_flush_summaries` |
| 梯度 hook 迁移 | [hsdp_param.py](../hyper_parallel/core/fully_shard/hsdp_param.py)：`ParameterHookMigrator`；不改 reduce-scatter 与 clip_grad_norm |
| 数据和 packing | [datasets.py](../hyper_parallel/trainer/runtime/monitor/datasets.py)、[get_batch.py](../hyper_parallel/data/batching/get_batch.py)：只校验 CPU batch 已有 cu_seq_lens 的类型、顺序、覆盖范围和行边界；不校验 position reset、padding target 或 attention kernel，不新增 collator 元数据 |
| EP | [experts.py](../hyper_parallel/trainer/runtime/monitor/experts.py)：前向计数、全局 expert ID 和 DP/CP/sequence-TP 聚合；本地向量在规约前保存 |
| 分段耗时 | [timers.py](../hyper_parallel/trainer/runtime/timers.py)：直接输出日志；数据准备合并为 `data_build` 总耗时；保存仅保留 `checkpoint_save` 主线程总耗时，DCP 与 HF 同次保存合并计时；异步 DCP 单独保存时计到提交返回 |
| TFLOP/s | [flops.py](../hyper_parallel/trainer/runtime/monitor/flops.py)：完整模型 FLOPs / step 时间 / world size / 10¹²；动态 packing 使用独立序列长度平方和 |
| 日志 / SDK | [logging_callback.py](../hyper_parallel/trainer/callbacks/logging_callback.py)、[output.py](../hyper_parallel/trainer/runtime/monitor/output.py)：单写入 rank、日志频次、SDK 告警 |

验收时逐项核对实际日志、rank/step、mean/max 的手算与 SDK 标签；hook 还应核对梯度不变及 HSDP 迁移。
性能对照需包含完整训练循环墙钟：meter 的 step_time 不含其后的摘要处理与输出。
