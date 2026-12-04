# DeepSeek V4.1 GraphCompiler 与 eager 显存和性能对照

## 实验条件

在同一台 Ascend 服务器上使用八卡，运行 40 层、每层 16 个路由专家的 DeepSeek V4.1 文本模型。两组使用相同的模型结构、数据管线和并行配置，序列长度为 2304，使用 BF16、Muon、FSDP4、TP2/SP、EP2、专家 EDP4 和全量激活重计算。全局 batch size 为 8，单个 micro-batch 为 1，每个优化器步包含 2 个 micro-batch。初次对照用于显存和性能定位，两种模式分别初始化权重。

下文显存以 GiB 计。阶段表使用 rank 0 的 PyTorch 峰值 allocated，表示分配给张量等对象的显存。reserved 包括分配器保留的内存，设备 HBM 用量还包含上下文和运行时开销。各项应按各自的采样口径判读。

## 2304 序列长度的直接对照

| 阶段 | GraphCompiler 峰值 allocated | eager 峰值 allocated |
| --- | ---: | ---: |
| 训练前初始化 | 58.54 | 14.81 |
| 第 1 步第 1 个 micro-batch 结束 | 39.19 | 20.61 |
| 第 1 步第 2 个 micro-batch 结束 | 46.50 | 23.99 |
| 第 2 步第 1 个 micro-batch 结束 | 46.71 | 28.06 |
| 第 2 步全步 | 未完成 | 31.44 |
| 第 3 步全步 | 未运行 | 31.45 |

GraphCompiler 在第 2 步第 1 个 micro-batch 已比 eager 同一时点高 18.64 GiB。两者在该 micro-batch **结束时**的当前 allocated 都约为 22.04 GiB。第 1 步优化器更新后的当前 allocated 分别为 14.76 和 14.73 GiB，差距同样很小。原始阶段记录表明差距主要发生在前反向期间的瞬时存活量。GraphCompiler 在第 2 步第 1 个 micro-batch 的峰值 reserved 为 57.33 GiB，eager 第 2 步的峰值 reserved 为 35.76 GiB。

GraphCompiler 第 1 步耗时 247.53 秒，包含首次编译，随后在第 2 步第 2 个 micro-batch 未完成便停止收集。eager 第 1 步耗时 37.09 秒，第 2、3 步分别为 24.32、24.26 秒，对应 754.19、756.37 tokens/s。2304 组缺少完整的 GraphCompiler 稳态步，无法从这组数据计算稳态吞吐差值。

## 显存抬高的两个阶段

1. **初始化先物化后分片。** GraphCompiler 会先应用 TP/EP，然后在 `meta` 参数搬到设备时物化其 FSDP 分片前的 FP32 份额。rank 0 在搬移后 allocated 达到 57.92 GiB，转换成 BF16 过程中峰值达 58.54 GiB，转换后降至 28.98 GiB。第一次图编译应用 FSDP 参数分片后，当前 allocated 降至 7.28 GiB，接近 eager 训练前的 7.28 GiB。eager 先建立 FSDP 布局，再物化本地分片，因此初始化峰值较低。[模型构建与物化](../../../models/_transformers/model_builder.py)
2. **反向梯度在联合图中存活更久。** GraphCompiler 联合图的 FSDP pass 将返回梯度的缩放、补齐及 reduce-scatter 链插在输出前。若一项未分片梯度提前产生，其原始缓冲区及归约准备所需的临时量会保留到后段。eager FSDP 可以随模块反向结束启动对应归约。第 2 个 micro-batch 开始时还持有前一个 micro-batch 已累积的梯度，第 2 步开始时已存在优化器状态。这些对象与图中临时缓冲区叠加，扩大峰值。单独使用 1024 序列长度复跑时，rank 4 在第 2 步第 2 个 micro-batch 执行 FX 的 `torch.mul(embedding_dense_backward_2, 0.125)` 时尝试再分配 632 MiB 并 OOM。当时 allocator 报告 50.98 GiB allocated、57.33 GiB reserved。该栈定位了一个具体的归约前分配，现有采样无法定量拆分所有临时张量的贡献。[图 FSDP 的梯度归约插入](../../passes/parallel/fsdp_pass.py)

## 通信调度和分桶的短测

为让 40 层模型持续运行，把序列长度改为 512、全局 batch size 改为 4，每个优化器步含 1 个 micro-batch。每组共 6 步，下表取第 2–6 步的平均吞吐和这 5 步中各 rank 的最高训练显存。该组运行在初始化后释放了一次未用的分配器缓存。

| 图模式开关 | 平均 tokens/s | 峰值 allocated（GiB） | 峰值 reserved（GiB） |
| --- | ---: | ---: | ---: |
| 全关 | 367.44 | 44.33 | 48.04 |
| 全关复跑 | 355.66 | 44.34 | 50.65 |
| 仅参数预取，前向/反向深度 1/1 | 364.32 | 44.34 | 51.18 |
| 仅梯度归约重叠 | 359.18 | 44.34 | 51.47 |
| 参数预取和梯度归约重叠 | 376.47 | 44.34 | 47.93 |
| 两项开启，预取深度 0/2 | 362.39 | 44.34 | 50.52 |

- 参数预取实际改变了 FX 的调度。深度 1/1 时前移 804 个前向和 801 个反向参数 gather，深度 0/2 时分别前移 0 和 881 个。训练的峰值 allocated 在所有这些组合中都约为 44.34 GiB。
- 梯度归约 pass 匹配到 926 项，前移 0 项。归约输入来自 844 个缩放节点和 82 个补齐节点。该版本的重排逻辑把缺少反向阶段标记的这些前置节点当作边界，归约仍集中在输出前。[参数预取](../../passes/overlap/overlap_param_gather.py) · [梯度归约重排](../../passes/overlap/overlap_grad_comm.py)
- 独立的分桶短测中，all-gather 从 1849 次降到 1445 次，reduce-scatter 仍是 926 次。仅分桶时吞吐为 360.84 tokens/s，同批全关为 364.92。分桶与两项重排同时开启时为 361.02，同批仅开两项重排为 356.10。各组峰值 allocated 仍约 44.33 GiB，组合配置下 reserved 从 51.48 降至 48.46 GiB。首步耗时由 374 秒增至约 466 秒，包含编译和 graph pass 时间。
- 重复基线的吞吐相差约 3.2%，每组只有 5 个计入平均值的步。上述吞吐差值不足以稳定排序。重排精度检查使用了相同的初始权重和输入，8 张卡第 1 步的梯度与更新后权重摘要逐位相同。后续 loss 最大绝对差约 1.92e-6，与全关复跑的波动量级一致。

## Profiler 记录中的 Host 同步

关闭通信重排和分桶的另一次图执行采样中，rank 0 第 3 步的一次 `aten::_to_copy` 约 62.31 ms，其中约 62.23 ms 是 `aclrtSynchronizeStream`，实际设备到主机复制约 24 µs。FX 中可定位到 MoE EP 分发前 `ep_split_sizes()` 读取两项 `int64` split sizes。Host 同步等待此前提交的设备工作完成，因此长的 Host span 要结合设备队列判断，不能把同时间窗里的全部耗时归给某次 all-gather。该采样用于定位吞吐瓶颈，显存峰值来自前面的分阶段记录。

## 原始记录索引

表格整理自以下试验产物。目录名与相对文件名保留用于核对已有副本。

| 目录 | 记录 |
| --- | --- |
| `dsv41-vram-compare.kAYJnf` | `graph.log`、`eager.log` 中的 `VRAM_AUDIT` 和 step 指标，`init-audit.log` 中的 `INIT_VRAM` |
| `dsv41-fsdp-overlap.GqWfPd` | `baseline/ranks/` 下 rank 4 的 `stderr.log`，含 632 MiB OOM 和 FX 栈 |
| `dsv41-fsdp-overlap-s512.rFpYX4` | 各组的 `audit-*.jsonl` 和 `torchrun.log`，包括 `baseline_repeat` |
| `dsv41-fsdp-bucketing.fo4lvS` | 各组的 `audit-*.jsonl` 和 `torchrun.log` |
| `dsv41-fx-trace-lite.TIJt0Q` | `graph_rank0.py`、`trace_correlations.txt`、rank 0 的 `ASCEND_PROFILER_OUTPUT/trace_view.json` |
