# DeepSeek V4.1 Flash A5 双机训练验证报告

## 1. 核心结果

- **性能**　A5 双机共 16 卡，eager 与 GraphCompiler 各完成 100 个优化器步。末 20 步中，GraphCompiler 平均步耗时由 **32.442 秒**降至 **29.979 秒**（−7.59%），平均吞吐由 **2,011.67** 增至 **2,175.50 tokens/s**（+8.14%）。
- **精度**　100 步的总 loss、主损失、路由辅助损失和 grad norm 在日志显示精度下逐步一致。总 loss 从 **12.7932** 降到 **4.89479**。
- **显存**　日志记录的峰值 allocated 为 eager **30.62 GiB**、GraphCompiler **70.81 GiB**，峰值 reserved 分别为 **44.87 GiB** 和 **75.38 GiB**。

## 2. 实验配置

实验于 2026 年 12 月 3 日在 Ascend **A5 双机**环境完成。配置以本次 GraphCompiler 任务导出的配置为准，比较数据来自两种模式的 100 步训练日志。启动参数见 [双机训练入口](../../hyper_parallel/compile/examples/dsv41_graph/README.md#two-nodes-with-eight-ascend-npus-each)。

| 项目 | 设置 |
| --- | --- |
| 硬件 | 2 台 A5，每台 8 张 NPU，共 16 卡 |
| 模型 | 基于 DeepSeek-V4.1-Flash 的 40 层纯文本训练配置 |
| 并行 | FSDP8、TP2/SP、EP2、专家 EDP8，CP 和 PP 均为 1 |
| 数据 | WikiText-2 训练集，在线 packing，最大序列长度 4096 tokens |
| Batch | 全局 batch size 16，micro batch size 1 |
| 训练 | BF16、全量激活重计算、Muon（部分参数使用 AdamW）、恒定学习率 `1e-4` |
| 初始状态 | GraphCompiler 配置记录 seed 42、全确定性开启，从 step 0 checkpoint 仅恢复模型权重 |

### 与官方发布版的差异

| 组件 | 官方 DeepSeek-V4.1-Flash | 本次训练 |
| --- | --- | --- |
| 文本解码器 | 40 层 | 保留全部 40 层 |
| 文本宽度 | hidden size 5120、64 个注意力头、专家中间维度 2304 | 保留原宽度，`text_parameter_divisor: 1` |
| MoE | 每层 384 个路由专家，激活 6 个路由专家和 1 个共享专家 | 每层裁至 16 个路由专家，保留每 token 的专家激活数 |
| Engram | 位于层索引 1、14，`head_dim=256`，两张表分别有 384,006,168 和 384,016,682 行 | 保留两个层位，`head_dim=32`，两张表分别缩至 2,946 和 6,076 行 |
| 视觉塔和 DSpark | 含视觉塔与 DSpark | 关闭视觉塔和 DSpark，仅训练文本 |

4K 是本次训练的序列长度。模型保留发布版 40 层文本主干的注意力压缩配置（比例 0、2、1 分别对应 2、18、20 层）、KV/Indexer 源层和位于层索引 20 的分层候选池。 [官方发布配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)

## 3. 性能对比

末 20 步对应第 **81–100 步**。平均步耗时和吞吐分别对日志中的 `performance/step_time`、`performance/tokens_per_second` 取算术平均。显存取 100 步日志中上报的峰值 allocated 和 reserved，按 GiB 计。该指标在 rank 0 所属的 DP+CP 指标组内取设备最大值。

| 指标 | eager | GraphCompiler | GraphCompiler 相对 eager |
| --- | ---: | ---: | ---: |
| 平均步耗时（秒，第 81–100 步） | 32.442 | 29.979 | −7.59% |
| 平均吞吐（tokens/s，第 81–100 步） | 2,011.67 | 2,175.50 | +8.14% |
| 进度条累计耗时（100 步） | 59 分 16 秒 | 56 分 18 秒 | −5.01% |
| 峰值 allocated（GiB） | 30.62 | 70.81 | +40.19 GiB |
| 峰值 reserved（GiB） | 44.87 | 75.38 | +30.51 GiB |

## 4. 精度对比

将两组日志按全局优化器步对齐。总 loss、主损失、路由辅助损失、grad norm 和单步有效 token 数均为 **100/100 步一致**。总 loss 的最大绝对差为 **0（日志显示精度）**。

| 指标 | 第 1 步 | 第 25 步 | 第 50 步 | 第 75 步 | 第 100 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 总 loss（两组） | 12.7932 | 7.63762 | 6.48790 | 5.71771 | 4.89479 |
| grad norm（两组） | 8.31250 | 3.01562 | 2.20312 | 1.73438 | 1.87500 |

![A5 双机 100 步 loss 对照。上图两条曲线全程重合，下图的逐步差值为零。](assets/dsv41_a5_2node/loss_comparison.png)

[查看逐步性能与精度数据（CSV）](assets/dsv41_a5_2node/step_metrics.csv)
