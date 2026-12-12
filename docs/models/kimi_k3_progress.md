# Kimi K3 训练接入进展

## 2026-12-12 整改后状态

PR #1758 已同步主仓 `01ac4f08`。训练实现 `568d3dce` 已纳入 SP 布局和 FP32 行投影修复，支持 MoonEP、Grouped GEMM 和 QB 训练状态恢复。八卡裁剪模型通过原生 Trainer 完成纯文本及图文各 100 步训练。

| 对照 | Loss 最大相对差 | 裁剪前梯度范数最大相对差 |
| --- | ---: | ---: |
| 纯文本 | 0.06756% | 0.88803% |
| 图文混训 | 0.28711% | 5.92075% |

图文混训的梯度范数仍有 50 步超出诊断阈值。400 条图文训练记录来自 128 条本地记录，只有 5 种不同的图片内容。后续逐模块回放发现，TP 列投影的输入梯度和 CP 分段累加的权重梯度需要分开处理。分支升精度只做了诊断，额外通信尚未优化。

- [训练样例和使用说明](../../hyper_parallel/models/kimi_k3/README.md)与[迁移及整改记录](kimi_k3_migration_log.md)
- [单模块前反向诊断](kimi_k3_decoder_precision.md)与[整网梯度和 FP32 对照](kimi_k3_gradient_diagnosis.md)
- [早期精度记录](kimi_k3_precision_report.md)与[整改前的代码审查](kimi_k3_pr1758_review.md)

## 整改前的实验记录

以下记录对应 `ce120923` 及当时工作区的 SP 布局、FP32 行投影修改，依据截至 2026-12-11 的日志整理。章节中的待办事项保留当时状态。

### 1. 四个代码审查方向的完成情况

| 范围 | 已完成的工作 | 验证结果与边界 |
| --- | --- | --- |
| 模块对照 | [模型声明](../../hyper_parallel/models/kimi_k3/kimi_k3_spec.py)复用 KDA、Gated MLA、SiTU、LM head 和视觉 projector。AttnRes 保留源模型的历史状态，调用公共计算。K3 RMSNorm 保留源码舍入顺序。 | Gated MLA 在源 eager 对照中输出和投影参数梯度逐位一致。单卡 ViT 与 projector 在 2 层和 27 层 eager 用例中，被测前向和反向逐位一致。SDPA 另有偏差。 |
| 整网串联 | 保留固定版本 HF 源模型的 decoder 和图文融合。修复 17 个 AttnRes 投影的分片声明、6 层 KDA 初始化、分片词嵌入的 padding 行，以及 `shift_labels` 和 packed 边界的传递。 | [TextTrainer](../../scripts/train_lm.py) 已跑通 BSND 和 TND。单卡等价文档的布局探针中 logits 逐位一致，文档间无串扰。[VLMTrainer](../../scripts/train_vl.py) 已用真实像素完成更新。 |
| 多维并行 | [独立专家](../../hyper_parallel/models/kimi_k3/components/independent_experts.py)按投影堆叠为三维权重，EP 用 `Shard(0)` 分配完整专家，移除 K3 对 RaggedShard 的依赖。[MoE 输入](../../hyper_parallel/models/kimi_k3/components/parallel_moe.py)在 CP 和 TP＋SP 上按序列 `Shard(1)`，EP 直接分派本地 token。 | 原先失败的四卡 TP2＋EP2＋EDP2 已完成 3 步并从 DCP 回放。修复 SP 重复切分后，八卡 TP2＋SP＋EP2 的 10 步梯度范数最大相对差从 5.59% 降至 0.470%。这组对照使用 BF16 行投影。 |
| Trainer 生命周期 | 分离视觉、decoder 和专家的 FSDP 预取。Trainer 在每次优化器更新后，用分位数均衡（Quantile Balancing，QB）更新 7 层 MoE 的路由偏置。DCP 保存偏置和更新计数。 | 八卡图文从第 90 步恢复后，第 91–100 步的输入哈希和 QB 计数一致，Loss 与裁剪前全局梯度范数按日志精度逐步相同。尚未逐张量核对这次图文续训的全部最终状态。 |

早期 `fdf01baa` 的 19 种拓扑、57 份文本配置均通过预检，实际训练只覆盖其中部分组合。`c8b02bcc` 修复了 Trainer 启动及续训问题，`ce120923` 改用专家轴分片。旧版关闭 SP 的 TP2 首步范数高约 15.41%，当前精度对照在开启 TP 时同时开启 SP。

[历史问题和修复过程](kimi_k3_migration_log.md) · 专家权重与优化器迁移对照〔1〕 · SP 修复验证〔2〕 · 图文续训对照〔3〕

### 2. 单卡与八卡的 100 步对照

模型来自 HF revision `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，使用裁剪权重，保留 6 层 KDA、2 层 Gated MLA、AttnRes、1 层 dense SiTU、7 层 Latent MoE、2 层 ViT 和 projector。纯文本训练不执行真实图像计算。

八卡采用逻辑 DP2、TP2＋SP、CP2、EP4、FSDP4、EDP2。单卡和八卡从等价模型权重和新优化器开始，每步 8 个样本，使用真实 top-k。随机种子为 `99173`，开启 HCCL 确定性及 PyTorch 确定性模式（`warn_only`）。显式启用 `fp32_row_parallel`，让 16 个行投影以 BF16 输入计算、FP32 输出和规约，再转回 BF16。

| 数据 | Loss 最大相对差 | 梯度范数平均相对差 | 梯度范数最大相对差 | 范数相对差超过 1% 的步数 | 超过 3% 的步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText，64 token TND | 0.0701% | 0.249% | 0.793%（第 88 步） | 0 / 100 | 0 / 100 |
| 每步 4 条 SimpleVQA＋4 条 WikiText | 0.232% | 1.431% | **5.85%（第 59 步）** | 51 / 100 | 10 / 100 |

按原始 CSV 逐步计算 `abs(八卡值 - 单卡值) / abs(单卡值)`，梯度范数取全局裁剪前的值。1% 和 3% 用于描述误差分布，项目尚未据此判定验收通过。图文第 59、61 步均超过 5%。两组的序列长度、监督密度和数据组成也不同，无法仅凭这两行结果把差异归因于 ViT。

图文训练共使用 400 条图文和 400 条文本，含 14,400 个视觉 token、26,003 个有效监督 token。对比连续训练第 90 和 100 步的权重，检查的 18 个视觉塔及 projector 参数全部发生更新。

原始数据与 TrainingLogParser 截图保存在本工作区的 `output/` 下。纯文本 CSV〔4〕 · 纯文本原图〔5〕 · 图文 CSV〔6〕 · 图文原图〔7〕 · 视觉参数更新〔8〕

### 3. 图文精度定位到了哪里

1. **已核对视觉输入和融合。** ViT 采用 eager，权重在 DP2 × CP2 的 FSDP4 域分片，在 TP 轴复制。同一数据副本内四个 rank 各自处理整张图，融合时按 CP/SP 的 token 位置取特征。首步像素、ViT、projector 和融合后的 decoder 输入逐位一致。
2. **首个前向差异出现在第 0 层 KDA 的 `o_proj`。** TP 分片计算后有 20 个元素不同，最大绝对差为 `6.10e-5`。首步图文样本中，按有效 token 和 MoE 层统计的 4,634 次路由有 16 次选中了不同的专家集合。诊断时将 16 个行投影改为完整宽度计算，专家集合、各层输出及抽查的 logits（每个 token 前 256 个词表维度）均对齐，但 projector 输出收到的梯度仍有最高 1.45% 的相对 L2 差异。
3. **路由会放大差异，仍有部分误差待解释。** 第 59 步单卡范数为 `10.4796`，八卡为 `11.0925`。两者梯度范数平方差的 98.3% 来自 decoder 注意力及其他文本参数。八卡回放单卡视觉特征后，范数相对差为 6.02%。改为只回放专家 ID、保留实时路由权重后，相对差降至 2.81%。两次回放都用八卡第 58 步的状态，单卡沿用自己的训练轨迹，因此还无法分开前 58 步的参数漂移和第 59 步的反向误差。

[完整精度报告](kimi_k3_precision_report.md) · 首步、分轴与第 59 步对照〔9〕 · 视觉模块独立对照〔10〕

### 4. 待验证项与建议顺序

| 优先级 | 尚未完成的实验 | 要回答的问题 |
| --- | --- | --- |
| 1 | 单卡和八卡都加载同一份第 58 步 DCP〔11〕的模型权重和路由偏置，固定第 59 步数据，保留真实 top-k，对比逐层路由及分组梯度。 | 消除历史参数差异后，单步还能复现多大的偏差？若仍有明显差异，再对照完整宽度投影并追踪首个反向差异。 |
| 2 | 将图文 DP2＋FSDP2、TP1、CP1 的 10 步对照延长到 100 步。 | 这组前 10 步的范数最大相对差为 0.162%，延长后能否保持接近单卡？ |
| 3 | 八卡保留 TP2＋SP、EP4、FSDP4、EDP2，改为 CP1、逻辑 DP4，固定全局样本及顺序。 | 取消上下文切分后尖峰是否减少？对照时一并核对 DP 变化带来的样本分配与归约顺序。 |

另有三项独立问题待处理。视觉 SDPA 与源 eager 仍有数值偏差，四卡 KDA halo 的卷积权重梯度有一项超出容差且上游可复现，Codegen 仍缺少 `KimiRMSNorm` 的 inline 声明。完整官方权重、真实视频训练、跨拓扑完整状态续训和长期收敛均超出本轮实测范围。

<details>
<summary>本地实验文件索引</summary>

编号对应实验工作区中的相对路径。原始日志、临时探针和训练产物保存在本地，不随仓库分发。

| 编号 | 本地路径 |
| --- | --- |
| 1 | `output/kimi_k3_trainer_repair/packed_ep/checkpoint_comparison.json` |
| 2 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/sp_fix/report.md` |
| 3 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/comparison.json` |
| 4 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/raw-metrics-100.csv` |
| 5 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/training-log-parser-charts.png` |
| 6 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/raw-vlm-100.csv` |
| 7 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/training-log-parser-charts.png` |
| 8 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/visual-update-90-100.json` |
| 9 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/report.md` |
| 10 | `output/kimi_k3_trainer_repair/vision_parity/run.log` |
| 11 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/late_dcp/global_step_58` |

</details>
