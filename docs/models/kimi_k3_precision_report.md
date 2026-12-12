# Kimi K3 训练精度问题与验证记录

> **单模块诊断**　[2026-12-12 decoder 输入梯度和参数梯度对照](kimi_k3_decoder_precision.md) 覆盖 32 个模块及独立的投影和 AttnRes 测试。当前模块反向尚未全部对齐。

> **2026-12-12 更新**　[逐步同权重回放、监督消融与 FP32 对照](kimi_k3_gradient_diagnosis.md) 已补充。400 条图文记录来自 128 条本地记录，原图和像素去重后均为 5 种。下文保留 12 月 11 日的历史实验。

整理日期为 2026-12-11。本文汇总源模型组件对照、单卡与多卡 Trainer 对照，以及同拓扑 DCP 续训。三类实验分别回答计算是否符合源模型、并行后训练轨迹差多少、重启能否恢复同一条轨迹。

原始日志、配方、图表和诊断脚本保存在当前工作区的 `output/`。纯文本通过 `scripts/train_lm.py` 启动，图文通过 `scripts/train_vl.py` 启动。纯文本启动脚本〔1〕 · 图文启动脚本〔2〕 · 图文诊断脚本〔3〕

## 2026-12-11 的结论

| 问题 | 当前证据 |
| --- | --- |
| TP＋SP 的 Latent MoE token 布局 | 已修正。MoE 直接处理本 rank 的序列分片，EP 按专家分派这些 token，复制参数归约不同 token 的梯度贡献。 |
| 紧邻单卡参考的纯文本训练 | 100 步最大 Loss 相对差 **0.0701%**，裁剪前梯度范数最大相对差 **0.793%**。 |
| 图文混训的跨拓扑精度 | 整网完成 100 步，最大 Loss 相对差 **0.232%**，梯度范数最大相对差 **5.85%**。首步误差起于 decoder 的 TP 行投影，MoE 的 top-k 切换放大了差异。 |
| ViT 是否造成图文尖峰 | 首步 ViT、projector 和 decoder 输入逐位一致。第 59 步回放单卡 projector 输出后，范数差仍为 **6.02%**。回放单卡专家 ID 后降至 **2.81%**。 |
| 图文 DCP 续训 | 八卡从第 90 步恢复，第 91–100 步的数据、QB 计数、Loss 和裁剪前梯度范数逐步对齐。标量按日志精度比较。 |

## 实验基线与比较口径

- 模型源码固定在 HF revision `c7945ea0e737dcaddd22c68ddb7639b1407c081c`。当前 Trainer 数据来自 `ce120923` 基线及包含 SP 布局和 FP32 行投影改动的本地工作树。主实验使用同一个 8 层裁剪模型，保留 6 层 KDA、2 层 Gated MLA、AttnRes、dense SiTU、7 层 Latent MoE、2 层视觉塔及 projector。[迁移记录](kimi_k3_migration_log.md) · 对齐前的权重校验〔4〕
- 硬件为 Ascend 910B3，PyTorch 与 torch_npu 2.13，CANN 9.2。使用 BF16 模型计算、FP32 主参数和梯度归约、AdamW、学习率 `1e-5`。100 步配对使用 seed `99173`、PyTorch 确定性模式（`warn_only`）及 `HCCL_DETERMINISTIC=true`。两组各自从逻辑等价的模型权重和全新的优化器开始。纯文本配置〔5〕 · 图文配置〔6〕
- 每一步按输入、shift 后的标签和真实有效监督量对齐。图文进一步核对像素哈希和 CP/SP 特征索引。表中的梯度范数均为全局 **裁剪前** 范数。相对差以对应单卡指标为分母，张量相对 L2 以参考张量的 L2 范数为分母。

## 源模型组件与算子对照

| 对照项 | 实测 | 范围与决定 |
| --- | --- | --- |
| K3 RMSNorm 与 CANN 融合 RMSNorm | 融合路径相对 K3 的输出、输入梯度、权重梯度 L2 误差分别为 **0.279%、0.284%、0.334%**。融合结果与复现其舍入顺序的参考逐位一致。 | K3 先以 FP32 归一化，把归一化结果转回输入 dtype，再乘权重。融合算子在乘完权重后统一舍入。显式拆成两步可逐位复现 K3，本地 `KimiRMSNorm` 保留源模型顺序。 |
| Gated MLA 与源模型 eager attention | 同权重、8 token 用例的输出和投影参数梯度逐位一致，输入梯度相对 L2 约 `3.71e-8`。 | 单模块对照使用共同的 source-eager attention，TP/CP 的独立覆盖使用组件测试。 |
| 单卡 KDA AscendC 与 eager | 单模块 100 步梯度范数最大相对差 **0.118%**。早期 4 层混合裁剪模型的 100 步平均 Loss、梯度范数相对差分别为 **0.0386%** 和 **1.58%**。 | 两组使用相同初始化与合成 token。4 层实验主要隔离 KDA/短卷积后端，Gated MLA 在两边用同一个 family。 |
| ViT＋projector eager 与源实现 | NPU 的 2 层 FP32/BF16 对照，以及 27 层 BF16 图像与多帧输入对照，均在被测前向、激活梯度、参数和输入梯度上逐位一致。 | 另用真实 SimpleVQA 验证了单图前后向。 |
| ViT SDPA 与源 eager | 第一层 RoPE 后 Q/K 逐位一致，偏差从 attention 输出开始。27 层用例的视觉塔、projector 输出最大相对 L2 分别为 **1.58%** 和 **1.69%**，参数与输入梯度最大为 **2.74%**。 | NPU BF16 SDPA 走不同的 attention 核与累加、舍入顺序。图文 100 步及其回放使用 eager。 |

RMSNorm 数据〔7〕 · Gated MLA 数据〔8〕 · KDA 单模块〔9〕 · 单卡混合裁剪模型〔10〕 · 视觉逐层数据〔11〕 · SDPA 算子探针〔12〕

## TP/SP 问题的定位与修复

1. **先建立可比较的 Trainer 基线。** `fdf01baa` 曾因 AttnRes 分片声明遗漏、KDA 参数初始化、分片词嵌入 `padding_idx` 越界、packed metadata 转发和条件分支的 FSDP 预取顺序阻塞。修复后用标准 Trainer 入口执行，去掉临时的初始化和转发补丁。单卡同文档 BSND/TND 的 logits 逐位一致，修改第一篇文档时第二篇的 logits 保持一致。初始矩阵与诊断〔13〕 · [修复记录](kimi_k3_migration_log.md)
2. **关闭 SP 的旧 TP2 有反向语义问题。** 首步范数从单卡 `15.0367` 增至 `17.3531`（**+15.41%**），固定前向和路由后仍为 `17.3270`。LM head 词表分片的 hidden 梯度在复制输入边界缺少合并，Attention 和 Dense MLP 的列并行入口也有同类问题。TP 切分专家的自定义反向与复制 loss 的 FSDP 缩放组合后，部分权重梯度范数约为参考的一半。逐项诊断补偿后为 `15.0325`。当前对照约定 TP 与 SP 一起开启，这组诊断用于解释历史偏差。逐项 TP2 回放〔14〕
3. **开启 SP 后修正 Latent MoE 的 token 所有权。** 原实现把已经按序列切开的输入声明为 `Replicate`，EP 又按复制输入切了一次，部分 token 漏算，另一些 token 的结果错位。仅在 MoE 前 gather、后切回的诊断恢复了前向，同时复制 gate/latent 参数可能在两卡上对同一完整序列计算 dW，再被 FSDP 归约两份。当前在 CP 和 TP/SP 的序列维声明 `Shard(1)`，路由侧使用本地 token，权重在 EP 专家轴为 `Shard(0)`。共享专家有自己的 gather 和 reduce-scatter，QB 只统计各 rank 实际拥有的 token。八卡 TP2＋SP＋EP2 的 10 步最大梯度范数差由 **5.59% 降为 0.470%**。错误归因〔15〕 · 修复验证〔16〕 · [MoE 布局代码](../../hyper_parallel/models/kimi_k3/components/parallel_moe.py)
4. **处理 BF16 行投影在前向引入的残差。** 分片 GEMM 各自累加，再按 TP 规约。即使局部结果和规约保留 FP32，累加顺序也可能让少数结果在转回 BF16 时跨过舍入点。`fp32_row_parallel` 对 8 个注意力 `o_proj` 和 8 个 SiTU `down_proj` 保留 BF16 操作数、FP32 局部输出和规约，并在发布 SP 分片时转回 BF16。早期同权重纯文本首步，logits 最大相对 L2 从 **12.46% 降为 2.05%**，专家集合变化从 **125 降为 1 次**。完整宽度 GEMM 用于诊断，它依赖额外的 TP 聚合。10 步中不同投影方案的梯度范数误差需单独比较。行投影 A/B〔17〕 · [当前实现](../../hyper_parallel/components/modules/linear/linear.py)

## Trainer 跨拓扑结果

### 10 步纯文本 TND

逐步同权重、同数据、同学习率。每步 8 个样本和 496 个有效监督 token，启用 FP32 行投影。

| 拓扑 | Loss 平均绝对差 | 裁剪前梯度范数最大相对差 |
| --- | ---: | ---: |
| TP2＋SP＋EP1 | 0.00229 | 0.321% |
| TP2＋SP＋EP2＋FSDP4＋EDP4 | 0.00182 | 0.630% |
| TP2＋SP＋CP2＋EP4＋FSDP4＋EDP2 | 0.00218 | 0.511% |

逐步数据〔18〕 · 拓扑覆盖报告〔19〕

### 100 步单卡与八卡

八卡使用 TP2＋SP＋CP2＋EP4＋FSDP4＋EDP2，逻辑 DP2。纯文本使用 64-token WikiText TND，图文每步使用 4 条 SimpleVQA 和 4 条 WikiText。图文共 400 条图文样本和 400 条纯文本，取自 128 张不同图片，最长边等比缩放至 168 像素。每张图产生 36 个视觉 token，100 步实际共 26,003 个有效监督 token。图文序列为 164–169 token，纯文本混合项为 40 token。模态、序列长度、监督密度随配方一起变化。

| 工作负载 | Loss 平均绝对差 | Loss 最大相对差 | 梯度范数平均绝对差 | 梯度范数最大相对差 | 第 100 步 Loss，单卡／八卡 | 第 100 步 Norm，单卡／八卡 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 纯文本 | 0.002675 | 0.0701%（步 59） | 0.0198475 | 0.793%（步 88） | 12.1123 / 12.1132 | 7.83905 / 7.81614 |
| 图文混合 | 0.006563 | 0.232%（步 70） | 0.1546723 | 5.85%（步 59） | 9.96817 / 9.96007 | 10.5397 / 10.6437 |

纯文本 CSV〔20〕 · 纯文本原版 TrainingLogParser 四图〔21〕 · 图文 CSV〔22〕 · 图文原版 TrainingLogParser 四图〔23〕

## 图文差异为什么更大

在同一图文首步内，纯文本样本的 top-k 专家集合全部一致，图文样本出现 16 次专家集合切换。ViT patch embedding、两层视觉 block、projector 和融合后的 decoder 输入均逐位一致。每个真实样本的 36 行图像特征都正确写入对应序列片段。第一处差异在第 0 层 KDA `o_proj`，八个样本共 20 个元素不同，最大绝对差 `6.10e-5`。首步逐层对照〔24〕

| 八卡首步诊断 | 图文抽样 logits 最大相对 L2 | 图文专家集合变化 |
| --- | ---: | ---: |
| 原路径 | 2.41% | 16 / 4,634 |
| 回放单卡专家 ID，保留八卡实时路由权重 | 0.66% | 0 / 4,634 |
| 16 个行投影重算完整宽度 GEMM，保留真实 top-k | 0% | 0 / 4,634 |

这里的 logits 每个 token 取前 256 个词表维度，专家变化以有效 token × MoE 层计数。完整宽度组前向逐位对齐之后，projector 输出收到的梯度仍有最高 **1.45%** 的相对 L2 差异，projector 参数主梯度约有 **0.63%–0.67%** 的差异。同图文配方的分轴对照中，FSDP2/DP2、CP2/FSDP2 首步 decoder 前向逐位一致，TP2＋SP 首步就在第 0 层复现差异。三组 10 步范数最大相对差分别为 **0.162%、1.45%、1.24%**。首步消融与分轴对照〔25〕

重跑至第 61 步逐步复现原日志。**第 59 步 98.3% 的梯度范数平方差**来自 decoder 注意力与其他文本参数，第 61 步为 **95.1%**。第 59 步两组视觉塔与 projector 的合计梯度范数约 `1.1e-4`，整网为 `10–11`。以同一个八卡第 58 步 DCP 做两组回放，单卡第 59 步梯度范数为 `10.4796`。

| 第 59 步八卡实验 | 梯度范数 | 相对单卡 | 专家集合变化 |
| --- | ---: | ---: | ---: |
| 原路径 | 11.0925 | +5.85% | 414 |
| 回放单卡 projector 输出，保持原反向 | 11.1104 | +6.02% | 407 |
| 回放单卡专家 ID，保留实时权重 | 10.7744 | +2.81% | 0 |

同一批图文输入下，令视觉特征逐位对齐后仍复现尖峰。回放专家 ID 令范数绝对差缩小约 **52%**，剩余差值覆盖前 58 步累积的参数差异和当前步连续数值的反向差异。第 58–61 步梯度分组〔26〕 · 视觉回放〔27〕 · 路由回放〔28〕

### 当前 vision 的并行方式

| 并行维度 | 八卡图文路径 |
| --- | --- |
| FSDP4 | 在 DP2 × CP2 形成的 dense 域切权重。ViT 各 block 与 projector 独立包装和预取。以 `vision_tower.encoder.blocks.0.wqkv.weight` 为例，`[192,64]` 的权重局部分片为 `[48,64]`，布局为 `Shard(0)` × TP `Replicate`。 |
| DP2 | 两个数据副本拿不同样本。纯文本副本跑零输入视觉占位前向以匹配 FSDP 集合通信，该输出梯度全零。 |
| CP2＋TP2/SP | 同一个 DP 副本内 4 张卡都计算整张图和完整 projector 输出。CP/SP 切的是 decoder token 序列，按 `image_feature_indices` 把对应特征写入本 rank 的 token 片段。实测 400 条图文记录对应 1,600 次真实像素的 rank 前向。 |
| EP4 | 用于 decoder 的 Latent MoE。视觉参数归 dense FSDP 域。 |

[VLM 接入配置](../../hyper_parallel/models/kimi_k3/README.md) · 实测参数布局〔29〕 · [特征分配](../../hyper_parallel/models/kimi_k3/packed_runtime.py) · 视觉参数实际更新〔30〕

## 续训证据与验证边界

- **图文同拓扑续训。** 八卡第 90 步 DCP 包含模型、AdamW、调度器、数据游标、RNG 和 QB 状态。恢复后，第 91–100 步的输入哈希、7 层 QB 计数、Loss 和裁剪前梯度范数逐步一致。连续运行第 90–100 步期间检查的 18 个视觉参数全部发生更新。图文续训结论以数据、计数和日志标量为口径。DCP 检查〔31〕 · 逐步对照〔32〕 · 恢复日志〔33〕
- **历史纯文本 DCP。** 八卡第 2 步恢复到第 3 步的独立实验，836 个模型 chunk 和双方共有的 1,564 个优化器 chunk 逐位一致。恢复额外分配了 108 个零动量 chunk，对应保存时没有梯度的参数。历史续训证据〔34〕
- **仍需闭合的精度点。** 图文跨拓扑的范数尖峰仍在。固定路由的单步消融无法量化前序参数漂移与本步反向舍入各自的份额。四卡 KDA dense/packed halo 还有一处 `k_conv1d.weight` 梯度容差超出，上游 `5f347895` 在同一位置复现。27 层视觉 SDPA 对照仍保留前述偏差。图文诊断〔25〕 · [KDA halo 记录](kimi_k3_migration_log.md)
- **验收范围。** 当前证据覆盖裁剪权重、选定拓扑、WikiText 与 SimpleVQA 的原生 eager Trainer。完整规模官方权重、真实视频训练及更长图文收敛属于待测范围。Codegen sidecar 缺少 `KimiRMSNorm` 的 inline 声明，涉及的 100 步数据来自原生 Trainer。[原生 Trainer 与 Codegen 记录](kimi_k3_migration_log.md)

<details>
<summary>本地实验文件索引</summary>

编号对应实验工作区中的相对路径。原始日志、临时探针和训练产物保存在本地，不随仓库分发。

| 编号 | 本地路径 |
| --- | --- |
| 1 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/run.sh` |
| 2 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/run.sh` |
| 3 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/vlm_probe.py` |
| 4 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/initial-weights.json` |
| 5 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/mixed8.yaml` |
| 6 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/mixed8.yaml` |
| 7 | `output/kimi_k3_trainer_repair/rmsnorm_review/metrics.json` |
| 8 | `output/kimi_k3_ascendc_precision/gated_mla_source_parity.json` |
| 9 | `output/kimi_k3_ascendc_precision/comparison.json` |
| 10 | `output/kimi_k3_ascendc_precision/hybrid_kimi_k3_comparison.json` |
| 11 | `output/kimi_k3_trainer_repair/vision_parity/results.json` |
| 12 | `output/kimi_k3_trainer_repair/vision_parity/sdpa_explanation.json` |
| 13 | `output/kimi_k3_matrix_fdf01baa/report.md` |
| 14 | `output/kimi_k3_trainer_repair/tp_ce120923/report.md` |
| 15 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/sp_backward/report.md` |
| 16 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/sp_fix/report.md` |
| 17 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/sp_backward/tp_error_source/native-fp32-report.md` |
| 18 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/precision-results.json` |
| 19 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/report.md` |
| 20 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/raw-metrics-100.csv` |
| 21 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/deterministic_100/training-log-parser-charts.png` |
| 22 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/raw-vlm-100.csv` |
| 23 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/training-log-parser-charts.png` |
| 24 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/mixed8_probe-comparison.json` |
| 25 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/report.md` |
| 26 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/mixed_late-comparison.json` |
| 27 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/mixed_late_same_features-comparison.json` |
| 28 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/diagnosis/mixed_late_fixed-comparison.json` |
| 29 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/evidence/mixed8/check/optimizer_layout_initial.json` |
| 30 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/visual-update-90-100.json` |
| 31 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/checkpoint90.json` |
| 32 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/comparison.json` |
| 33 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/mixed_resume_retry.log` |
| 34 | `output/kimi_k3_trainer_repair/all8_dcp_resume_comparison.json` |

</details>
