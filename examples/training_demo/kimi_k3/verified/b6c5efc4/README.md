# Kimi K3 4K / 8K 实跑 YAML 与验证结果

训练源码为 [HyperParallel b6c5efc4](https://github.com/mindspore-ai/hyper-parallel/tree/b6c5efc4fba8aa8c89cd2f67ed77c88dc88d6cff)。单机 Ascend 910B3，CANN 9.3.0，PyTorch 与 torch_npu 2.13.0。共 256 份实跑 YAML，其中 4K 有 144 份，8K 有 112 份。全部使用逐头 Muon + AdamW。

[运行步骤和数据准备](../../README.md) · [输入文件摘要](inputs.csv) · [断点状态](checkpoints.csv) · [各组性能和算子布局](measurements.csv) · [EP2 逐组统计](ep2.csv)

## 按场景选择

| 场景 | 配置与结果 |
| --- | --- |
| TP 开关 SP 和 LP、TP4、混合并行、视觉并行、MTP、MoonEP、PP4、HSDP、重算、Swap、FSDP 通信优化 | [并行组合索引](cases/README.md) · [Logits、吞吐及通信采样](cases/parallel.csv) |
| 单卡与双卡、MBS 变化、EP2 长窗、扩缩卡、改变层数和宽度、单卡激活管理 | 下方基础配置表及 [EP2 对照](ep2.csv) |

共 225 次续训通过第 27–51 步逐步验收，基础验证 41 次，并行组合验证 184 次。按实际运行次数统计。TP2 + SP 在并行组合中重跑，作为单独切换 LP 的同卡对照。预热、基线、长窗及单独的性能采样不计入这 225 次。

## 基础配置与精度验收

每组精度基线在第 26 步保存完整断点，继续运行到第 51 步。续训候选从同一断点恢复，逐步核对输入摘要和学习率。每步要求 Loss 绝对差小于 0.01，裁剪前全局 Grad Norm 相对差不超过 5%。

下方 62 份基础配置中，25 步窗口 **41/41 组达标**。其中单卡对双卡 FSDP2、EP2、TP2 + SP、CP2 和 PP2 共 20/20 组达标，单卡 MBS 1 对 MBS 2 共 4/4 组达标。重复运行、性能采样及 125 步长窗单独统计。41 组共比较 1025 步，最大 Loss 绝对差为 0.0017703，最大 Grad Norm 相对差为 1.82%。

| 单卡基线 | 断点Loss | 每行位置 | 监督位置 | 监督占比 | 逐步数据 |
| --- | --- | --- | --- | --- | --- |
| [四层离线文本 4K](four-layer/llm-4k/baseline/config.yaml) | 6.658600 | 4096 | 4096 | 100.00% | [第 26 步](four-layer/llm-4k/baseline/steps.csv) |
| [四层离线文本 8K](four-layer/llm-8k/baseline/config.yaml) | 6.797072 | 8192 | 8192 | 100.00% | [第 26 步](four-layer/llm-8k/baseline/steps.csv) |
| [四层在线图文 4K](four-layer/vlm-4k/baseline/config.yaml) | 6.809563 | 4096 | 3839 | 93.73% | [第 26 步](four-layer/vlm-4k/baseline/steps.csv) |
| [四层在线图文 8K](four-layer/vlm-8k/baseline/config.yaml) | 7.272197 | 8192 | 7679 | 93.74% | [第 26 步](four-layer/vlm-8k/baseline/steps.csv) |

四组基线的非填充占比均为 100%。在线图文每行是一个完整对话，4K 为一张图片，8K 为两张图片。图像占位符影响前向计算，不参与文本损失。离线文本使用已移位标签，视觉塔和投影层保持冻结。

基础配置的默认模型为 4 层、隐藏宽度 2048，16 个专家选 4，KDA 和 MLA 交替，MTP 关闭。六层组保持宽度 2048，加宽组保持四层。除显存对照和 GBS 4 组外，GBS 为 2。除 MBS 2 对照外，MBS 为 1。固定种子 99173，启用框架和 HCCL 确定性。两次单卡 4K 离线文本基线使用相同预热权重，分别独立运行 51 步。51 步的 Loss 和 Grad Norm 均逐步完全一致。

点击配置名查看 YAML，点击最后一列查看逐步实测数据。断点来源列指向保存该断点的配置。预热断点只用于初始化权重。完整恢复包含双优化器、训练进度和数据游标。25 步对照以来源组的连续运行为参考。4K 文本的两个 125 步候选均以 `fsdp2-long` 为参考，单卡与 EP2 的直接比较见文末。

## 四层离线文本 4K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [warmup](four-layer/llm-4k/warmup/config.yaml) | 1 | 随机初始化，第 150 步保存 | 随机权重 | 1–175 | — | — | [完成](four-layer/llm-4k/warmup/steps.csv) |
| [baseline](four-layer/llm-4k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 150 步](four-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.65860](four-layer/llm-4k/baseline/steps.csv) |
| [resume](four-layer/llm-4k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-4k/resume/steps.csv) |
| [repeat](four-layer/llm-4k/repeat/config.yaml) | 1 | 重新运行基线 | [warmup 第 150 步](four-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | 0 | 0% | [51 步通过](four-layer/llm-4k/repeat/steps.csv) |
| [dp2](four-layer/llm-4k/dp2/config.yaml) | 2 | FSDP2 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0010817 | 0.6939% | [25 步通过](four-layer/llm-4k/dp2/steps.csv) |
| [ep2](four-layer/llm-4k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.001298 | 0.6693% | [25 步通过](four-layer/llm-4k/ep2/steps.csv) |
| [tp2](four-layer/llm-4k/tp2/config.yaml) | 2 | TP2 + SP | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.001241 | 0.8917% | [25 步通过](four-layer/llm-4k/tp2/steps.csv) |
| [cp2](four-layer/llm-4k/cp2/config.yaml) | 2 | CP2 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0011544 | 0.4659% | [25 步通过](four-layer/llm-4k/cp2/steps.csv) |
| [pp2](four-layer/llm-4k/pp2/config.yaml) | 2 | PP2，1F1B | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0010846 | 0.6185% | [25 步通过](four-layer/llm-4k/pp2/steps.csv) |
| [mbs2](four-layer/llm-4k/mbs2/config.yaml) | 1 | MBS 1 → 2 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.001255 | 0.5089% | [25 步通过](four-layer/llm-4k/mbs2/steps.csv) |
| [full](four-layer/llm-4k/full/config.yaml) | 1 | 四层全重算 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-4k/full/steps.csv) |
| [selective](four-layer/llm-4k/selective/config.yaml) | 1 | 选择性重算注意力 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-4k/selective/steps.csv) |
| [swap](four-layer/llm-4k/swap/config.yaml) | 1 | 卸载 MoE 激活 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-4k/swap/steps.csv) |
| [both](four-layer/llm-4k/both/config.yaml) | 1 | 注意力重算和 MoE 卸载 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-4k/both/steps.csv) |
| [fsdp2-long](four-layer/llm-4k/fsdp2-long/config.yaml) | 2 | 双卡长窗参考 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–151 | — | — | [完成](four-layer/llm-4k/fsdp2-long/steps.csv) |
| [ep2-long](four-layer/llm-4k/ep2-long/config.yaml) | 2 | 双卡 EP2 长窗 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–151 | 0.001451 | 1.043% | [125 步通过](four-layer/llm-4k/ep2-long/steps.csv) |
| [single-long](four-layer/llm-4k/single-long/config.yaml) | 1 | 单卡长窗 | [baseline 第 26 步](four-layer/llm-4k/baseline/config.yaml) 恢复 | 27–151 | 0.001653 | 1.305% | [125 步通过](four-layer/llm-4k/single-long/steps.csv) |

## 四层离线文本 8K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [baseline](four-layer/llm-8k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 150 步](four-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.79707](four-layer/llm-8k/baseline/steps.csv) |
| [resume](four-layer/llm-8k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/llm-8k/resume/steps.csv) |
| [dp2](four-layer/llm-8k/dp2/config.yaml) | 2 | FSDP2 | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.00091 | 0.9884% | [25 步通过](four-layer/llm-8k/dp2/steps.csv) |
| [ep2](four-layer/llm-8k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0006392 | 0.5554% | [25 步通过](four-layer/llm-8k/ep2/steps.csv) |
| [tp2](four-layer/llm-8k/tp2/config.yaml) | 2 | TP2 + SP | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0007744 | 0.49% | [25 步通过](four-layer/llm-8k/tp2/steps.csv) |
| [cp2](four-layer/llm-8k/cp2/config.yaml) | 2 | CP2 | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0006204 | 0.5724% | [25 步通过](four-layer/llm-8k/cp2/steps.csv) |
| [pp2](four-layer/llm-8k/pp2/config.yaml) | 2 | PP2，1F1B | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0006573 | 0.4408% | [25 步通过](four-layer/llm-8k/pp2/steps.csv) |
| [mbs2](four-layer/llm-8k/mbs2/config.yaml) | 1 | MBS 1 → 2 | [baseline 第 26 步](four-layer/llm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.000613 | 0.6064% | [25 步通过](four-layer/llm-8k/mbs2/steps.csv) |

## 四层在线图文 4K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [warmup](four-layer/vlm-4k/warmup/config.yaml) | 1 | 随机初始化，第 210 步保存 | 随机权重 | 1–210 | — | — | [完成](four-layer/vlm-4k/warmup/steps.csv) |
| [baseline](four-layer/vlm-4k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 210 步](four-layer/vlm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.80956](four-layer/vlm-4k/baseline/steps.csv) |
| [resume](four-layer/vlm-4k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/vlm-4k/resume/steps.csv) |
| [dp2](four-layer/vlm-4k/dp2/config.yaml) | 2 | FSDP2 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.000973 | 0.7206% | [25 步通过](four-layer/vlm-4k/dp2/steps.csv) |
| [ep2](four-layer/vlm-4k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0007217 | 0.9537% | [25 步通过](four-layer/vlm-4k/ep2/steps.csv) |
| [tp2](four-layer/vlm-4k/tp2/config.yaml) | 2 | TP2 + SP | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0008097 | 0.6164% | [25 步通过](four-layer/vlm-4k/tp2/steps.csv) |
| [cp2](four-layer/vlm-4k/cp2/config.yaml) | 2 | CP2 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0006828 | 0.4672% | [25 步通过](four-layer/vlm-4k/cp2/steps.csv) |
| [pp2](four-layer/vlm-4k/pp2/config.yaml) | 2 | PP2，1F1B | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0012152 | 0.5694% | [25 步通过](four-layer/vlm-4k/pp2/steps.csv) |
| [mbs2](four-layer/vlm-4k/mbs2/config.yaml) | 1 | MBS 1 → 2 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.000757 | 0.893% | [25 步通过](four-layer/vlm-4k/mbs2/steps.csv) |
| [dense](four-layer/vlm-4k/dense/config.yaml) | 1 | Dense 单行 | [baseline 第 26 步](four-layer/vlm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0010636 | 0.8975% | [25 步通过](four-layer/vlm-4k/dense/steps.csv) |

## 四层在线图文 8K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [baseline](four-layer/vlm-8k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 210 步](four-layer/vlm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 7.27220](four-layer/vlm-8k/baseline/steps.csv) |
| [resume](four-layer/vlm-8k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](four-layer/vlm-8k/resume/steps.csv) |
| [dp2](four-layer/vlm-8k/dp2/config.yaml) | 2 | FSDP2 | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.000788 | 0.8212% | [25 步通过](four-layer/vlm-8k/dp2/steps.csv) |
| [ep2](four-layer/vlm-8k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0008388 | 0.8834% | [25 步通过](four-layer/vlm-8k/ep2/steps.csv) |
| [tp2](four-layer/vlm-8k/tp2/config.yaml) | 2 | TP2 + SP | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0005789 | 0.7729% | [25 步通过](four-layer/vlm-8k/tp2/steps.csv) |
| [cp2](four-layer/vlm-8k/cp2/config.yaml) | 2 | CP2 | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0008279 | 0.681% | [25 步通过](four-layer/vlm-8k/cp2/steps.csv) |
| [pp2](four-layer/vlm-8k/pp2/config.yaml) | 2 | PP2，1F1B | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.000674 | 0.8369% | [25 步通过](four-layer/vlm-8k/pp2/steps.csv) |
| [mbs2](four-layer/vlm-8k/mbs2/config.yaml) | 1 | MBS 1 → 2 | [baseline 第 26 步](four-layer/vlm-8k/baseline/config.yaml) 恢复 | 27–51 | 0.0006956 | 0.5495% | [25 步通过](four-layer/vlm-8k/mbs2/steps.csv) |

## 改变批量与扩缩卡 4K

本组 GBS 4、MBS 1。双卡和四卡基线独立保存全量断点。混合并行打开 SP，扩缩卡只与各自的源拓扑比较。

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [baseline](four-layer/llm-gbs4-4k/baseline/config.yaml) | 2 | 连续训练，第 26 步保存 | [warmup 第 150 步](four-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.53613](four-layer/llm-gbs4-4k/baseline/steps.csv) |
| [shrink](four-layer/llm-gbs4-4k/shrink/config.yaml) | 1 | 双卡缩单卡 | [baseline 第 26 步](four-layer/llm-gbs4-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0006535 | 1.151% | [25 步通过](four-layer/llm-gbs4-4k/shrink/steps.csv) |
| [mix4](four-layer/llm-gbs4-4k/mix4/config.yaml) | 4 | 2 → 4，TP2 CP2 EP2 SP | [baseline 第 26 步](four-layer/llm-gbs4-4k/baseline/config.yaml) 恢复 | 27–51 | 0.000656 | 0.7242% | [25 步通过](four-layer/llm-gbs4-4k/mix4/steps.csv) |
| [fsdp4](four-layer/llm-gbs4-4k/fsdp4/config.yaml) | 4 | FSDP4 连续训练，第 26 步保存 | [warmup 第 150 步](four-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.53641](four-layer/llm-gbs4-4k/fsdp4/steps.csv) |
| [shrink2](four-layer/llm-gbs4-4k/shrink2/config.yaml) | 2 | 4 → 2，FSDP2 | [fsdp4 第 26 步](four-layer/llm-gbs4-4k/fsdp4/config.yaml) 恢复 | 27–51 | 0.0007615 | 0.8875% | [25 步通过](four-layer/llm-gbs4-4k/shrink2/steps.csv) |
| [expand8](four-layer/llm-gbs4-4k/expand8/config.yaml) | 8 | 4 → 8，TP2 CP2 EP4 SP | [fsdp4 第 26 步](four-layer/llm-gbs4-4k/fsdp4/config.yaml) 恢复 | 27–51 | 0.0008883 | 1.82% | [25 步通过](four-layer/llm-gbs4-4k/expand8/steps.csv) |

| 第32–51步 | 卡数 | P50毫秒 | P95毫秒 | 监督token/s | 每卡token/s | 峰值GiB |
| --- | --- | --- | --- | --- | --- | --- |
| [baseline](four-layer/llm-gbs4-4k/baseline/steps.csv) | 2 | 770.243 | 800.39 | 21385.85 | 10692.93 | 13.872039 |
| [shrink](four-layer/llm-gbs4-4k/shrink/steps.csv) | 1 | 840.847 | 849.623 | 19461.0 | 19461.0 | 19.150554 |
| [mix4](four-layer/llm-gbs4-4k/mix4/steps.csv) | 4 | 1221.821 | 1244.728 | 13390.76 | 3347.69 | 6.773347 |
| [fsdp4](four-layer/llm-gbs4-4k/fsdp4/steps.csv) | 4 | 311.798 | 316.221 | 52598.85 | 13149.71 | 10.543768 |
| [shrink2](four-layer/llm-gbs4-4k/shrink2/steps.csv) | 2 | 682.9 | 697.886 | 23921.81 | 11960.91 | 13.876171 |
| [expand8](four-layer/llm-gbs4-4k/expand8/steps.csv) | 8 | 647.76 | 656.87 | 25295.0 | 3161.88 | 5.426854 |

从四卡 FSDP 扩至八卡混合并行，单卡分配峰值从 10.544 GiB 变为 5.427 GiB，整机监督吞吐为四卡的 0.48 倍。卡数及并行策略同时改变，结论只适用于这组配置。

## 六层离线文本 4K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [warmup](six-layer/llm-4k/warmup/config.yaml) | 1 | 随机初始化，第 150 步保存 | 随机权重 | 1–175 | — | — | [完成](six-layer/llm-4k/warmup/steps.csv) |
| [baseline](six-layer/llm-4k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 150 步](six-layer/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.62184](six-layer/llm-4k/baseline/steps.csv) |
| [resume](six-layer/llm-4k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](six-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](six-layer/llm-4k/resume/steps.csv) |
| [ep2](six-layer/llm-4k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](six-layer/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0017703 | 0.3536% | [25 步通过](six-layer/llm-4k/ep2/steps.csv) |

## 隐藏宽度 2560 的离线文本 4K

| 实跑YAML | 卡数 | 训练方式 | 断点来源 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 逐步结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [warmup](wide/llm-4k/warmup/config.yaml) | 1 | 随机初始化，第 150 步保存 | 随机权重 | 1–175 | — | — | [完成](wide/llm-4k/warmup/steps.csv) |
| [baseline](wide/llm-4k/baseline/config.yaml) | 1 | 连续训练，第 26 步保存 | [warmup 第 150 步](wide/llm-4k/warmup/config.yaml) 初始化 | 1–51 | — | — | [断点 Loss 6.50442](wide/llm-4k/baseline/steps.csv) |
| [resume](wide/llm-4k/resume/config.yaml) | 1 | 原拓扑恢复 | [baseline 第 26 步](wide/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0 | 0% | [25 步通过](wide/llm-4k/resume/steps.csv) |
| [ep2](wide/llm-4k/ep2/config.yaml) | 2 | EP2 | [baseline 第 26 步](wide/llm-4k/baseline/config.yaml) 恢复 | 27–51 | 0.0013857 | 0.7951% | [25 步通过](wide/llm-4k/ep2/steps.csv) |

## 显存与耗时 4K

相同的单卡 4K 纯文本输入，GBS 1、MBS 1、相同随机初始化。统计第 6–25 步，显存为分配峰值。正的耗时变化表示变慢。性能数据取自共享机器，适合比较本次配置。

| 单卡配置 | 峰值GiB | 降幅 | P50毫秒 | 耗时变化 | P95毫秒 | 每步D2H_MiB | 窗口 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [关闭重算和卸载](four-layer/memory-4k/off/config.yaml) | 16.455 | 0.00% | 266.36 | +0.00% | 269.11 | 0.0 | [1–25](four-layer/memory-4k/off/steps.csv) |
| [四层全重算](four-layer/memory-4k/full/config.yaml) | 15.569 | 5.38% | 304.03 | +14.14% | 309.97 | 0.0 | [1–25](four-layer/memory-4k/full/steps.csv) |
| [选择性重算注意力](four-layer/memory-4k/selective/config.yaml) | 16.173 | 1.71% | 282.22 | +5.96% | 293.49 | 0.0 | [1–25](four-layer/memory-4k/selective/steps.csv) |
| [卸载 MoE 激活](four-layer/memory-4k/swap/config.yaml) | 16.250 | 1.25% | 280.47 | +5.30% | 283.85 | 274.125 | [1–25](four-layer/memory-4k/swap/steps.csv) |
| [注意力重算和 MoE 卸载](four-layer/memory-4k/both/config.yaml) | 15.968 | 2.96% | 299.45 | +12.42% | 322.37 | 274.125 | [1–25](four-layer/memory-4k/both/steps.csv) |

基础配置以全重算节省 5%、选择性重算和 swap 分别节省 2% 为实验目标。按单卡峰值降幅评估，全重算为 5.38%，选择性重算为 1.71%、swap 为 1.25%。两者同时启用时降幅为 2.96%。

## 固定卡数与长窗的 EP2 对照

短窗直接复用上述运行结果，以双卡 EP1 为参考重新配对。4K 长窗从同一个第 26 步断点分别恢复单卡、双卡 FSDP2 和双卡 EP2，独立比较第 27–151 步。这些配对复用同一批数据，单独列出，不重复计入 25 步通过率。

| 参考 | 候选 | 窗口 | 最大Loss绝对差 | 最大Norm相对差 | 超差步数 | 首个超差步 |
| --- | --- | --- | --- | --- | --- | --- |
| [four-layer/llm-4k/dp2](four-layer/llm-4k/dp2/steps.csv) | [four-layer/llm-4k/ep2](four-layer/llm-4k/ep2/steps.csv) | 27–51 | 0.001173 | 0.8761% | 0 | — |
| [four-layer/llm-8k/dp2](four-layer/llm-8k/dp2/steps.csv) | [four-layer/llm-8k/ep2](four-layer/llm-8k/ep2/steps.csv) | 27–51 | 0.0009537 | 1.119% | 0 | — |
| [four-layer/vlm-4k/dp2](four-layer/vlm-4k/dp2/steps.csv) | [four-layer/vlm-4k/ep2](four-layer/vlm-4k/ep2/steps.csv) | 27–51 | 0.0010287 | 1% | 0 | — |
| [four-layer/vlm-8k/dp2](four-layer/vlm-8k/dp2/steps.csv) | [four-layer/vlm-8k/ep2](four-layer/vlm-8k/ep2/steps.csv) | 27–51 | 0.0007936 | 1.283% | 0 | — |
| [four-layer/llm-4k/fsdp2-long](four-layer/llm-4k/fsdp2-long/steps.csv) | [four-layer/llm-4k/ep2-long](four-layer/llm-4k/ep2-long/steps.csv) | 27–151 | 0.001451 | 1.043% | 0 | — |
| [four-layer/llm-4k/single-long](four-layer/llm-4k/single-long/steps.csv) | [four-layer/llm-4k/ep2-long](four-layer/llm-4k/ep2-long/steps.csv) | 27–151 | 0.0019336 | 1.486% | 0 | — |

## 测量说明

- 模型参数按 BF16 计算，主权重和 FSDP 梯度规约使用 FP32。每组日志均检查 Muon 和 AdamW 的实际构建记录。
- 运行时核对 AscendC 的 KDA、因果卷积、SiTU、AttnRes，以及 torch_npu 的注意力、RMSNorm 和分组矩阵乘。MLA 输出使用 BSND。融合注意力调用的 TND 或 BNSD 布局单列在 [measurements.csv](measurements.csv) 的 `fa_layouts` 中，图文组同时包含视觉分支的调用。
- 全量重算和选择性重算核对反向重放调用。swap 统计每步从设备向主机搬运的字节数。性能比较中各配置固定相同输入与更新数量。
- 结果只覆盖表内的裁剪模型、数据和并行度。每份 YAML 所需的模型与数据路径均相对于工作目录，详见[启动说明](../../README.md)。
