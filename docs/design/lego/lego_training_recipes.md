# 在多模态训练里一起使用 LEGO 和 Encoder Parallel

先看一张图交给几张卡算，再看一次送几批图给视觉塔。前者由 Encoder Parallel 决定，后者由 LEGO 决定。

以 [Qwen3.5](../../../hyper_parallel/models/qwen3_5/recipes/train_lego.yaml) 为例。8 张卡分成 4 个数据并行组，每组 2 张卡一起算一条样本。每次更新用 16 条样本，所以每组要读 4 个微批。设置 `vision.encoder_cp_size=2` 时，两张卡分别持有一张图的一部分。设置 `lego.group_size.vision=4` 时，视觉塔把本卡负责的 4 份输入合在一次前向中处理。若改成 2，视觉塔就分两次处理，先算微批 0 和 1，再算微批 2 和 3。解码器仍然逐个微批运行，优化器只更新一次。

## 选配方

下表中 DP、CP、TP 属于解码器。视觉 CP 指一张图片由几张卡共同编码。所有配方都用 eager、PP 1、每个微批 1 条样本。默认跑 16 步并关闭存盘，方便先做对照。原有单卡、纯文本和流水线配方继续保留。

| 入口 | 进程数 | DP × CP × TP | 专家并行 | 视觉 CP | 全局批量 / 微批次数 | LEGO 分组与使用条件 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| [Qwen3.5](../../../hyper_parallel/models/qwen3_5/recipes/train_lego.yaml) | 8 | 4 × 2 × 1 | 1 | 2 | 16 / 4 | 视觉 4，使用本地视觉注意力替换 |
| [Qwen3.5-MoE](../../../hyper_parallel/models/qwen3_5_moe/recipe/train_lego.yaml) | 8 | 4 × 2 × 1 | 2 | 2 | 8 / 2 | 视觉 2，HF 模型，一行一段对话 |
| [Qwen3.6-MoE 入口](../../../hyper_parallel/models/qwen3_6_moe/recipes/train_lego.yaml) | 8 | 4 × 2 × 1 | 2 | 2 | 8 / 2 | 视觉 2，需要兼容 Qwen3.5-MoE 的权重和处理器 |
| [Qwen3.8 入口](../../../hyper_parallel/models/qwen3_8/recipes/train_lego.yaml) | 8 | 4 × 2 × 1 | 1 | 2 | 8 / 2 | 视觉 2，需要兼容 Qwen3.5 的权重和处理器 |
| [Qwen3-Omni](../../../hyper_parallel/models/qwen3_omni/recipe/train_lego.yaml) | 8 | 4 × 1 × 2 | 1 | 2 | 16 / 4 | 视觉 2、音频 4。音频 CP 1，按整段录音分配 |
| [Qwen3-VL-MoE](../../../hyper_parallel/models/qwen3_vl_moe/recipes/train_lego.yaml) | 8 | 4 × 1 × 2 | 2 | 1 | 8 / 2 | 视觉 2。两张卡分不同图，专家权重按专家编号切分 |
| [Qwen4-Exp](../../../hyper_parallel/models/qwen4_exp/recipe/train_lego.yaml) | 8 | 4 × 2 × 1 | 2 | 2 | 8 / 2 | 视觉 2，分片投影。关闭 packed attention 以合并视觉前向 |
| [Qwen4-MoE](../../../hyper_parallel/models/qwen4_moe_exp/recipes/train_lego.yaml) | 8 | 4 × 1 × 2 | 2 | 1 | 8 / 2 | 视觉 2。使用模型目录指定的 Transformers 环境 |
| [GLM5-Next](../../../hyper_parallel/models/glm5_next/recipes/train_lego.yaml) | 8 | 4 × 2 × 1 | 2 | 2 | 8 / 2 | 视觉 2。使用文档中的裁剪配置，处理器和批处理器须使用相同图片占位符 ID |
| [Kimi K3](../../../hyper_parallel/models/kimi_k3/recipe/train_lego.yaml) | 8 | 4 × 2 × 1 | 2 | 2 | 8 / 2 | 视觉 2。13 层文本、3 层视觉，关闭视觉重算 |
| [DeepSeek V4.1](../../../hyper_parallel/models/deepseek_v41/recipe/train_lego.yaml) | 16 | 4 × 4 × 1 | 8 | 4 | 8 / 2 | 视觉 2。按[启动说明](../../../examples/training_demo/deepseek_v41/deepseek_v41_quick_start.md)准备 Host Engram 及融合算子 |
| [Kimi K2.6](../../../hyper_parallel/models/kimi_k26/recipes/train_lego.yaml) | 512 | 256 × 1 × 2 | 128 | 1 | 512 / 2 | 视觉 2。冻结视觉塔，TP 2 下使用模型原生损失，序列上限调为 2048 |

进程数描述并行布局。实际能否放入显存还取决于权重、输入长度、专家路由、图像分辨率和重算策略。大模型请先核对原模型训练规格。使用整图分发时，最好每条样本有多张图或多段视频。只有一张图时，另外一张卡仍需参与通信，无法分摊这张图的计算。不同微批先各自分配任务，然后 LEGO 合并本卡拿到的任务。

## A5 8 卡补测 · DeepSeek-V4.1 与 Kimi

三款裁剪模型都在 8 张 Ascend 950DT 上完成了图文前向、反向和优化器更新。下表给出实际测试的布局。D、E、V 分别表示普通、专家和词表参数的 FSDP 分片数，见 [FSDP 接入指南](../../../hyper_parallel/models/fsdp_configuration.zh.md)。各组使用随机初始化和已拼批的合成图文张量，训练经过实际模型构建、训练器的 `get_batch`、Encoder Parallel、LEGO、子模块 FSDP、梯度裁剪和 AdamW。未加载发布权重或在线处理器。使用 BF16 计算，未启用量化。精度检查开启 `training.enable_full_determinism` 和 `debug.check_fsdp_runtime`。

| 模型 | 裁剪范围及 8 卡布局 | 实际融合单元 |
| --- | --- | --- |
| DeepSeek-V4.1 | 保留 40 层文本、32 层视觉、隐藏维 1280、词表 129280、16 个路由专家。DP 2、CP 4、TP 1、EP 8、VP 8，D/E/V 为 8/1/1，视觉 CP 4 | 视觉 patch embedding、32 个块、视觉归一化和 `model.aligner`，共 35 个。此次短测使用整模 Root，当前适配器已拆分视觉和解码 Root |
| Kimi K3 | 保留 13 层文本、3 层视觉、隐藏维 896 和 112 个专家，词表缩为 1024。DP 4、CP 2、TP 1、EP 2，D/E 为 8/4，视觉 CP 2 | 视觉 patch embedding、3 个块和 `mm_projector`，共 5 个。独立视觉和解码 Root |
| Kimi K2.6 | 短序列对照用 3 层文本、2 层视觉、隐藏维 256、8 个专家，词表 1024。DP 4、CP 1、TP 2、EP 2，D/E 为 4/4。视觉 CP 1，每批两张图，按整图分发 | 视觉 patch embedding、2 个块和 `model.mm_projector`，共 4 个。独立视觉和解码 Root |

### 原配方序列长度下的训练

三款模型的长序列训练都用全局批量 8、微批 1、视觉分组 2，各训练 3 步。投影器额外开启 `comm_fusion=True`，其余单元按原计划执行。下表的峰值取 8 个进程中最大的 `torch.npu.max_memory_allocated()`，未涵盖通信库和设备上的其他开销。

| 模型 | 文本层 + 视觉层 | 序列长度 | 图片数 × patch 网格 | 融合单元数 | 3 步 loss | 峰值 GiB |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| DeepSeek-V4.1 | 40 + 32 | 4096 | 1 × (42 × 42) | 35 | 12.00665 → 11.99435 → 11.77312 | 35.30 |
| Kimi K3 | 13 + 3 | 4096 | 1 × (32 × 32) | 5 | 7.11127 → 7.11055 → 7.11029 | 36.34 |
| Kimi K2.6 | 4 + 27 | 2048 | 2 × (32 × 32) | 29 | 7.10928 → 7.11206 → 7.09338 | 3.08 |

DeepSeek-V4.1 每个数据副本有 4 个微批。使用 42 × 42 的视觉 patch 网格，合并到 14 × 14，加入起止和换行标记后占 212 个位置。本轮使用合成 token 映射和设备侧 Engram，关闭激活重算，用原生注意力、索引和 Sinkhorn 等算子，未启用 Mega 系列优化。未验证原示例的 Host Engram 和完整融合算子组合。

Kimi K3 采用仓库测试配置补齐模型字段，输入为单文档。

Kimi K2.6 通过仓库适配器调用 Transformers 的 Kimi K2.5/K2.6 共用实现。长序列配置将视觉塔扩大到 27 层，视觉宽度 1152，文本宽度 896，4 层文本、16 个路由专家。当前 TorchNPU 日志显示，训练视觉塔时 `aten::_embedding_bag_backward` 回退到 CPU，步时包含这部分开销。

另用 Kimi K2.6 的 3 + 2 层短序列配置冻结视觉塔。首步只有投影器 48 份和解码器 360 份梯度。比较第 1、4 步，视觉塔的 296 份权重都没变，投影器的 40 份和解码器的 256 份权重发生了变化。

### 如何判断分组和融合是否影响数值

先保持 Encoder Parallel 打开，用整模对照 LEGO 视觉分组 1，再将分组增为 2。最后固定分组 2，开关投影器融合。下表是长度 128、每次更新两个微批、独立进程各运行 4 步的结果。检查了首步逐参数梯度、第 1、4 步权重以及每一步 loss 和梯度范数。使用 FP32 主权重时，在优化器接管之前读取梯度。统计的是 8 卡非空本地张量个数。

| 模型 | 分组 1 对整模，首步梯度 / 每次权重快照一致数 | 分组 2 对整模，首步视觉梯度相对 L2 差 | 分组 2 对整模，最大 loss 绝对差 | 分组 2 仅切换投影器融合 |
| --- | ---: | ---: | ---: | --- |
| DeepSeek-V4.1 | 9376 / 10016 | 0.191% | 0.000681 | 逐项一致 |
| Kimi K3 | 2742 / 2847 | 0.194% | 0.006962 | 逐项一致 |
| Kimi K2.6 | 704 / 704 | 0.506% | 0.000539 | 逐项一致 |

首步解码器梯度和第一次更新后的模型权重在三组对照中都相同。视觉统计包含投影器。相对 L2 差用梯度差向量的 L2 范数除以分组 2 对应梯度的 L2 范数。

分组 2 会改变编码器的计算批量和梯度累积顺序。即使首步 loss 相同，视觉梯度也可能有差异。需要逐项一致时先按分组 1 验收。分组 2 用于生产前还需在真实数据上核对梯度和收敛。上述短测不构成吞吐保证。各组步时、峰值、误差和未覆盖项见 [Issue #2239](https://github.com/mindspore-ai/hyper-parallel/issues/2239)。

## 为什么 WholeMediaBridge 只支持视觉 CP 为 1

假设一张图有 4 × 4 个 patch，视觉塔最后把每组 2 × 2 个 patch 合成一个向量，得到 4 个向量。现在有两张卡。

* **整图分配**。如果样本有图 A 和图 B，卡 0 算 A 的 16 个 patch，卡 1 算 B 的 16 个 patch。每张卡输出 4 个向量，收集后按原顺序排列。反向时收集操作把梯度送回负责相应图片的卡。
* **图内切分**。如果两张卡各算 A 的 8 个 patch，第一层全局注意力就需要另一半图的信息。各自在本卡做注意力，再把 2 个加 2 个向量拼起来，形状虽对，每个位置看到的内容已经变了。即便切分点恰好对齐合并边界，这个问题仍然存在。

[WholeMediaBridge](../../../hyper_parallel/models/whole_media.py#L105) 按每个媒体的完整起止位置取像素，调用原生视觉塔，等塔算完才在 [encode_group](../../../hyper_parallel/models/whole_media.py#L135) 里收集结果。Qwen 分支同时收集主输出和 DeepStack 的中间层输出，Kimi 分支保留时间池化和投影。桥接层没有给原生注意力传入分片位置和通信组。[运行时检查](../../../hyper_parallel/distributed/encoder_parallel/runtime.py#L373) 会直接拒绝视觉 CP 大于 1。删掉检查无法提供缺少的跨卡计算。

另外两条路径把通信放进了视觉塔。

* [Qwen3.5](../../../hyper_parallel/models/qwen3_5/components/encoder_parallel.py#L84) 在注意力层用 Ulysses 交换数据。假设有 4 个注意力头，每卡最初持有 8 个位置的 4 个头。交换后每卡持有 16 个位置的 2 个头，能够计算整张图的注意力。算完再交换回原布局。
* [Qwen3-Omni](../../../hyper_parallel/distributed/encoder_parallel/integrated_vision.py#L80) 保留本地的查询 Q，逐层收集其他卡的键 K 和值 V。每个查询可访问同一图像或视频帧中的有效位置，掩码排除其他媒体及补齐位置。切分时保留完整的空间合并组。

每种模态独立使用解码器 CP × TP 的通信组。组大小除以该模态的 CP，得到编码器 DP。Qwen3-Omni 用 TP 2、解码器 CP 1，视觉可以两卡算一张图，音频可以两卡分不同录音。[音频调度](../../../hyper_parallel/distributed/encoder_parallel/audio.py#L77) 也支持把有多个独立注意力窗口的长录音分给两张卡。若录音只有一个窗口，调高音频 CP 不会增加可分配的任务。

## 运行对照

从仓库根目录启动时，每份 YAML 从 `./inputs/<模型目录名>` 读取配置和处理器。`from_pretrained` 路径还需要对应的权重，`from_config` 路径按配置初始化。图文数据默认放入 `./inputs/messages.jsonl`，双图样本放入 `./inputs/pairs.jsonl`，Qwen3-Omni 的图文音频对话放入 `./inputs/omni.jsonl`。Kimi 和 DeepSeek 的数据格式、目录见各自 YAML 的 `dataset` 段。图文样本可用下面这一行，图片路径相对于 JSONL 文件。

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"red.png"},{"type":"text","text":"方块是什么颜色？"}]},{"role":"assistant","content":[{"type":"text","text":"红色。"}]}]}
```

先准备与模型匹配的聊天模板和样本，保证回答部分有有效的监督 token。在已经加载 CANN、TorchNPU 和对应算子包的环境中，分别启动两次独立训练。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
recipe=hyper_parallel/models/qwen3_5/recipes/train_lego.yaml
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" --baseline
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe"
```

[测量入口](../../../examples/training_demo/lego/benchmark.py) 直接调用 VLMTrainer，不启动训练脚本附带的 Codegen 子进程。两次都开 Encoder Parallel，基线仅移除 `lego`。因此这个实验回答的是在相同的编码器并行策略上，增加 LEGO 的成本或收益有多少。若要测 Encoder Parallel 自身的收益，还需要单独构造关闭它的对照。

每次优化器更新前同步各卡，计时从读取微批开始，到优化器更新和设备同步结束。每步取所有进程中的最长时间。默认前 4 步预热，后 12 步取平均。可在两条命令末尾同时追加 `--training.max_steps=10 --warmup=3` 缩短试跑。每条 `LEGO_STEP` 记录当前步耗时、损失和梯度范数。`LEGO_RESULT` 给出平均时间、中位数、全局样本吞吐和各进程中最大的 NPU 峰值分配量。峰值只统计当前进程的张量分配，不包含设备上其他任务或通信库直接申请的显存。

### 根据实际图文负载选择视觉分组

以 Qwen3.5 为例，窗口里有 4 个微批。先选出显存能够容纳的候选值，在目标分辨率、图文混合比例和序列长度下运行。

```bash
recipe=hyper_parallel/models/qwen3_5/recipes/train_lego.yaml
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" \
  --vision-groups 1 2 4 --warmup 4 --training.max_steps=28
```

脚本会在训练前检查每种分组能否通过调度检查。预热 4 步后，按 `1、2、4、4、2、1` 的顺序测量第一组，后续轮换起始位置。每种分组共测 8 步。预热步数至少覆盖每个候选值一次，剩余步数应为候选数量的两倍的整数倍。音频分组不变。

输出的 `LEGO_SWEEP` 按平均步时列出各候选值的中位数和峰值显存。把 `recommended_vision` 的值写入 `lego.group_size.vision` 前，确认显存余量。测试会持续更新模型，适合选参数。正式比较梯度和损失时，分开启动两次训练，复用相同的初始权重与样本顺序。

本轮小样本中，Qwen3.5 视觉分组为 1、2、4 的平均步时分别为 271.6、226.7、200.0 ms，沿用 4。Qwen3-Omni 固定音频分组 4，视觉分组为 1、2、4 时分别为 524.0、485.1、433.3 ms。将视觉从 2 改为 4 后，独立复测发现首步梯度相对 L2 差异为 0.302%，最大绝对差为 6.10e-5，出现在视觉合并层。配方保留视觉分组 2。若考虑改为 4，建议先在目标数据上验证梯度、收敛和峰值显存。

### 把 Python 垃圾回收放在更新边界

配方使用训练器已有的 `training.manual_gc: true` 和 `training.gc_steps: 100`。每隔 100 个更新步骤，各进程在步骤末尾执行一次完整回收。短测不会覆盖这项周期成本。长期训练请至少测满两个回收周期，记录主机内存和包含回收步骤的平均耗时。如果主机内存持续增长，可缩短间隔。按进程关闭自动回收时，训练器会在退出训练后恢复原状态。

以 Qwen3-VL-MoE 为例，连续训练 204 步，8 卡均在第 100、200 步执行完整回收，步时分别为 442.4 和 438.9 ms。去掉预热 4 步，含回收的平均步时为 167.3 ms，去掉两次回收后为 164.5 ms。这个实验只衡量定期回收的开销，不能推算它相对自动回收的收益。

## 独立 Root 的验收口径

当前实现使用[独立 Root](../../../hyper_parallel/models/fsdp_configuration.zh.md)。请分别核对视觉、音频、解码器的子模块包装计划和实际入口。以 Omni 为例，音频层和音频 Root 都应开启通信融合，解码时不应预取任何音频层。比较新旧实现时保持总步数一致，避免学习率调度随步数改变。FP32 主权重需要在优化器准备之前保存梯度。

### DeepSeek-V4.1 的图像标记与独立 Root

[模型适配器](../../../hyper_parallel/models/deepseek_v41/deepseek_v41_spec.py) 将 `model.vision`、`model.aligner` 分配给视觉 Root，把图像起止和换行参数留给解码 Root。检查 `base.hsdp_model_parts` 时应看到两棵树。视觉反向期间的 `post_backward` 记录中，不应再出现文本层提交的 ReduceScatter。

沿用上表的 8 卡布局，视觉分组改为 4，保留默认视觉融合，关闭对齐器额外融合。单步诊断中，视觉反向的 ReduceScatter 提交数从 897 降到 50，其中由文本层提交的 519 次和整模 Root 提交的 328 次均已消除。通信可以重叠，判断吞吐请参考[同进程交替测试和数值核验](https://github.com/mindspore-ai/hyper-parallel/issues/2239)。

## 历史数据 · 共享 Root 按阶段筛选参数的 8 卡复测

本节数据来自改成独立 Root 之前的实现，用于追溯当时的优化收益。

看 Qwen3.5-MoE 的例子。一次更新里有 2 个微批。分组设为 2，视觉塔可以一次处理两批图片。如果视觉塔反向时还要归约解码器参数，节省的时间就会被额外通信吃掉。让 FSDP 按[阶段声明的模块范围](lego_model_integration.md)选择参数后，0 号卡每步的 ReduceScatter 从 147 次降到 85 次，AllGather 从 224 次降到 174 次。视觉塔把同一组图片的 Q、K、V 一起交换后，整步的 AllToAll 和 AllToAllV 合计从 116 次降到 68 次。

下表回答两个问题。第一列收益衡量 LEGO 自身的通信优化，在相同训练进程中切换旧通信方式和新通信方式。旧方式关闭阶段筛选，在适用的模型上恢复逐图分开交换 Q、K、V。后两列来自另一轮独立实验，使用新版代码，保持 Encoder Parallel 开启，切换整模与 LEGO 两种执行方式。

| 裁剪模型或兼容入口 | LEGO 通信优化带来的吞吐变化 | 新版整模 → LEGO 平均步时（ms） | LEGO 相对整模的吞吐变化 |
| --- | ---: | ---: | ---: |
| Qwen3.5-MoE | +11.40% | 223.92 → 205.24 | +9.10% |
| Qwen3.6-MoE 兼容入口 | +9.58% | 243.00 → 224.66 | +8.16% |
| GLM5-Next | +3.36% | 989.16 → 977.42 | +1.20% |
| Qwen3.5 | +22.50% | 305.61 → 229.81 | +32.99% |
| Qwen3-Omni | +19.47% | 570.63 → 453.75 | +25.76% |
| Qwen3-VL-MoE | +10.33% | 198.68 → 174.97 | +13.55% |
| Qwen4-Exp | +5.17% | 646.42 → 640.16 | +0.98% |

两轮实验都使用随机初始化的裁剪模型和合成样本，Omni 的视觉分组为 2、音频分组为 4。每轮预热 4 步，按 ABBA、BAAB 交替运行 3 个周期，每种方式各 12 步。每步取 8 卡耗时最大值。主机负载会影响结果，尤其是 GLM5-Next 和 Qwen4-Exp 这两项约 1% 的变化。Qwen4-Exp 在另一次独立进程对照中有一步耗时 1964 ms，平均吞吐下降 12.77%，中位步时从 692 ms 降到 642 ms。生产决策需要按上面的独立进程方式重新测量。

另用固定初始化和相同样本分别运行旧版和新版 LEGO。除 GLM5-Next 外，其他 6 个入口的首步梯度、第 1 和第 12 步权重分片以及 14 步损失和梯度范数均逐项相同。GLM5-Next 的默认模式下，首步损失和梯度范数一致，但视觉梯度最大绝对差为 3.81e-6。旧版自身复跑也出现差异。检查具体参数比只看梯度范数更容易发现这类问题。

### GLM5-Next 精度验收

用相同的初始权重和样本顺序，分别启动改动前后的训练。在两个进程组启动时都加上 `--training.enable_full_determinism=true`，这样 HCCL 会在创建通信组前收到确定性配置。使用 FP32 主权重时，需在 `prepare_optimizer_step` 转移梯度之前保存参数梯度。先核对参数名和形状，再逐卡比较首步梯度，以及更新后的第 1 步和第 12 步权重。

本轮打开确定性模式后，8 卡的 804 份首步梯度分片全部相同。两次权重快照和 14 步的损失、梯度范数也全部相同。这个判断只覆盖此裁剪配置与本次输入。上面的性能表保留默认运行模式。

## 优化前的 8 卡 A5 对照

下面保留早期共享机器上的原始测量，便于追溯。该轮配方尚未启用上述手动回收和按阶段筛选 FSDP 参数。Qwen3.6-MoE 和 Qwen3.8 两行实际分别加载裁剪的 Qwen3.5-MoE 和 Qwen3.5，仅验证这些结构下的配方执行。

本次使用 8 个 Ascend 950DT 进程，每卡 96 GiB，软件环境为 PyTorch 2.12.0、TorchNPU 2.12.0.post3、Transformers 5.19.0。Qwen4-MoE 单独使用 Transformers 5.27.1。机器上同时有其他训练任务。下表来自一次短测，用于检查训练链路和比较候选分组。**全部使用随机初始化的裁剪模型和合成样本，不能外推到发布权重或独占机器。** 不同模型的批量和算子不同，只比较同一行左右两侧的结果。

箭头左侧仅启用 Encoder Parallel，右侧同时启用 LEGO。Qwen3.5 的两次分组测试共用一次基线，预热 4 步后测 12 步。其余各预热 3 步后测 7 步。损失和梯度范数的差值按同一步配对，取包含预热的所有步中的最大值。

| 模型或入口 | 视觉分组 | 每步耗时 (ms) | 吞吐 (样本/秒) | 吞吐变化 | 峰值分配 (MiB) | 损失最大绝对差 | 梯度范数最大相对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM5-Next | 2 | 5917.6 → 6519.5 | 1.35 → 1.23 | -9.2% | 777.4 → 781.7 | 0.022119 | 1.748% |
| Qwen3.5 | 4 | 1989.3 → 1916.8 | 8.04 → 8.35 | +3.8% | 56.6 → 73.5 | 0.000558 | 0.028% |
| Qwen3.5 | 2 | 1989.3 → 2162.7 | 8.04 → 7.40 | -8.0% | 56.6 → 63.7 | 0.000619 | 0.033% |
| Qwen3.5-MoE | 2 | 1357.4 → 1635.1 | 5.89 → 4.89 | -17.0% | 68.7 → 74.3 | 0.003266 | 0.459% |
| Qwen3.6-MoE 入口 | 2 | 1420.4 → 1527.3 | 5.63 → 5.24 | -7.0% | 79.0 → 84.7 | 0.002993 | 0.055% |
| Qwen3.8 入口 | 2 | 1197.7 → 1106.6 | 6.68 → 7.23 | +8.2% | 73.9 → 79.6 | 0.000000 | 0.031% |
| Qwen3-Omni | 2 | 4110.7 → 3545.2 | 3.89 → 4.51 | +16.0% | 70.6 → 76.0 | 0.000627 | 0.426% |
| Qwen3-VL-MoE | 2 | 1402.0 → 1023.2 | 5.71 → 7.82 | +37.0% | 76.0 → 92.9 | 0.000899 | 0.000% |
| Qwen4-Exp | 2 | 4489.1 → 4354.3 | 1.78 → 1.84 | +3.1% | 243.5 → 245.1 | 0.000177 | 0.053% |
| Qwen4-MoE | 2 | 1495.5 → 1164.9 | 5.35 → 6.87 | +28.4% | 58.3 → 62.0 | 0.000457 | 0.000% |

* Qwen3.5 的分组 4 比分组 2 快，峰值分配也更大。这份配方按实测选择 4。其他入口按照每次更新中的微批数量和塔的切分条件选择起点，尚未遍历全部参数组合。
* Qwen3.5-MoE、Qwen3.6-MoE 入口和 GLM5-Next 在本轮的平均吞吐下降。共享机器上个别慢步对均值影响很大。例如 GLM5-Next 的每步耗时中位数为 6495 → 6433 ms，和均值变化方向相反。GLM5-Next 两组第 1 步的损失和梯度范数一致，后续更新产生偏差。仅比较梯度范数无法证明逐参数梯度相同。大规模训练前仍需固定同一批数据，对照每层梯度、更新后的权重并重复测量。
* 典型输入是 256 × 256 单色图和短对话。双图样本重复一张图。Qwen3-Omni 额外输入 1 秒、16 kHz 的合成噪声，生成 100 帧梅尔特征，测试整段音频分发。未测长音频 CP 和视频吞吐。
* Qwen3.5 使用两层全注意力文本网络。Qwen3.5-MoE、Qwen3.6-MoE 和 Qwen3.8 入口使用线性注意力与全注意力各一层。Qwen3.6-MoE 和 Qwen3.8 的数据只代表 Qwen3.5 系列兼容路径。Qwen3-VL-MoE 保留两层 DeepStack。之前给模型输出临时挂载的字段，在 FSDP 重建输入时会丢失。现在[正式声明了这个字段](../../../hyper_parallel/models/_transformers/media_output.py)，使中间特征也能传给解码器和参与反向。
* Qwen4-MoE 使用双图、两层文本和一层视觉的小模型。词表按 TP 切分，路由专家按 EP 切分，[线性注意力、索引注意力、逐层嵌入和残差混合模块保留完整参数](../../../hyper_parallel/models/qwen4_moe_exp/adapter/registration.py#L37)。仍需单独评估发布权重的显存需求。
* Qwen4-Exp 使用仓内小配置。GLM5-Next 缩短为两层文本网络和一层视觉网络，词表为 512，图片 ID 为 5。两者在本机使用原生稀疏注意力和索引算子，GLM 的 mHC 使用 eager，Qwen4-Exp 的门控残差和 GDN 使用原生实现。生产配方保留面向融合算子环境的选项。
* 本轮早期实验没有覆盖 Kimi K3、DeepSeek-V4.1 和 Kimi K2.6。后续在 8 卡上完成的裁剪训练与数值对照见上方「A5 8 卡补测」。16 卡和 512 卡原配方的完整训练仍未验证。
