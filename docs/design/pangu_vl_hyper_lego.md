# PanGu 200BVL A5 Hyper LEGO 设计文档

> 本文记录 `pangu_sophon_pytorch` PanGu 200BVL A5 到 HyperParallel 的模型级 LEGO 迁移方案、当前实现边界和验证证据。文档只把可复现的本地运行结果记为已验证项。

| Field | Value |
|---|---|
| Feature/model | PanGu 200BVL A5 多模态模型与 Hyper LEGO 并行适配 |
| Owner | HyperParallel PanGu migration team |
| Related PR / issue | 私仓 `l00575247/hyper-parallel` 的 PanGu VL 集成。源提交 `63de88cd`、`30f06ceb`、`41fa38f4`，参考 `pangu_sophon_pytorch` 提交 `2afd36576` |
| Target branch | `feat/pangu-lego-8p`，基于 `upstream/master` `55584f6df180c3d4ce125c0d90e1e6decd394c9a` |
| Status | 8P 功能、性能、显存和 profiler 已完成首轮验证。源实现同权重精度 paired run、checkpoint resume 和跨机 64P/256P 仍待补齐 |

## 1. Feature/model description

### 1.1 Background

PanGu 200BVL A5 同时包含视觉塔、长序列语言解码器、MLA、SWA、CLA、mHC、Engram、路由 MoE 和 MTP。原始 `pangu_sophon_pytorch` 运行时把这些组件和并行调度绑定在同一套训练框架中。迁移目标是让 PanGu 使用 HyperParallel 主仓已经提供的模型工厂、LogicalDeviceMesh、MoE、FSDP2、Engram 分片和设备抽象，并保留 A5 的层角色和 8P 并行布局。

本次代码以私仓已迁移的 `hyper_parallel/models/pangu_vl` 为输入，先把模型包拷贝到主仓，再 rebase 到包含 MoE、mesh 和模型构建接口的 `upstream/master`。

### 1.2 Goal and scope

本设计覆盖以下结果

- 在 HyperAutoModel 工厂中注册 `pangu_vl` 和 `PanguVLForConditionalGeneration`。
- 支持完整 PanGu 配置、10 层 8P A5 验证配置、tiny 配置和单卡合成图文训练。
- 用 Hyper 的 mesh 组合 `TP=1`、`PP=1`、`CP=8`、`EP=8`、`VP=8`、稠密 FSDP8、专家 FSDP1、表 FSDP1。
- 保留视觉回填、双头 MTP、文档边界损失、共享 KV、路由专家、Engram 和路由 bias 更新。
- 为后续通用多模态 LEGO 调度提供模型契约、组件边界和扩展点。

当前明确不包含以下内容

- 原始 PanGu checkpoint 到 Hyper checkpoint 的权重格式转换器。
- 生产数据集、图像解码、动态分辨率和视频帧选择管线。
- 通用的图像、音频、文本异构 micro-batch 调度器。当前实现是一次模型前向和反向，使用预打包视觉输入。
- 64P 和 256P 的跨机 HCCL 运行证据。它们已完成配置和 meta 容量预检。

### 1.3 Public interface

模型注册和构建入口如下

| Interface | Contract |
|---|---|
| `get_model_adapter("pangu_vl")` | 返回 `PanguVLForConditionalGeneration` 的模型适配器 |
| `load_model(config=..., precision_recipe=..., distributed_setup=...)` | 从配置构建 Hyper 模型。传入 checkpoint 时使用 `from_pretrained`，当前只承诺 Hyper 原生 checkpoint |
| `python -m hyper_parallel.models.pangu_vl.recipe.a5 --config <yaml> --preflight` | 不分配模型权重，检查 mesh、专家分片和静态存储下界 |
| `bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8 --steps 1` | 启动单机 8 进程 BF16 A5 合成训练 |
| `python -m hyper_parallel.models.pangu_vl.recipe.smoke` | 单卡 tiny 模型合成图文前向、反向和优化器更新 |

模型 forward 的输入契约如下

| Input | Shape / dtype | Semantics |
|---|---|---|
| `input_ids` | `[B,S]`, `long` | 预打包语言 token，`S <= max_position_embeddings` |
| `labels` | `[B,S]`, `long` | 与 `input_ids` 同形，`-100` 表示不计入损失 |
| `position_ids` | `[B,S]` 或 `[B,S,3]`, `long` | 语言三轴位置。视觉输入时必须显式提供 |
| `segment_starts` | `[B,S]`, `bool` | 文档起点。省略时默认每个样本只有一段 |
| `pixel_values` | `[B,P,6 * patch_size^2]` | 已切分的 RGB 时空 patch，A5 默认 `patch_size=14` |
| `patch_positions` | `[B,P,3]`, `long` | 视觉 patch 的 T、H、W 坐标 |
| `media_ids` | `[B,P]`, `long` | 每个视觉媒体的 ID |
| `visual_mask` | `[B,S]`, `bool` | 语言序列中的视觉占位位置，每个样本必须有 `P/4` 个位置 |
| `loss_chunk_size` | `int` | 大于 0 时使用分块损失，要求同时提供 `labels` |

8P A5 YAML 的字段语义如下

| Field | 8P value | Meaning |
|---|---:|---|
| `world_size` | 8 | HCCL 进程数 |
| `num_hidden_layers` | 10 | 保留 9 个主干层和 1 个 MTP 层 |
| `num_experts` / `top_k` | 64 / 2 | 每个路由层的专家数和 Top-K |
| `cp_size` / `ep_size` / `vp_size` | 8 / 8 / 8 | Context、Expert、Engram 表行并行度 |
| `dp_shard_size` / `edp_shard_size` / `vdp_shard_size` | 8 / 1 / 1 | 稠密参数、专家参数、Engram 表的 FSDP 分片度 |
| `recompute_blocks` / `use_sink_fa` | `true` / `true` | 主干重计算和 A5 sink attention 路径 |
| `loss_chunk_size` | 256 | 分块计算主头和 MTP 损失 |
| `steps` / `learning_rate` / `seed` | 20 / 0.0002 / 42 | 合成训练默认更新数、AdamW 学习率和随机种子 |

## 2. Migration and adaptation plan

### 2.1 Overall approach

迁移采用模型适配层方案。原始 PanGu 的高层语义在 Hyper 模型模块中重写，张量并行、专家并行、上下文并行、FSDP 和表分片由 Hyper 的 mesh 与模块接口承载。没有把原始 PanGu 的训练入口、数据管线和进程组实现直接复制进 Hyper。

```mermaid
flowchart LR
    A[预打包图文 batch] --> B[VisionTower]
    B --> C[visual_mask 回填 token]
    C --> D[CP8 分片的 DecoderBlock]
    D --> E[MLA / SWA / CLA]
    D --> F[Engram memory]
    D --> G[EP8 Routed MoE]
    D --> H[MTP final block]
    H --> I[主头和 MTP 损失]
    I --> J[FSDP2 梯度与 AdamW 更新]
    G -.路由计数和 bias 更新.-> J
```

模型层面的 LEGO 单元划分如下

| LEGO 单元 | Hyper 承载 | 数据或梯度边界 |
|---|---|---|
| 视觉单元 | `VisionTower` 和 `VisionBlock` | patch 输入，输出视觉 token，按 `visual_mask` 回填语言序列 |
| 注意力单元 | `LatentAttention` | MLA、SWA、CLA、三轴 RoPE，CP 组在序列维度聚合 |
| 路由单元 | `RoutedMLP` 和 `GroupedExpertsModule` | router 产生专家索引，EP dispatch/combine，反向回传到 router 和专家 |
| 记忆单元 | `NgramMemory` 和 `StreamMixer` | Engram 表按 VP/VFSDP 分片，mHC 四流残差在 block 内闭合 |
| MTP 单元 | 最后一层 `DecoderBlock`、`prev_proj` 和第二输出头 | 使用主干上一位状态，损失权重为 0.3 |
| 训练单元 | `a5.py`、`DistributedSetup`、FSDP2 | 处理 mesh、分片参数、损失分块、优化器更新和 router bias 更新 |

### 2.2 Key adaptations

1. **延迟初始化和模型工厂**

   `pangu_vl_spec.py` 使用 `register_custom_model` 和 `register_model_adapter` 注册架构。构建时通过 `HyperAutoModelForImageTextToText.from_config` 进入 Hyper 的模型构建器。A5 预检使用 meta device，真实运行使用构建器的 materialize 和设备迁移路径。

2. **模块替换**

   RMSNorm、SwiGLU、GroupedExperts、Engram 分片和 FSDP2 使用 Hyper 现有模块。PanGu 特有的 MLA、CLA、mHC、视觉回填和 packed loss 在 `pangu_vl` 包内实现。FP8 路径使用 `LowPrecisionLinear`、`MXFP8Quantizer` 和 PanGu 专用 `PanguQuantizer`。

3. **并行适配**

   8P 由 `ParallelTopologySpec` 生成 `LogicalDeviceMesh`，建立 CP、EP、VP、稠密 FSDP 和专家 FSDP 子 mesh。PanGu 当前显式拒绝 `TP>1` 或 `PP>1`。`pangu_vl_spec.model_sharding` 将模块族边界交给 Hyper 处理，把 Engram 表交给 `engram_sharding`，其余参数进入 FSDP 方案。

4. **Context Parallel**

   每个 CP rank 处理一段序列，通过 `differentiable_all_gather_concat` 聚合主头和 MTP 结果。A5 序列长度为 16384，每个 CP rank 处理 2048 个 query。跨段文档边界由 `segment_starts` 和分段 mask 保持。

5. **Expert Parallel 和路由**

   8P 配置满足 `num_experts = 8 * ep_size`，每个 EP rank 常驻 8 个专家。每层 routed expert 的 down projection 本地形状为 `[8, 3584, 1792]`。训练步骤结束后调用 `model.update_router_bias()`，与原始 A5 的路由 bias 更新时机一致。

6. **输入和损失**

   视觉 patch 先由 `VisionTower` 编码，再用 `visual_mask` 写回 token embedding。语言主头使用 packed loss，MTP 使用前移状态和 0.3 权重。`loss_chunk_size=256` 时损失按序列块计算，避免一次性保留完整 logits。

7. **Checkpoint**

   当前支持 Hyper 原生 `save_pretrained` 和 `from_pretrained`。原始 `pangu_sophon_pytorch` checkpoint 的命名、并行布局和优化器状态转换尚未实现，不能把源仓 checkpoint 直接作为本分支的已验证输入。

### 2.3 Reuse and new implementation

复用部分包括 Hyper 主仓的模型注册、模型构建器、`LogicalDeviceMesh`、GroupedExperts、FSDP2、Engram 分片、量化接口和设备抽象。新增或重写部分包括 PanGu 配置、视觉塔、MLA/SWA/CLA、mHC、Engram 使用方式、双模态路由、MTP、packed loss、A5 recipe 和输入样本构造。这样可以把并行和设备生命周期交给主仓，同时保留 PanGu 的模型语义。

## 3. Code-change scope

| File | Changed component | Change description |
|---|---|---|
| `hyper_parallel/models/pangu_vl/configuration_pangu_vl.py` | `PanguVLConfig` | 完整、10 层、tiny、aligned、reduced 和 compact 配置。基于 Transformers 5.19.0 的配置生命周期实现，修正 compact 配置的 Top-K |
| `hyper_parallel/models/pangu_vl/pangu_vl_spec.py` | `MODEL_SPEC`, `model_sharding` | 注册 `pangu_vl`，声明 TP/PP 限制和 Engram、模块族分片边界 |
| `hyper_parallel/models/pangu_vl/modeling_pangu_vl.py` | `PanguVLForConditionalGeneration`, `load_model`, `packed_loss` | 实现视觉回填、Decoder 主干、MTP、packed/chunked loss、CP 聚合和 HyperAutoModel 构建 |
| `hyper_parallel/models/pangu_vl/attention.py` | `LatentAttention`, `VisionTower` | MLA、SWA、CLA、三轴位置编码、视觉自注意力和 patch 投影 |
| `hyper_parallel/models/pangu_vl/decoder.py` | `DecoderBlock`, `RoutedMLP` | block 角色、双模态 router、共享专家、辅助损失和重计算 |
| `hyper_parallel/models/pangu_vl/memory.py` | `StreamMixer`, `NgramMemory` | mHC 四流混合和 Engram n-gram memory |
| `hyper_parallel/models/pangu_vl/precision.py` | `PanguQuantizer`, `apply_precision` | MXFP8、FP8 block 2D、低精度线性层和专家替换 |
| `hyper_parallel/models/pangu_vl/fused_experts.py` | `WeightedExecutor` | 融合专家执行器的权重应用接口 |
| `hyper_parallel/models/pangu_vl/recipe/a5.py` | `A5Recipe`, `_preflight`, `_train` | 8P/64P/256P YAML 入口、mesh 构建、容量预检、HCCL 训练和静态专家分片检查 |
| `hyper_parallel/models/pangu_vl/recipe/parallel.py` | A5 并行验证入口 | FSDP2、EP、CP、VP、训练、MegaMoE 对照和 profiler 入口。按当前主仓 `FSDP2Config` 签名移除旧版 expert-only offload 参数，并在请求该能力时显式报错 |
| `hyper_parallel/models/pangu_vl/recipe/smoke.py` | 单卡 smoke | tiny 模型合成图文前向、反向和优化器更新 |
| `hyper_parallel/models/pangu_vl/recipe/validate.py` | `build`, `sample` | 共享模型构建和合成视觉样本 |
| `hyper_parallel/models/pangu_vl/recipe/*.yaml` | A5 配方 | 8P、64P、256P 的并行度和训练参数 |
| `hyper_parallel/models/pangu_vl/README.md` | 迁移和验证说明 | 保留私仓模型说明，补充主仓提交和当前验证状态，区分私仓历史记录与本次实测 |
| `hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py` | Transformers 激活导入 | 直接使用 Transformers 5.x 提供的 `SiLUActivation` |
| `hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py` | `enable_mxfp8` | 在 MegaMoE runtime 准备前保存 PanGu MXFP8 quantizer，并拒绝 runtime 已准备后的修改 |
| `tests/ut/models/pangu_vl/test_modeling_pangu_vl.py` | PanGu UT | 覆盖结构、视觉回填、packed loss、checkpoint roundtrip、BF16、FP8 target、CP 语义、A5 配方和 invalid input |
| `docs/design/pangu_vl_hyper_lego.md` | 本设计文档 | 记录迁移范围、LEGO 组件契约、验证证据和未完成项 |

## 4. Usage constraints

### 4.1 Supported inputs and environments

- A5 8P 使用 BF16，最大语言序列长度 16384，CP8、EP8、VP8、稠密 FSDP8，TP1、PP1。
- 8P 配置要求 `num_experts=64`、`top_k=2`，每个 routed layer 有 8 个本地专家。
- 完整 41 层配置使用 256 个专家，适用于 64P 和 256P 的配置预检。64P 和 256P 的跨机实测尚未完成。
- `input_ids`、`labels` 使用 `[B,S]`，视觉 patch 使用 `[B,P,6*patch_size^2]`。视觉输入必须同时提供 `pixel_values`、`visual_mask`、`patch_positions`、`media_ids` 和 `position_ids`。
- 目标设备是 Ascend950DT，运行时需要 `torch_npu`、HCCL 和匹配的 CANN 环境。本次验证环境为 `torch 2.12.0+cpu`、`torch_npu 2.12.0.post3`、`transformers 5.19.0`，8 张设备可被 `torch.npu` 发现。
- 单卡 tiny smoke 不依赖生产权重或训练数据。A5 recipe 使用随机初始化和合成样本。

### 4.2 Unsupported cases and reason

| Case | Reason | Type |
|---|---|---|
| `TP>1` 或 `PP>1` | `PanguVLForConditionalGeneration` 当前按 CP/EP/FSDP 设计，模型构建时直接拒绝 | Implementation gap |
| 原始 PanGu checkpoint 直接加载 | 尚未提供源格式到 Hyper 原生命名和分片格式的转换 | Implementation gap |
| 视觉输入缺失 metadata，或 placeholder 数量不是 `P/4` | 视觉 token 回填契约无法确定 | Algorithm contract |
| 不能被 `cp_size` 整除的序列 | CP rank 需要等长 query 区间 | Algorithm contract |
| `num_experts` 不是 `8 * ep_size`，或本地专家不能被 `edp_shard_size` 整除 | 当前 A5 配方按每 rank 8 个专家设计 | Algorithm contract |
| 生产图像、视频动态预处理 | 当前入口只接受预打包 patch 和位置，不含数据管线 | Implementation gap |
| 未构建 `omni_training_custom_ops` 的真实 FP8 训练 | PanGu block 2D quantization 依赖自定义算子，单元测试只检查替换和 metadata | Environment / implementation gap |
| 64P、256P 跨机 HCCL | 只有 YAML、mesh 和 meta 容量检查，尚无跨机运行证据 | Validation gap |
| 通用异构 modality micro-batch LEGO 调度 | 当前执行图是一条模型图，尚未实现源框架的多 modality schedule bridge | Design follow-up |

## 5. Validation report

> 所有结果绑定本地 working tree、执行环境和日志目录 `/tmp/pangu_validation_20261226_192734`。私仓 README 中的历史 20 步和 52.68 GiB 记录没有作为本次证据。

### 5.1 Functionality

| Check | Command | Environment | Result |
|---|---|---|---|
| PanGu unit tests | `python -m pytest -q tests/ut/models/pangu_vl/test_modeling_pangu_vl.py -x` | Python 3.11，torch 2.12.0+cpu，transformers 5.19.0 | **PASS**。23 passed，2 warnings，3 subtests passed |
| Single-device NPU smoke | `python -m hyper_parallel.models.pangu_vl.recipe.smoke` | Ascend950DT，torch_npu 2.12.0.post3，8 devices visible | **PASS**。完成图文前向、反向和优化器更新，`loss=5.437364`，`grad_norm=62.007126` |
| A5 8P preflight | `python -m hyper_parallel.models.pangu_vl.recipe.a5 --config hyper_parallel/models/pangu_vl/recipe/a5_8p.yaml --preflight` | meta 构建，不启动 HCCL | **PASS**。10 layers，trainable `50725823147`，CP8，EP8，VP8，FSDP8，local experts 8，静态 BF16 参数、梯度和两份 AdamW moments 为 `47.24 GiB/rank` |
| A5 64P/256P preflight | `for world in 64 256; do python -m hyper_parallel.models.pangu_vl.recipe.a5 --config hyper_parallel/models/pangu_vl/recipe/a5_${world}p.yaml --preflight; done` | meta 构建，不启动 HCCL | **PASS**。64P 为 `52.65 GiB/rank`，256P 为 `11.68 GiB/rank` |
| A5 8P language smoke | `env PYTHONUNBUFFERED=1 bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8 --steps 1` | 8 张空闲 Ascend950DT | **PASS**。`ce=15.7694569`，`seconds=5.3276`，`peak_GiB=47.39` |
| A5 8P multimodal smoke | `env PYTHONUNBUFFERED=1 bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8 --steps 1 --multimodal` | 8 张空闲 Ascend950DT | **PASS**。`ce=15.7694006`，`seconds=5.1400`，`peak_GiB=47.63` |
| A5 8P multimodal 20 steps | `env PYTHONUNBUFFERED=1 bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8 --steps 20 --multimodal` | 同上 | **PASS**。20 步有限损失，最终 `ce=12.7472391`，Torch 峰值 `52.86 GiB` |
| Fixed-seed repeat | 同一 20 步命令再次执行 | 同上 | **PASS**。两次运行的 CE 最大绝对差 `5.16e-4`，最大相对差 `4.048e-5`，两次峰值均为 `52.86 GiB` |
| FP8 aligned recipes | `python -m hyper_parallel.models.pangu_vl.recipe.validate --recipes mxfp8 fp8_block_2d fp8_block_2d_fused` | 单卡 Ascend950DT | **PASS**。自定义 block 2D 扩展编译成功，三条 FP8 路径均完成前向、反向和更新 |
| Profiler baseline | `torch.distributed.run --standalone --nproc-per-node=8 -m hyper_parallel.models.pangu_vl.recipe.parallel --fsdp --ep 8 --cp 8 --embedding-tp 8 --ten --sink-fa --recipe bf16 --profile-dir <dir>` | 8P，HCCL 端口范围 `50000-50100` | **PASS**。10 步完成，rank0–7 均生成 profiler 原始数据并成功导出 msprof 文本结果 |
| Profiler prefetch A/B | 同上，增加 `--prefetch-depth 2`，端口范围 `50100-50200` | 8P | **PASS**。10 步完成并导出结果，用于和 `prefetch_depth=0` 比较 |

初次占卡期间的 8P 尝试在模型物化阶段因外部 `pangu_sophon_pytorch` 进程占用 HBM 而 OOM，随后在设备空闲后完成上述通过项。一次重复启动还遇到外部进程占用 HCCL 端口 16666，改用独立端口范围后通过。这两次属于环境事件。

### 5.2 Numerical correctness

- **源实现 baseline**：尚未完成 `pangu_sophon_pytorch` 提交 `2afd36576` 与 Hyper 的同权重 paired run。当前 8P 结果使用随机初始化和相同固定 seed，证明模型路径可训练和可重复，不能替代跨实现精度验收。
- **Hyper 自重复一致性**：20 步多模态运行与固定 seed 重复运行的 CE 最大绝对差为 `4.788e-4`，最大相对差为 `3.756e-5`，峰值显存均为 `52.86 GiB`。这满足自重复检查，不能推导源实现误差界。
- **FP8 对齐小模型**：BF16 `loss=5.4364972`，`grad_norm=71.5`。MXFP8、FP8 block 2D 和 fused 路径均为 `loss=5.4365864`，`grad_norm=71.0`，loss delta `8.92e-5`，logits cosine `0.998447`。专家梯度 cosine 分别为 `0.980962`、`0.980962` 和 `0.981063`。
- **首步和梯度**：8P 多模态首步 CE 为 `15.7694006`，单卡 tiny smoke 梯度范数为 `62.007126`。当前没有源实现同输入同权重的对应值。
- **长程精度和恢复**：未完成源实现 1,000 步 paired loss、源 checkpoint 转换、训练中断后的 8P resume，以及 64P/256P 跨机精度复核。

建议沿用 feature-doc 的默认验收口径。使用每步全局 CE 的 MAE 或 MRE 窗口比较，结合首步、梯度范数、固定 seed 重复和 checkpoint resume。该口径在本仓没有独立规则文件，源实现 paired run 完成后再给出最终精度结论。

### 5.3 Performance, memory and profiler timeline

#### 8P synthetic multimodal training

20 步运行的第 1 步包含初始化和编译，耗时 `4.9925 s`，第 2 步为 `1.6617 s`。第 3–20 步平均 `1.1844 s/step`，第 3–20 步最小值 `1.1168 s`，最大值 `1.4184 s`。最后一步 CE 为 `12.7472391`。Torch allocator 峰值从首步的 `47.63 GiB` 上升到后续的 `52.86 GiB`，运行期间没有继续增长。

成功重复运行的第 3–20 步平均为 `1.1325 s/step`，两次运行的差异来自 NPU runtime 和通信调度抖动。当前结果用于 Hyper 自身性能基线，尚未与源实现做同节点 A/B。

#### msprof baseline

原始 profiler 目录为 `/tmp/pangu_validation_20261228_8p_519/profile_8p_ten`。rank0 的导出文件位于该目录下的 `rank0_*/mindstudio_profiler_output/`。导出命令如下

```bash
rankdir=$(find /tmp/pangu_validation_20261228_8p_519/profile_8p_ten -maxdepth 1 -type d -name 'rank0_*' | head -1)
msprof --export=on --output="$rankdir" --type=text
```

基线使用 `prefetch_depth=0`，日志打印 `prefetch_units=0/0`。10 步中 rank 间最大 step elapsed 约 `3.257 s`，Torch allocator 最大值约 `67488.4 MiB`，折合 `65.91 GiB`。msprof `npu_mem` 记录的 HBM 使用区间约为 `81.39–81.93 GiB`，其中包含运行时、通信和非 Torch allocator 占用。

rank0 profiler 的通信统计如下。时间为 msprof 汇总的 kernel 时间，比例在通信类别内归一化。

| HCCL kernel | Count | Total | Ratio |
|---|---:|---:|---:|
| `hcom_allGather_AicpuKernel` | 1161 | 412.940 ms | 28.940% |
| `hcom_alltoallv_AicpuKernel` | 94 | 330.377 ms | 23.154% |
| `hcom_reduceScatter_AicpuKernel` | 547 | 419.291 ms | 29.386% |
| `hcom_allReduce_AicpuKernel` | 22 | 251.747 ms | 17.643% |
| `hcom_alltoall_AicpuKernel` | 14 | 12.506 ms | 0.876% |

timeline overlap analysis 的类别聚合为 `Computing=724.502 ms`、`Communication=1426.862 ms`、`Communication(Not Overlapped)=1418.624 ms`、`Free=135.742 ms`。按通信类别差值计算的重叠时间为 `8.238 ms`，重叠比例约 `0.58%`。这些是 timeline 事件的类别聚合，事件跨 stream 可能有重叠，不能直接相加为墙钟时间。当前 A5 配方的 `prefetch_depth=0` 与低重叠结果一致。

#### prefetch depth 2 对照

原始 profiler 目录为 `/tmp/pangu_validation_20261228_8p_519/profile_8p_ten_prefetch2`。该运行打印 `prefetch_units=41/41`。通信统计总量上升为 reduceScatter `548.894 ms`、allGather `533.902 ms`、alltoallv `477.689 ms`、allReduce `251.682 ms` 和 alltoall `16.782 ms`。timeline 类别聚合为 `Computing=736.929 ms`、`Communication=1828.949 ms`、`Communication(Not Overlapped)=1788.640 ms`、`Free=91.452 ms`，重叠时间 `40.309 ms`，重叠比例约 `2.20%`。

在这次合成负载中，prefetch depth 2 的第 10 步最大 rank elapsed 约 `3.531 s`，高于基线的 `3.257 s`。因此预取确实增加了时间线上的通信重叠，但本次样本没有体现为更低的 step time。该结论只针对当前 8P、10 层、BF16、合成图文输入和 profiler 配置。

#### Timeline 预期检查

已在 profiler 导出中观察到 HCCL allGather、alltoallv、reduceScatter、allReduce，以及 MatMulV3、Add、Mul、LogSoftmaxV2 等计算 kernel。通信类型和计算类别均有实际事件，说明 CP、EP、FSDP 和损失路径进入了同一条执行图。`step_trace` 导出为空数组，使用完整 `msprof_*.json` timeline 和 `communication_statistic.csv` 完成分析。

## 6. Dependencies and compatibility

### 6.1 Dependencies

- HyperParallel `upstream/master` at `55584f6df180c3d4ce125c0d90e1e6decd394c9a`，提供 MoE、LogicalDeviceMesh、模型注册和 HyperAutoModel 构建接口。
- `torch 2.12.0+cpu` 与 `torch_npu 2.12.0.post3`，本地设备为 Ascend950DT，驱动版本信息为 `25.1.rc3.2`。
- `transformers 5.19.0`。PanGu 配置使用 Transformers 5.x 的 `PreTrainedConfig` 生命周期，MoE 激活直接使用 `SiLUActivation`。
- HCCL 进程组和与设备匹配的 CANN runtime。FP8 block 2D 路径还需要 `omni_training_custom_ops` 的 PanGu quantization operator。
- 真实 MegaMoE MXFP8 运行需要对应的 HyperMulticore native runtime。当前单元测试只验证 quantizer 选择和状态键兼容，未把它计为 A5 FP8 system pass。

### 6.2 Compatibility constraints

- 模型构建必须通过 Hyper 的 `DistributedSetup` 传入 CP/EP/VP/FSDP 布局。直接手工给模块绑定不保证分片和通信契约一致。
- `TP=1`、`PP=1` 是当前模型实现的硬约束。扩大规模应优先扩展 `model_sharding`、attention 投影和 pipeline stage contract，再改变 recipe。
- 8P 使用完整 Engram 表 `[249631104,160]`，静态 47.24 GiB/rank 只包含参数、梯度和两份 AdamW moments，不含激活、临时张量、通信缓冲和 allocator padding。
- 视觉输入必须由上游完成 patch 切分、媒体 ID、T/H/W 位置和 placeholder 排布。模型不会替调用方解码图像或重排序列。
- 低精度替换必须在 parallel binding 和 native runtime 准备前完成。`enable_mxfp8` 在 runtime 已准备后会抛错，防止 quantizer 与已创建执行器不一致。

## 7. Change log

| Date | Author | Change |
|---|---|---|
| 2026-12-26 | Codex / HyperParallel PanGu migration | 从私仓 PanGu VL 集成复制模型包到主仓，rebase 到 `upstream/master`，完成兼容性修复、UT、单卡 NPU smoke、8P 20 步多模态训练、FP8 对齐检查和两组 msprof timeline 采集。源实现 paired precision 和跨机验证仍待补齐 |
| 2026-12-28 | Codex / HyperParallel PanGu migration | 在 Transformers 5.19.0 下重新完成整网 8P 语言、合成图文、20 步重复运行和两组 profiler 采集。8P 多模态最终 CE `12.7472391`，固定 seed 最大 CE 差 `5.16e-4`，Torch 峰值 `52.86 GiB/卡` |
