# Qwen3.5 并行训练指南

本目录提供用 HyperParallel 模型族组件构建的 Qwen3.5 原生 dense 文本与图文模型，支持单卡和多卡训练。
文本模型基于 `Qwen35ForCausalLM`，图文模型基于 `Qwen35ForConditionalGeneration`，两者共用
`Qwen35TextModel` 中的 GDN / gated GQA 混合解码器和 `load_model()` 加载入口。
`force_hf=true` 可回退到 Transformers 原生实现。

下面的命令都从仓库根目录运行，训练配方默认使用本地模型与数据目录。

## 1. 目录结构

```text
hyper_parallel/models/qwen3_5/
├── README.md                         # 训练指南
├── __init__.py                       # 模型包入口
├── qwen3_5_spec.py                   # 模型注册、TP 分片规则与视觉塔 FSDP 策略
├── checkpoint_mapping.py             # 文本权重导出与布局还原
├── modeling_qwen3_5.py               # 文本与图文模型构建、并行度校验
├── data/
│   ├── __init__.py
│   ├── batch.py                      # GDN 文本与图文批次整理、CP 切分
│   └── packed_runtime.py             # 线性注意力和全注意力共用的文档边界
├── components/
│   ├── __init__.py
│   ├── chunk_loss.py                 # 文本与图文分块交叉熵
│   ├── encoder_parallel.py           # 图像 Encoder-DP/CP 桥接与注意力替换
│   └── vision_parallel.py            # 图文模型构建与 CP 前向适配
└── recipes/
    ├── train_text.yaml               # 文本训练配方
    ├── train_vlm.yaml                # 图文训练配方
    └── train_vlm_encoder_cp.yaml     # 图文 + Encoder-CP 训练配方
```

### 迁移已有训练配置

如果使用自己保存的 YAML，请更新下表中的 `_target_` 模块路径，保留末尾的类名或函数名。
所有路径均相对于 `hyper_parallel.models.qwen3_5`。

| 原模块 | 当前模块 | 入口 |
| --- | --- | --- |
| `cp_batch` | `data.batch` | `GDNCPDataCollator`、`GDNCPParallelBatch` |
| `components.vlm_cp` | `data.batch` | `QwenVLMDataCollator`、`QwenVLMParallelBatch` |
| `components.vlm` | `components.vision_parallel` | `build_qwen_vlm` |
| `components.packed_runtime` | `data.packed_runtime` | `Qwen35PackedRuntime` |
| `components.linear_attention_decoder` | `modeling_qwen3_5` | `qwen3_5_linear_attention_decoder_wrapper`、`qwen3_5_packed_model_wrapper` |

仓内配方已更新。
文本和图文模型都通过模型注册加载 `components/chunk_loss.py`。批处理先在全局序列上移位标签，
再按 CP 切分。损失函数直接使用局部目标，避免在分片或分块边界重复移位。

## 2. 原始模型与高性能实现

`modeling_qwen3_5.py` 保留 Transformers Qwen3.5 decoder 契约：`config.layer_types` 逐层选择
`linear_attention` 或 `full_attention`，每层包含 pre-norm residual 结构、SwiGLU MLP 和 Qwen3.5 的
零中心 RMSNorm。模型参数名和磁盘 checkpoint 布局保持与 Transformers 一致；加载时注册权重转换，
文本导出通过 `checkpoint_mapping.py` 恢复原生命名空间，checkpoint 中的 `mtp.*` 键按
unexpected key 忽略，不阻断加载。 [本地模型源码](modeling_qwen3_5.py)

| 模块 | 模型族 | 作用 |
| --- | --- | --- |
| 位置编码 | `RotaryEmbedding` | 文本 RoPE 与多模态 mRoPE（`mrope_interleaved`） |
| 线性注意力 | `GatedDeltaNet` | `linear_attention` 层的 GDN，参数与 TP/CP 分片由模块族校验 |
| 全注意力 | `GatedGroupedQueryAttention` | `full_attention` 层的门控 GQA，含 Q/K RMSNorm |
| 前馈网络 | `MLP` | 按 Qwen3.5 配置使用 SwiGLU |
| 归一化 | `OffsetRMSNorm` | 沿用上游零中心权重 `x * (1 + weight)` |
| 视觉塔 | Transformers `Qwen3_5Vision*` | 图文模型保留上游 `AutoModel.from_config(config.vision_config)`，文本解码器使用 HyperParallel 原生实现 |

`load_model()` 根据 `config.vision_config` 是否为 `None` 选择 `Qwen35ForCausalLM` 或
`Qwen35ForConditionalGeneration`，默认使用 HyperParallel 原生实现；`force_hf=true` 选择
Transformers Qwen3.5 实现。`qwen3_5_spec.py` 注册 `qwen3_5`（图文）和 `qwen3_5_text`（文本）
两个模型标识及其并行、loss 和 checkpoint 契约。

图文 CP 路径通过 `data/batch.py` 的 `QwenVLMParallelBatch` 构造本地 token 区间和图像几何，
`components/vision_parallel.py` 只替换图像特征插入与 CP loss 对齐，复用所选模型的 decoder 和 LM head。默认每个 CP rank
按本地占位符选取图像特征；`components/encoder_parallel.py` 提供可选的图像 Encoder-DP/CP 桥接，
通过 `plan_overrides` 替换视觉注意力模块。 [模块族说明](../../../docs/guide/linear_attention_module_families.md)

文本 CP / packed 路径通过 `data/packed_runtime.py` 的 `Qwen35PackedRuntime` 从全局
`cu_seq_lens` 构造紧凑文档边界。原生 `Qwen35TextModel` 使用这些边界处理文档隔离，
不再构造局部稠密掩码。原生解码层直接透传元数据，无需额外安装包装器。对需要改写前向的外部模型，
可使用 `modeling_qwen3_5` 中的兼容入口。
[线性注意力 TND CP](../../../docs/guide/linear_attention_tnd_cp.md)

## 3. 准备环境和数据

### 环境

先确认宿主机能用 `npu-smi info` 查到要使用的卡。使用本机 Python 环境时，按 uv 指南安装依赖并激活
CANN；使用容器时，按 Docker 指南获取镜像并启动容器。需要安装支持 Qwen3.5 模型族的 Transformers
以及匹配的 PyTorch、torch_npu 和 CANN。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)

### 文本模型的初始化与 Transformers 版本

HP 原生 Dense 和 MoE 文本模型通过[共享初始化规则](components/initialization.py)声明从头训练的参数分布。
校验这些规则时使用 **Transformers 5.19.0**。两个模型均显式指定 GDN 的 `A_log = log(U(0.01, 16))`、
`dt_bias = 1` 和输出归一化权重 1。GDN 短卷积与线性层都用 `initializer_range` 作为正态分布标准差。
Offset RMSNorm 存的是偏移量，初值为 0，实际缩放为 1。全注意力的 Q/K 归一化在 Dense 中存直接缩放量，
初值为 1，在 MoE 中存偏移量，初值为 0。两者的有效缩放都从 1 开始。

| 入口 | 初始化行为与版本要求 |
| --- | --- |
| HP 原生文本模型经框架从 meta 物化 | 执行上述规则，跳过 HF 的递归初始化。构造模型、配置和前向仍依赖 Transformers。建议使用 5.19.0 复现 |
| `force_hf=true` 或原生 HF 模型加组件替换 | 沿用所安装版本的 HF 策略。实测 5.11.0 的 GDN 取 `log(U(0, 16))`，5.19.0 取 `log(U(0.01, 16))` |
| 图文模型、自定义模型类以及直接调用构造函数 | 保留既有初始化入口，未切换到文本模型的物化计划 |

仓库的通用依赖范围见 [requirements.txt](../../../requirements.txt)。
5.11.0 缺少 HP Dense 文本实现导入的 `create_recurrent_attention_mask`，不能用作该实现的复现环境。
升级 Transformers 或比较两种实现时，记录实际模型类与版本。省去重复抽样会改变固定种子对应的具体权重，
做逐元素对照时应加载同一份初始权重。
使用框架的 `load_pretrained_weights(..., strict=False)` 导入不完整权重时，
HP 原生文本模型要求用 `missing_actions` 为每个缺失键指定 `preserve` 或 `initialize`。
前者要求目标已有有效值，后者目前只支持未分片的普通张量。

### 模型和数据

三个配方默认使用下列本地输入目录；可以直接按路径准备，或修改 YAML 中的对应字段。

| 配方 | 模型与分词器 | 训练数据 |
| --- | --- | --- |
| [train_text.yaml](recipes/train_text.yaml) | `./inputs/text_model`；分词器 `./inputs/tokenizer` | `./inputs/text.jsonl`，`sharegpt` 对话格式，`max_seq_len=4096` |
| [train_vlm.yaml](recipes/train_vlm.yaml) | `./inputs/model`（含 processor 与权重） | `./inputs/messages.jsonl`，Omni SFT 在线映射，`max_seq_len=8192` |
| [train_vlm_encoder_cp.yaml](recipes/train_vlm_encoder_cp.yaml) | `./inputs/model`（含 processor 与权重） | `./inputs/messages.jsonl`，Omni SFT 在线映射，`max_seq_len=8192` |

文本配方使用 `TextParallelBatch`（`attention_mode: dense`，标签已预移位）和 `ChunkedCausalLMLoss`
（`chunk_size=1024`）。图文配方使用 `OmniPackingLoader`、`QwenVLMParallelBatch`（`sequence_alignment=128`）
和 `AutoProcessorTransform`；当前图文 CP 批次校验仅支持图片输入。

## 4. 快速开始

三个配方默认使用 `model_init_dtype: float32`、FP32 主权重、BF16 参数与 FP32 梯度规约，优化器为
AdamW（学习率 `1e-5`、`max_grad_norm=1.0`），默认 `max_steps=40`、全局批量 16、每卡微批量 1。
快速功能检查可用 `--training.max_steps=3` 缩短步数。

### 文本单卡

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_lm.py \
  hyper_parallel/models/qwen3_5/recipes/train_text.yaml
```

配方默认 TP=1、CP=1、EP=1、FSDP=1，训练 1 个进程。

### 文本单机多卡

```bash
torchrun --standalone --nproc-per-node=8 scripts/train_lm.py \
  hyper_parallel/models/qwen3_5/recipes/train_text.yaml \
  --accelerator.tp_size=1 --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=8
```

按可用卡数和拓扑覆盖 `accelerator` 与 `fsdp_config` 字段即可。需要在文本 CP 下启用 packed
文档隔离时，在 `TextParallelBatch` 配置中增加 `attention_mode: compressed` 和
`runtime_input_adapter._target_: hyper_parallel.models.qwen3_5.data.packed_runtime.Qwen35PackedRuntime`，
其余 token 布局和 full-attention 后端沿用训练配方。 [线性注意力 TND CP](../../../docs/guide/linear_attention_tnd_cp.md)

### 图文单卡

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_vl.py \
  hyper_parallel/models/qwen3_5/recipes/train_vlm.yaml
```

图文配方使用 `VLMTrainer` 和 `QwenVLMParallelBatch`，默认 TP=1、CP=1、EP=1、FSDP=1。

### 图文与 Encoder-CP

```bash
torchrun --standalone --nproc-per-node=4 scripts/train_vl.py \
  hyper_parallel/models/qwen3_5/recipes/train_vlm_encoder_cp.yaml
```

该配方默认 4 卡：FSDP2、CP2、`encoder_parallel.enabled=true` 且 `encoder_cp_size=2`，并通过
`plan_overrides` 将 `model.visual.blocks.*.attn` 替换为
`hyper_parallel.models.qwen3_5.components.encoder_parallel.replace_vision_attention`。
`encoder_cp_size` 需与解码器 CP × TP 和视觉注意力头数兼容。

### 使用原生 Transformers

需要对照原始实现时，用 `force_hf=true` 选择 Transformers Qwen3.5 模型；配方默认指定 `sdpa` 注意力后端。

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_lm.py \
  hyper_parallel/models/qwen3_5/recipes/train_text.yaml \
  --model.force_hf=true --model.attn_implementation=sdpa
```

图文模型同样可在 `VLMTrainer` 配方中设置 `model.force_hf: true`。

## 5. 验证

### 结构和模块精度

在仓库根目录运行模型单测。用例覆盖文本/图文 checkpoint 往返、绑定词表、`mtp.*` 忽略、官方
config 参数面、GDN/gated GQA 前向与梯度、CP/packed 批次边界以及 Encoder-CP 传输布局。

```bash
python -m pytest -q tests/ut/auto_models/models/qwen3_5
```

### 官方 0.8B 配置核对

使用官方 `Qwen/Qwen3.5-0.8B` 的 `config.json` 在 meta 设备构建原生模型，与官方 checkpoint 的
非 `mtp.*` 张量头信息核对，结果如下。

| 项 | 结果 |
| --- | --- |
| 官方非 `mtp.*` 张量数 | 473 |
| 原生模型张量数 | 462 |
| 名称交集 | 455 |
| shape 不匹配 | 0 处 |
| 融合 `linear_qkv` 层 | 3 / 7 / 11 / 15 / 19 / 23 |
| GDN 层数 | 18 |
| `mrope_section` | `(11, 11, 10)` |

官方配置 `tie_word_embeddings=true` 时 checkpoint 不含 `lm_head.weight`，原生侧解析为与
`embed_tokens.weight` 共享存储；原生多出的 `lm_head.weight` 不写入官方布局。上述几何核对的
UT 用例见 `test_qwen3_5_checkpoint_fidelity.py`。

## 6. 限制与后续计划

训练路径要求 `use_cache=False` 且不传 `past_key_values`，`Qwen35TextModel` 会对缓存参数直接报错。
图文 CP forward 只支持关键字参数、未缓存训练，暂不聚合 router auxiliary loss，并要求
`return_dict=True`、`logits_to_keep=0`；图文批次校验只支持图片，视频输入会明确报错。

高性能实现以单机昇腾 NPU 训练为主，GPU、多机、流水线并行（PP）以及图文 Encoder-CP 的完整精度
和长稳验收仍待补充。遇到启动问题时，先检查可见卡数、模型目录、processor/tokenizer 和数据文件。
常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
