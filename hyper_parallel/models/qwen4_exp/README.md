# Qwen4 Exp 纯文本与多模态训练指南

Qwen3.8-Flash-Next 的纯文本和多模态训练共用 Qwen4 Exp 解码器。
纯文本训练使用 [LM Trainer](../../../scripts/train_lm.py) 和[离线文本配方](recipe/qwen4_exp_text_sparse_offline.yaml)。
多模态训练使用 [VLM Trainer 入口](../../../scripts/train_vl.py)。首次运行可先用
[单卡示例](#单卡)完成一步训练，再用同一份数据切换到[单机四卡](#单机四卡)。

| [启动选项](recipe/run.sh) | 模型配置                                 | 设备数 | 全局批量 | 序列长度上限 |
| --------------------- | ------------------------------------ | --: | ---: | -----: |
| `--single`            | [训练配置](recipe/qwen4_exp.yaml)（覆盖并行度） |   1 |    4 |   2048 |
| `--distributed`       | [训练配置](recipe/qwen4_exp.yaml)        |   4 |    4 |   2048 |

所有配方统一通过 `model.load_model` 加载模型：`model.pretrained_model_name_or_path` 指定配置/权重目录。
`load_model` 的 `load_base_model` 参数默认 `true`，但本目录配方均显式设为 `false`（按配置初始化）；
需要加载 HF 权重时改为 `true`。默认多模态配方 `micro_batch_size=1`、`max_steps=100`，
`model.mtp_loss_weight=0.1`，设为 `0.0` 可关闭 MTP。
默认四卡拓扑为 FSDP4 + CP2 + EP2；`encoder_parallel` 作为默认配方中的可选开关，默认关闭。
`run.sh` 是统一启动入口，支持 `--recipe`、`--cropped`、`--single/--distributed`、`--nproc-per-node`、
`--encoder-parallel`、`--task`、`--model-dir`、`--data` 和 `--field=value` 透传。

## 1. 目录结构

```text
hyper_parallel/models/qwen4_exp/
├── README.md                          # 训练指南
├── __init__.py                        # get_adapter_spec 与公共模型类懒加载导出
├── modeling_qwen4_exp.py              # 模型顶层组装、decoder/mtp/vision、load_model
├── qwen4_exp_spec.py                  # 注册、布局、物化与 encoder parallel 契约
├── checkpoint_mapping.py              # GDN 权重转换与 checkpoint mixin
├── sequence.py                        # CP 上下文、连续切片与诊断输出恢复
├── components/
│   ├── __init__.py                    # 组件包初始化
│   ├── gated_delta_net.py             # GDN 模型族构造与 local/CP 变体
│   ├── moe.py                         # 路由专家与公共 GroupedExperts/EP 对接
│   └── vision_attention.py            # 视觉 attention、编码器并行与特征路由
├── data/
│   ├── __init__.py                    # 数据契约包初始化
│   ├── batch.py                       # Qwen4 Exp 批处理与 CP 输入约定
│   └── image_metadata.py              # 图片网格与占位符校验
└── recipe/
    ├── qwen4_exp.yaml                 # 四卡多模态默认配方（encoder_parallel 可选）
    ├── qwen4_exp_cropped.yaml         # 八卡裁剪模型快速验证配方
    ├── qwen4_exp_text_sparse_offline.yaml # 四卡纯文本离线稀疏训练配方
    └── run.sh                         # 统一启动脚本
```

模型直接由公共模块族构造，不依赖 Codegen 生成物；本目录不提交 `generated/`。训练入口会自动启动
best-effort Codegen sidecar，在模型目录生成 `generated/` 审计产物；该过程失败不影响训练，生成物不入库。
如需手动查看导出源码或差异，可按 [Codegen 指南](../../../docs/guide/codegen.zh.md) 运行，并将输出放到
`./outputs/qwen4_exp/codegen`。

## 2. 原始模型与高性能实现

[官方 Qwen4 Exp 源码](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
由 Transformers 5.24.1 提供，包含视觉塔、文本解码器、GDN、QSA、MoE、PLE 和 MTP 定义。
[本地实现](modeling_qwen4_exp.py)由 `Qwen4ExpForConditionalGeneration` 组装网络，
`Qwen4ExpTextModel` 和 `Qwen4ExpTextDecoderLayer` 按 `layer_types` 选择 GDN 或 QSA；
Trainer 根据 `accelerator` / `fsdp_config` 建立拓扑并切分参数。

| 模块     | 模型族/实现                                                                                                                                                                                                     | 作用                                 |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 混合注意力  | 公共 [GatedDeltaNetModule](../../components/modules/attention/gated_delta_net/)、[CPGatedDeltaNetModule](../../components/modules/attention/gated_delta_net/cp_gated_delta_net.py)、公共 `QwenSparseAttentionModule`、`CPQwenSparseAttentionModule` 和 HF 掩码分支 | GDN 使用短卷积和递推状态；QSA 使用索引/块稀疏注意力     |
| 前馈网络   | 公共 `GroupedExpertsModule` / `EPGroupedExperts`、共享专家 SwiGLU                                                                                                                                        | 路由专家使用分组矩阵乘和 EP 分发；保留 HF 路由规则 |
| 归一化与残差 | `rms_norm_fp32_affine`、`GatedResidualModule`                                                                                                                                                                     | 保留 hyper-connection 残差流和 HF 混合顺序   |
| PLE    | HF `Qwen4ExpTextPLELayer` + 本地 `_SequenceHistory`                                                                                                                                                          | 保留哈希、卷积、EOS 屏蔽和 padding mask 语义    |
| 视觉输入   | 公共 vision_attention / RoPE、HF merger + 本地 `Qwen4ExpVisionPatchProjection`                                                                                                                                       | 视觉 patch 使用等价线性整块投影，保留五维卷积参数       |
| 位置编码   | HF `Qwen4ExpTextRotaryEmbedding` / `Qwen4ExpVisionRotaryEmbedding`                                                                                                                                         | 非持久 RoPE buffer 在 meta 物化后重建       |
| MTP    | [modeling_qwen4_exp.py](modeling_qwen4_exp.py)                                                                                                                                                              | 单层草稿预测，共享词嵌入和输出头                   |
| 权重转换   | [checkpoint_mapping.py](checkpoint_mapping.py)                                                                                                                                                              | GDN QKV/卷积行排列、专家/PLE 分片和 HF 格式往返   |

### 配置与权重契约

多模态和纯文本配方统一通过 `model.load_model` 加载，`model.pretrained_model_name_or_path` 指定本地配置或
权重目录，`model.task` 可为 `auto`、`multimodal` 或 `text`。`model.load_base_model=true` 加载 HF 权重，
`false` 仅按配置初始化；加载不含 MTP 权重的 HF 检查点时需设置 `model.mtp_loss_weight=0.0`。

- 参考实现为 Transformers 5.24.1 的 `transformers.models.qwen4_exp`；该版本超出仓库默认的
  Transformers 版本范围（`requirements.txt` 为 `>=5.11.0,<5.20`）。仓库支持的 Transformers 5.19.0
  已用于模型接口、权重往返及第 5 节原生 HF 基线验证。仅在实际加载模型时导入对应的 Transformers 模块。
- 训练使用完整序列，关闭 KV cache；传入非空缓存或显式开启 `use_cache` 会报错。
- `qwen4_exp_text` 对应 `Qwen4ExpForCausalLM`，`qwen4_exp` 对应 `Qwen4ExpForConditionalGeneration`。
  两个入口都在本目录加载 `Qwen4ExpTextModel`，纯文本模型只构建文本解码器和语言模型输出头。
- HF 检查点按 Q、K、V 分段，训练参数按 K 头分组；`from_pretrained`、HyperParallel 加载器及
  `save_pretrained` 使用模型实例声明的双向转换，直接调用 Torch `state_dict()` 得到的是训练布局，
  手工导入 HF 字典时须先调用 `convert_gdn_state`。
- GDN 构造顺序会影响相同随机种子下的初始权重，跨版本比较应加载同一份权重。

### 裁剪验证配置

[裁剪配方](recipe/qwen4_exp_cropped.yaml)通过 `model.config` 覆盖完整模型的维度，词表、特殊 token ID、
processor 和聊天模板仍复用 `pretrained_model_name_or_path`。裁剪时遵循以下原则：

- 按比例缩小文本/视觉隐藏维、中间维和头数，保留每 4 层一次 QSA、GDN 与 MoE、PLE、视觉塔等结构角色，
  避免只缩单一维度导致结构比例失衡。
- 保证并行整除要求：GDN K/V 头数可被 CP/TP 整除，专家数可被 EP 整除，输入序列长度可被 CP 整除。
- 只覆盖模型维度，不裁剪 tokenizer、processor、词表和特殊 token ID，便于直接复用完整模型资产。
- 配方默认 `load_base_model=false` 按配置初始化；第 5 节验证通过 `--model.load_base_model=true`
  加载共享的 `assets/hf_init` 权重，保证各组初始权重一致。

当前使用的裁剪配置见下表（约 112M 参数，可覆盖完整模型代码路径，同时显著降低验证显存和单步耗时）：

| 模块 | 参数 | 裁剪值 |
| --- | --- | --- |
| 文本解码器 | `hidden_size` | 256 |
| 文本解码器 | `num_hidden_layers` | 8 |
| 文本解码器 | `layer_types` | 6 层 GDN + 2 层 QSA（索引 3、7），`full_attention_interval=4` |
| 文本解码器 | `num_attention_heads` / `num_key_value_heads` / `head_dim` | 8 / 2 / 64 |
| GDN | `linear_num_key_heads` / `linear_num_value_heads` | 4 / 12 |
| GDN | `linear_key_head_dim` / `linear_value_head_dim` | 32 / 32 |
| QSA 索引器 | `indexer_budget` / `indexer_compress_ratio` | 8 / 4 |
| QSA 索引器 | `indexer_head_dim` / `indexer_kv_heads` / `indexer_n_heads` | 32 / 1 / 4 |
| MoE | `moe_intermediate_size` / `shared_expert_intermediate_size` | 128 / 128 |
| MoE | `num_experts` / `num_experts_per_tok` | 32 / 10 |
| PLE | `ple_layer_ids` / `ple_embed_dim` | `[2, 6]` / 256 |
| 超连接 | `hc_count` / `hc_lowrank` | 4 / 32 |
| 位置编码 | `max_position_embeddings` | 4096 |
| 视觉塔 | `depth` / `hidden_size` | 2 / 128 |
| 视觉塔 | `intermediate_size` / `num_heads` / `out_hidden_size` | 384 / 4 / 256 |
| 视觉塔 | `deepstack_visual_indexes` | `[]` |
| 训练选项 | `mtp_loss_weight` / `sparse_attention` / `indexer_loss_coeff` | 0.1 / true / 0.0 |

### A2 融合算子

多模态和纯文本配方通过 `ops.gated_residual: auto` 按设备选择门控残差，通过 `ops.gdn` 和 `ops.causal_conv1d` 选择 AscendC。
GDN 的 K/V 头宽须均为 128，其他头宽请将 `ops.gdn` 设为 `native`。需安装对应芯片版本的 FLA NPU 训练扩展与 CANN
ops-transformer，并加载配套 OPP 和动态库。配置显式选择的后端缺失时会报错。
门控残差的 AscendC 实现要求混合分支使用 BF16 或 FP16，残差旁路可保持 FP32。全 FP32 计算请设 `ops.gated_residual: native`。

- QSA 在全因果输入上使用 CANN 索引和块稀疏注意力。含 padding 的因果掩码按原顺序压紧可见键，
  每个样本只池化一次，批量选择完整块并保留各查询的尾块。自定义掩码按查询分批处理，保留文档边界。
  两条路径均沿用 HF 的掩码合并和注意力计算。设 `sparse_attention: false` 可固定使用 HF 逻辑。索引器 KL 仅适用于纯因果
  输入，`indexer_loss_coeff` 默认 0，以保持 HF 的训练目标。
- PLE 按位置对膨胀率取模分组执行短卷积。视觉塔逐帧调用双向注意力，编码器并行保留有效键边界。
  共享专家使用 SwiGLU，路由专家使用分组矩阵乘和 token 排列、还原。DeepSeek 路由器与本模型
  的投影精度和选路规则不同，保留 HF 路由。MTP 复用解码器，词表并行仍走原有分片交叉熵。
- 仅使用 CPU 或缺少可选扩展时，将 `ops` 下的 `gated_residual`、`gdn`、`causal_conv1d`、
  `pooled_indexer`、`pooled_indexer_kl` 和 `block_sparse_attention` 设为 `native`。

### 视觉与并行实现

- 视觉塔在创建 PatchEmbed 时直接创建整块投影，仍由 HF 执行 patch 重排、视觉块和合并层；
  完整 patch 使用等价线性投影并保留原来的五维卷积权重。
- TP 按词表切分嵌入和输出头，按头组切分 GDN，QSA、PLE、视觉塔和路由权重在 TP 组内复制。
  EP=1 时共享专家按中间维切分，输出在 TP 组内求和后再应用门控。TP 与 EP 同开时，MoE 先在 TP 组内
  切分 token，各 rank 对本地 token 执行完整共享专家，打包专家由 EP 管理。
- 默认四卡拓扑为 FSDP4 + CP2 + EP2：普通参数按 4 卡分片，专家数据并行分片度为 2，
  CP 与 EP 叠加；视觉塔、共享专家和路由在 CP 组内复制。
- GDN 使用 CP2 Ulysses，K、V 头数均须能被 CP 度数整除；QSA 和 PLE 通过可微 AllGather
  恢复完整上下文，再沿原查询区间切回。输入长度须为 CP 度数的整数倍。
- 训练使用完整未拼接序列，不支持拼接独立文档；MTP 仅支持 1 个草稿层且共享词嵌入和输出头。

## 3. 准备环境和数据

### 环境

从仓库根目录运行下列命令。先用 `npu-smi info` 确认可用设备，激活 CANN 和安装了 HyperParallel
的 Python 环境。请根据本机设备和 CANN 版本安装匹配的 PyTorch、`torch_npu`、torchvision 以及
仓库要求的 Transformers；使用 `python -m pip install --no-deps -e .` 指向本工作树，避免默认
依赖约束把本地验证所需的 Transformers 版本降级。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)

### 模型来源

`MODEL_DIR` 通过 `load_model` 读取配置；配方默认 `load_base_model=false`，适合从头训练。
如需加载已有 HF 权重，将 `model.pretrained_model_name_or_path` 指向检查点目录并设置
`model.load_base_model=true`。`MODEL_DIR` 需包含 `config.json`、processor、分词器和聊天模板：

```text
$MODEL_DIR/
├── config.json
├── processor_config.json / preprocessor_config.json
├── tokenizer.json / tokenizer_config.json
└── chat_template.json 或 chat_template.jinja
```

训练从本地读取模型配置和处理器文件，请提前准备好模型目录。

### 训练数据

`QWEN4_EXP_DATA`（兼容 `DATA`）指向 JSONL 文件，每行使用标准 `messages` 数组；用户消息的
`content` 包含图片路径和文本，最后一条消息为助手回复。示例：

```jsonl
{"messages":[{"role":"user","content":[{"type":"image","image":"images/cat.jpg"},{"type":"text","text":"图里是什么动物？"}]},{"role":"assistant","content":"一只猫。"}]}
```

数据按以下顺序进入模型：

1. `AutoProcessorTransform` 调用本地 processor，生成输入和对话监督标签；最后一条消息必须来自
   assistant，padding 位置的标签填 `-100`，不参与 loss。
2. `Qwen4ExpParallelBatch` 负责批处理和 CP 输入约定；每个样本必须有可监督回复，编码后不能超过
   `dataset.data_config.max_seq_len`（默认 2048）。
3. 模型内部准备全局 position、mask、PLE 输入后再沿 CP 切分；当前不支持把多个独立文档拼进同一条
   序列，序列长度必须是 CP 度数的整数倍。

只训练主模型时在启动命令中追加 `--model.mtp_loss_weight=0.0`。

## 4. 快速开始

所有命令从仓库根目录运行。脚本和配方默认从本地 HF 配置随机初始化权重。

### 纯文本离线训练

在[纯文本配方](recipe/qwen4_exp_text_sparse_offline.yaml)中设置文本模型配置和分词器目录、词表大小、
特殊 token ID 及 `dataset.data_path`。数据使用预分词的 Indexed Dataset，每个标签已对齐到待预测的下一个 token。
默认使用 FSDP2 和 CP2。每个 CP 组先读取完整序列，解码器完成位置计算和 PLE 输入准备后再切分。

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --recipe qwen4_exp_text_sparse_offline.yaml --task text
```

纯文本配方开启 QSA 索引器辅助损失。训练连续文本时请使用因果可见性，含 GDN 或 PLE 的模型不支持跨文档重置。

### 单卡

```bash
export QWEN4_EXP_MODEL_DIR=/path/to/qwen4_exp
export QWEN4_EXP_DATA=/path/to/messages.jsonl

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --single
```

快速检查一步训练可追加 `--training.max_steps=1`。`--single` 启动 1 个训练进程，并把 CP、EP、
FSDP 分片度覆盖为 1；`NPROC_PER_NODE` 可覆盖进程数。

### 直接使用 YAML

不使用 `run.sh` 时，可以把配方直接交给 `scripts/train_vl.py`；四卡示例为：

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 --module scripts.train_vl \
  hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --model.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.data_path="$QWEN4_EXP_DATA"
```

调整 CP/EP/FSDP 时同步覆盖 `--accelerator.cp_size`、`--accelerator.ep_size`、
`--fsdp_config.dp_shard_size`、`--fsdp_config.edp_shard_size`。

### 图片编码器并行

视觉编码器并行是[默认多模态配方](recipe/qwen4_exp.yaml)中的可选开关，默认 `enabled: false`，
使用 `--encoder-parallel` 开启。默认四卡拓扑为 TP1、PP1、CP2、EP2、FSDP4 和单样本微批。
开启视觉并行后支持纯文本和图片，暂不支持视频、序列并行、loss 并行和通信重叠；全局序列长度必须能被 CP 度数整除。

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed --encoder-parallel
```

视觉并行通过模型直接构造的 [vision_attention.py](components/vision_attention.py) 实现，不再依赖
recipe 的 `plan_overrides`。视觉适配器在源端读取全局图片占位符，按图片网格校验合并后的长度。
只发送本地 Patch，保留全局网格用于多模态位置编码。Decoder 完成 PLE 输入准备和 CP 切分后，
将路由到本卡的图片特征写入对应区间，再进入解码层。视觉参数布局沿用模型的原生声明。

| accelerator.encoder_parallel 选项 | 配方值 | 用途 |
| --- | --- | --- |
| encoder_cp_size | 2 | 必须整除视觉注意力头数及可用的 CP 组大小 |
| packed_attention | true | 整批交换 Q、K、V，每张图独立计算注意力 |
| projector_mode | sharded_dispatch | 按完整空间块分配 Merger，可切换为 leader |
| balance_cost | encoder_flops | 用视觉 Transformer 估算计算量分桶，可切换为 attention |

运行双卡测试前先确认 Linux、HCCL 和 torch_npu 环境可用。

```bash
python -m pytest -vs tests/torch/encoder_parallel/test_qwen4_exp_encoder_parallel.py -k cp2_packed_sharded
```

### 单机四卡

```bash
export QWEN4_EXP_MODEL_DIR=/path/to/qwen4_exp
export QWEN4_EXP_DATA=/path/to/messages.jsonl

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed
```

`--distributed` 默认启动 4 个训练进程，使用配方的 FSDP4 + CP2 + EP2（TP=1、PP=1）。
裁剪快速验证使用 `qwen4_exp_cropped.yaml`（八卡 FSDP8 + CP2 + EP2）：

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --recipe qwen4_exp_cropped.yaml --nproc-per-node=8
```

多模态配方默认 `micro_batch_size=1`、全局 batch 为 4；四卡拓扑的 CP 组内共享数据副本，每个数据副本
每步累积两次梯度，单卡模式按 Trainer 规则累积到全局 batch 4。学习率固定为 `1e-5`，优化器开启
FP32 主参数并配合 `fsdp_config.mix_precision.reduce_dtype: float32`。

四卡 TP2 + FSDP2 使用两个数据副本，以下命令关闭 MTP。

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --accelerator.tp_size=2 --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=2 --fsdp_config.edp_shard_size=4 --model.mtp_loss_weight=0.0
```

### 保存和恢复检查点

配方默认关闭检查点保存。以下示例使用相同的四卡配置在第 5 步保存 Trainer 分布式检查点，再从该
检查点恢复到第 10 步；`training.max_steps` 表示目标总步数：

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --checkpoint.save_ckpt=true --training.max_steps=5

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --checkpoint.restore_from=./outputs/qwen4_exp/global_step_5 \
  --checkpoint.save_ckpt=true --training.max_steps=10
```

单卡使用 `--single`。八卡 FSDP8 + CP2 + EP2 的保存与恢复已在第 5 节验证：从第 250 步恢复到第 500 步，
第 251–500 步与连续训练的 loss MAE 为 `3.2e-5`。

### Codegen

本目录不提交 `generated/` 生成物，模型训练不依赖 Codegen。`scripts/train_vl.py` 和 `scripts/train_lm.py`
启动时会自动运行 best-effort Codegen sidecar，在 `hyper_parallel/models/qwen4_exp/generated/` 生成
audit-only 产物；sidecar 失败不会阻塞训练，生成物也不要提交到仓库。若需要手动查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行：

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --output ./outputs/qwen4_exp/codegen
```

输出仅用于查看，不要提交到仓库。

## 5. 精度与性能验证

验证基于[裁剪配方](recipe/qwen4_exp_cropped.yaml)（8 层、hidden 256、约 112M 参数）和 `llava_1k_en`
真实图文数据，A–E、G1、G4 及 micro2 组训练 500 步，F、GBS=16 组 100 步：bf16、lr 1e-5、seed 42、
全局批量 4（G1/G4 为 8，GBS=16 组为 16）、序列长度上限 2048、`mtp_loss_weight=0.0`。A/A8 组为原生 HF
单卡基线（`force_hf=true`，Transformers 5.19.0），B–G 组走 HP 模型路径；B–G 及 micro2 组为合入
townwish Qwen4 Exp 修改与 FSDP/OpSelect 更新后的最新代码重跑结果。测试环境未安装 `cann_ops_transformer`，
HP 组统一关闭 gated residual 的 AscendC 路径并追加 `--ops.gdn=native --ops.causal_conv1d=native`
（验证时旧分支使用 `--model.gated_residual_backend=eager`，当前分支对应 `--ops.gated_residual=native`）；
其余算子按配方默认，`auto` 走 `torch_npu`，QSA 索引与块稀疏注意力走 CANN。稳态指标跳过前 10 步；CP2 下
日志 `step_tokens` 为 2 倍重复计数，吞吐已按真实数据 token 折算。

| 组 | 拓扑                | 步数  | loss 均值    | grad 均值    | 单步耗时    | 有效吞吐      | 峰值分配/预留 (GB)  |
| -- | ----------------- | --- | --------- | --------- | ------- | --------- | ------------- |
| A  | HF 原生单卡 `force_hf` | 500 | 11.382163 | 1.195672  | 29.432s | 20.7 tok/s  | 6.43 / 7.08   |
| B  | HP 单卡             | 500 | 11.381808 | 1.196070  | 4.833s  | 125.8 tok/s | 7.83 / 8.45   |
| C  | 4 卡 FSDP4          | 500 | 11.381756 | 1.196399  | 1.404s  | 433.2 tok/s | 6.45 / 6.91   |
| D  | 4 卡 FSDP4+CP2+EP2  | 500 | 11.381938 | 1.195725  | 3.014s  | 201.8 tok/s | 5.36 / 5.68   |
| E  | 8 卡 FSDP8+CP2+EP2  | 500 | 11.381780 | 1.195928  | 1.592s  | 382.0 tok/s | 5.10 / 5.74   |
| F  | 4 卡 + encoder parallel | 100 | 11.864796 | 1.638821  | 2.997s  | 206.4 tok/s | 5.36 / 5.68   |

精度以 A 组为基线并按相同 step 对齐，全部满足 `MAE ≤ 0.01` 或 `MRE ≤ 1%`：

| 对比                              | loss MAE | loss MRE | grad MAE | grad MRE | 单步最大 loss MRE |
| ------------------------------- | -------- | -------- | -------- | -------- | ------------- |
| B vs A（HP 单卡）                   | 0.000939 | 0.0082%  | 0.002949 | 0.2088%  | 0.0501%       |
| C vs A（FSDP4）                   | 0.000902 | 0.0078%  | 0.003726 | 0.2521%  | 0.0498%       |
| D vs A（FSDP4+CP2+EP2）           | 0.000921 | 0.0080%  | 0.002782 | 0.1969%  | 0.0529%       |
| E vs A（FSDP8+CP2+EP2）           | 0.000960 | 0.0083%  | 0.002900 | 0.2064%  | 0.0473%       |
| F vs D（encoder parallel 对照，1–100 步） | 0.001524 | 0.0129%  | 0.006628 | 0.4015%  | 0.0391%       |

B–E 组 grad MRE 均不超过 `0.26%`，F 相对 D 为 `0.40%`；早期个别步（如 C 在 step 54）会因微小数值路径
差异出现瞬态 grad 偏差（单步最大 grad MRE 约 `22.8%`，其余组单步最大不超过约 `4.3%`），不影响整体
MAE/MRE 验收。原生 HF 与 HP 路径之间的数值差异大于并行拓扑间差异（HP 单卡 vs 原生 HF 单卡 loss MAE
`0.000939`、grad MAE `0.002949`），B–E 各组相对原生 HF 基线仍全部通过。

断点续训与确定性：

| 项目                          | 结果                                                        |
| --------------------------- | --------------------------------------------------------- |
| 恢复（251–500）vs 连续训练（251–500）  | loss MAE `3.2e-5`、MRE `0.0003%`；grad MAE `2.4e-5`、MRE `0.0023%` |
| 恢复（251–500）vs HF（251–500）    | loss MAE `0.000611`，偏置 `-0.000207`                          |
| 连续 E（251–500）vs HF（251–500）  | loss MAE `0.000618`，偏置 `-0.000226`                          |
| 单卡 20 步重复两次                  | loss、grad 逐位相同（最大绝对差 0）                                    |
| 8 卡 20 步重复两次                 | grad 逐位相同；20 步中 19 步 loss 逐位相同，step 8 loss 差 `1e-4`      |

续训偏置与连续训练偏置一致，说明保存/恢复忠实复现训练轨迹；与 HF 的残余偏置来自数值路径差异。
性能方面，HP 单卡步时约为原生 HF 单卡的 1/6.1（4.833s vs 29.432s）；原生 HF 路径未启用 HP 的融合算子与
稀疏注意力后端，日志显示 FLA Triton Ascend kernel 以及 `causal_conv1d` 回退到 PyTorch 参考实现，因此 A 组
仅作精度基线，吞吐对比以 HP 各拓扑组为准。HP FSDP4 相对 HP 单卡扩展 3.44 倍；CP2 + EP2 相对 FSDP4 以约
2.15 倍单步耗时换取约 17% 的峰值显存下降，8 卡相对 4 卡近似线性（1.89 倍）；encoder parallel 在视觉占比
很小的裁剪模型上单步慢约 0.7%（2.997s vs 2.975s），需要在更大视觉负载下再评估收益。

同 `global_batch_size=8` 的 500 步补充验证（A8 为 HF 原生单卡基线，G1/G4 为 HP 拓扑）：

| 组 | 拓扑 | loss MAE vs A8 | grad MAE vs A8 | 单步耗时 | 有效吞吐 | 峰值分配显存 |
| -- | --- | ---: | ---: | ---: | ---: | ---: |
| A8 | HF 原生单卡，GBS=8 | — | — | 56.896s | 21.4 tok/s | 6.43 GB |
| G1 | 8 卡 FSDP8+CP1+EP1，GBS=8 | 0.000574 | 0.001381 | 1.456s | 836.6 tok/s | 6.30 GB |
| G4 | 8 卡 FSDP8+CP2+EP2，GBS=8 | 0.000453 | 0.001405 | 3.149s | 386.8 tok/s | 5.15 GB |

G1/G4 相对 A8 的 loss MRE 分别为 `0.0050%`、`0.0039%`，grad MRE 分别为 `0.1223%`、`0.1247%`；
G4 相对 G1 的 loss MAE 为 `0.000482`。GBS=8 下 G1 速度约为 G4 的 2.16 倍，G4 峰值显存低约 1.15 GB；
另做 GBS=16 的 100 步性能摸底，8 卡 FSDP8+CP2+EP2 有效吞吐约 405 tok/s、峰值分配显存 5.15 GB。

同 4 卡 FSDP4+CP2+EP2 拓扑、GBS=4 下 `micro_batch_size=2` 的 500 步对比（此时 `dp_size=2`、
`num_micro_batches=1`）：

| 组 | micro_batch_size | loss 均值 | grad 均值 | loss MAE vs A | grad MAE vs A | 单步耗时 | 有效吞吐 | 峰值分配/预留 (GB) |
| -- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 1 | 11.381938 | 1.195725 | 0.000921 | 0.002782 | 3.014s | 201.8 tok/s | 5.36 / 5.68 |
| D_micro2 | 2 | 11.381781 | 1.196084 | 0.000819 | 0.002716 | 1.603s | 379.3 tok/s | 10.10 / 11.13 |

D_micro2 相对 D 的 loss MAE 为 `0.000817`、MRE `0.0071%`，grad MAE 为 `0.002754`、MRE `0.1957%`，
精度满足阈值；单步耗时降至约 1/1.88，吞吐提升约 1.88 倍，峰值分配显存约增至 1.88 倍。

## 6. 回归测试

在仓库根目录运行单元测试，检查模型注册、权重转换、HF 图文前向和反向、MTP 以及视觉特征路由。
测试使用小模型配置，无需下载预训练权重。

```bash
python -m pytest -q tests/ut/auto_models/models/qwen4_exp
```

在 Ascend 环境中运行以下分布式测试。首条命令使用两张卡，第二条命令最多使用四张卡。

```bash
python -m pytest -q tests/torch/auto_models/distributed/test_qwen4_direct.py -k npu
python -m pytest -q tests/torch/encoder_parallel/test_qwen4_exp_encoder_parallel.py
```

## 7. 限制与后续计划

- 训练要求 PP=1。TP 可分别开启 `sequence_parallel` 和 `loss_parallel`。SP 在图文融合后沿序列切分，
  先按 CP 再按 TP 分配，序列长度须能被 CP × TP 整除。Loss Parallel 在各 TP 卡的局部词表上计算交叉熵。
  TP 布局（含 `sequence_parallel` / `loss_parallel` 各自启用的组合）目前仅由单元测试覆盖，端到端训练精度
  和性能尚未验证。
- GDN 的 K、V 头数须能被 TP × CP 整除，EP=1 时共享专家中间维须能被 TP 整除，输入长度须能被 CP 整除。
- QSA 和 PLE 通过可微 AllGather 恢复完整上下文，输入越长显存和通信开销越高；四卡拓扑适合小尺寸
  验证，完整权重所需容量要按实际设备单独评估。
- 训练使用完整未拼接序列，不支持拼接独立文档，也不支持 KV cache；MTP 仅支持 1 个草稿层且共享
  词嵌入和输出头。
- 已验证：裁剪模型上 HF 原生单卡、HP 单卡、FSDP4、FSDP4/FSDP8 + CP2 + EP2 的 500 步精度、
  GBS=8 下 HF 单卡与 FSDP8+CP1+EP1、FSDP8+CP2+EP2 的精度/性能对比、八卡断点续训、
  单卡与八卡两次同配置重复运行一致性、micro_batch_size=2 的 4 卡 FSDP4+CP2+EP2 精度/性能，
  以及稳态性能和峰值显存（见第 5 节）。
- 未验证：完整规模预训练权重上的长程训练、TP 与 PP 拓扑的精度和性能、更大视觉负载下 encoder parallel
  的收益。已验证配置均关闭 `cann_ops_transformer`，融合算子后端差异需要在具备该组件的环境中复测。

遇到启动问题时，先检查可见卡数、模型目录和 processor 文件、数据 JSONL、序列长度与 CP 度数的
整除关系。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
