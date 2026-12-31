# Qwen4 Exp 多模态训练指南

Qwen3.8-Flash-Next 的多模态训练使用 Qwen4 Exp 解码器，通过 [VLM Trainer 入口](../../../scripts/train_vl.py)
启动。首次运行可先用[单卡示例](#单卡)完成一步训练，再用同一份数据切换到[单机四卡](#单机四卡)。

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
`--encoder-parallel` 和 `--field=value` 透传；默认 4 个训练进程，`--cropped` 默认 8 个、`--single` 默认 1 个，
`--nproc-per-node` 与 `NPROC_PER_NODE` 可覆盖默认值；通过 `QWEN4_EXP_MODEL_DIR`、`QWEN4_EXP_DATA` 指定本地
模型和数据路径。

## 1. 目录结构

```text
hyper_parallel/models/qwen4_exp/
├── README.md                          # 训练指南
├── __init__.py                        # 模型族包初始化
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

多模态配方通过 `model.load_model` 加载，`model.pretrained_model_name_or_path` 指定本地配置或权重目录。
`model.load_base_model=true` 加载 HF 权重，`false` 仅按配置初始化；加载不含 MTP 权重的 HF 检查点时需设置
`model.mtp_loss_weight=0.0`。

- 运行环境使用仓库支持的 Transformers 5.19.0（`requirements.txt` 为 `>=5.11.0,<5.20`）；仅在实际加载
  模型时导入对应的 Transformers 模块。
- 训练使用完整序列，关闭 KV cache；传入非空缓存或显式开启 `use_cache` 会报错。
- `qwen4_exp` 对应 `Qwen4ExpForConditionalGeneration`，本目录训练入口使用该多模态模型。
  `qwen4_exp_text` 对应的 `Qwen4ExpForCausalLM` 仍保留模型类与注册，但不再提供纯文本训练配方。
- HF 检查点按 Q、K、V 分段，训练参数按 K 头分组；`from_pretrained`、HyperParallel 加载器及
  `save_pretrained` 使用模型实例声明的双向转换，直接调用 Torch `state_dict()` 得到的是训练布局，
  手工导入 HF 字典时须先调用 `convert_gdn_state`。
- GDN 构造顺序会影响相同随机种子下的初始权重，跨版本比较应加载同一份权重。

### 参数冻结（`freeze_config`）

`load_model` 通过 `freeze_config` 支持按模块全限定名冻结指定子树，支持单个 glob 或列表，匹配规则为
`fnmatch`；匹配不到任何模块时会报错。冻结在分片规划和 FSDP 构建前执行，冻结参数不参与梯度归约和
优化器更新，但仍参与前向并保留在 checkpoint 中。

```yaml
model:
  freeze_config: model.visual*          # 冻结视觉塔，可写列表冻结多个子模块
```

常用匹配包括 `model.visual*`（视觉塔）、`model.language_model.embed_tokens`（文本嵌入）、
`lm_head`（输出头）和 `mtp*`（MTP）。默认配方不开启冻结；从随机初始化训练或进行并行/精度验证时应保持
视觉塔可训练。加载预训练权重进行语言部分微调时可按需冻结视觉塔；此时视觉前向仍会执行，与
`encoder_parallel` 同开时会降低其收益。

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

多模态配方通过 `ops.gated_residual: auto` 按设备选择门控残差，通过 `ops.gdn` 和 `ops.causal_conv1d` 选择 AscendC。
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
裁剪快速验证使用 `qwen4_exp_cropped.yaml`（八卡 FSDP8 + CP2 + EP2），`--cropped` 默认启动 8 个训练进程，
与配方的 `dp_shard_size: 8` 保持一致：

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --cropped
```

需要自定义进程数时显式传入 `--nproc-per-node`。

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

本目录不提交 `generated/` 生成物，模型训练不依赖 Codegen。`scripts/train_vl.py` 启动时会自动运行
best-effort Codegen sidecar，在 `hyper_parallel/models/qwen4_exp/generated/` 生成
audit-only 产物；sidecar 失败不会阻塞训练，生成物也不要提交到仓库。若需要手动查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行：

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --output ./outputs/qwen4_exp/codegen
```

输出仅用于查看，不要提交到仓库。

## 5. 验证

实验基于[裁剪配方](recipe/qwen4_exp_cropped.yaml)（8 层、hidden 256、约 112M 参数）和 `llava_1k_en`
真实图文数据：bf16、lr 1e-5、seed 42、全局批量 4、序列长度上限 2048、`mtp_loss_weight=0.0`。
原生组使用 HF 单卡实现（`force_hf=true`），高性能组使用 HyperParallel 四卡多维并行（FSDP4 + CP2 + EP2）。
稳态指标统计第 11–500 步，以 HF 单卡为基准逐步计算绝对误差和相对误差后取平均；
每项指标满足 MAE ≤ 0.01 或 MRE ≤ 1% 即通过。

### 单卡原生模型与四卡并行模型

| 指标 | MAE | MRE |
| --- | ---: | ---: |
| Loss | 0.000845 | 0.0073% |
| 梯度范数 | 0.002666 | 0.1898% |

### 多卡续训

八卡 FSDP8 + CP2 + EP2 训练 500 步，并在第 250 步保存完整检查点。用相同并行设置从该检查点恢复，
比较第 251–500 步：恢复训练与连续训练的 loss MAE 为 `3.2e-5`、梯度范数 MAE 为 `2.4e-5`。

### 多卡确定性

两次八卡训练从同一份初始权重独立启动，使用相同的随机种子、确定性设置和学习率计划。比较前 20 步：
梯度范数逐步完全一致，20 步中 19 步 loss 逐位一致，另一步 loss 差 `1e-4`；单卡 20 步重复运行
loss 和梯度范数逐位一致。

### 性能与显存

| 指标 | HF 原生单卡（精度基线） | HP 四卡并行 |
| --- | ---: | ---: |
| 步耗时 | 28.061s | 3.014s |
| 有效吞吐 | 21.7 tok/s | 201.8 tok/s |
| 峰值已分配/保留显存 | 6.43 / 7.08 GB | 5.36 / 5.68 GB |

一句话总结：四卡 HP（FSDP4 + CP2 + EP2）相对 HF 原生单卡基线的 loss MAE 为 `0.000845`、MRE 为
`0.0073%`，梯度范数 MAE 为 `0.002666`、MRE 为 `0.1898%`，满足精度要求；步时由 `28.061s` 降至
`3.014s`，有效吞吐由 `21.7 tok/s` 提升至 `201.8 tok/s`，峰值分配显存由 `6.43 GB` 降至 `5.36 GB`。

完整分组数据、续训与确定性明细等验证记录见 PR 描述。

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

- 训练要求 PP=1。TP 可分别开启 `sequence_parallel` 和 `loss_parallel`，目前仍在完善中。
  SP 在图文融合后沿序列切分，先按 CP 再按 TP 分配，序列长度须能被 CP × TP 整除。
  Loss Parallel 在各 TP 卡的局部词表上计算交叉熵。
- GDN 的 K、V 头数须能被 TP × CP 整除，EP=1 时共享专家中间维须能被 TP 整除，输入长度须能被 CP 整除。
- QSA 和 PLE 通过可微 AllGather 恢复完整上下文，输入越长显存和通信开销越高；完整权重所需容量需按
  实际设备单独评估。
- 训练使用完整未拼接序列，不支持拼接独立文档，也不支持 KV cache；MTP 仅支持 1 个草稿层且共享
  词嵌入和输出头。
- 后续计划：继续完善 TP/PP 并行组合支持，以及更大视觉负载下的 encoder parallel 训练能力。

遇到启动问题时，先检查可见卡数、模型目录和 processor 文件、数据 JSONL、序列长度与 CP 度数的
整除关系。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
