# Qwen4 Exp 纯文本与多模态训练指南

Qwen3.8-Flash-Next 的纯文本和多模态训练共用 Qwen4 Exp 解码器。
多模态训练使用 [VLM Trainer 入口](../../../scripts/train_vl.py)。首次运行可先用
[单卡示例](#单卡)完成一步训练，再用同一份数据切换到[单机四卡](#单机四卡)。

| [启动选项](recipe/run.sh) | 模型配置                                 | 设备数 | 全局批量 | 序列长度上限 |
| --------------------- | ------------------------------------ | --: | ---: | -----: |
| `--single`            | [训练配置](recipe/qwen4_exp.yaml)（覆盖并行度） |   1 |    4 |   2048 |
| `--distributed`       | [训练配置](recipe/qwen4_exp.yaml)        |   4 |    4 |   2048 |

多模态配方默认 `micro_batch_size=1`、`max_steps=100`，从本地 `model.config.pretrained_model_name_or_path` 读取配置并随机初始化
权重；`model.mtp_loss_weight=0.1`，设为 `0.0` 可关闭 MTP。默认四卡拓扑为 FSDP4 + CP2 + EP2。
启动脚本读取 `QWEN4_EXP_MODEL_DIR`（兼容 `MODEL_DIR`）和 `QWEN4_EXP_DATA`（兼容 `DATA`），也支持
在命令行末尾用 `--field=value` 覆盖配置。

## 1. 目录结构

```text
hyper_parallel/models/qwen4_exp/
├── README.md                          # 训练指南
├── __init__.py                        # 懒加载导出 Qwen4Exp 公共模型类
├── modeling_qwen4_exp.py              # 组装视觉塔、文本解码器、输出头和可选 MTP
├── qwen4_exp_spec.py                  # 模型注册，声明布局和参数物化方式
├── components/
│   ├── batch.py                       # Qwen4 Exp 批处理与 CP 输入约定
│   ├── checkpoint.py                  # GDN 权重转换与 checkpoint mixin
│   ├── decoder.py                     # 解码器层、GDN/QSA/PLE 的 CP 历史与初始化
│   ├── encoder_parallel.py           # 图片编码器并行与特征路由
│   ├── gated_delta_net.py             # GDN 模型族构造与 local/CP 变体
│   ├── image_metadata.py             # 图片网格与占位符校验
│   ├── layout.py                      # 参数布局与原生并行绑定
│   ├── moe.py                         # 路由专家与公共 GroupedExperts/EP 对接
│   ├── mtp.py                         # 可选单层 MTP 草稿预测
│   ├── sequence.py                    # CP 上下文、连续切片与诊断输出恢复
│   └── vision.py                      # 视觉整块投影（保留 5D 卷积权重）
└── recipe/
    ├── train_encoder_parallel.yaml   # 四卡图片编码器并行训练配方
    ├── qwen4_exp.yaml                 # 四卡 FSDP4 + CP2 + EP2 训练配方
    └── run.sh                         # 单卡/四卡启动脚本
```

模型直接由公共模块族构造，不依赖 Codegen
生成物；本目录不提交 `generated/`。如需查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行，并将输出放到
`./outputs/qwen4_exp/codegen`。

## 2. 原始模型与高性能实现

[官方 Qwen4 Exp 源码](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
由 Transformers 5.24.1 提供，包含视觉塔、文本解码器、GDN、QSA、MoE、PLE 和 MTP 定义。
[本地实现](modeling_qwen4_exp.py)由 `Qwen4ExpForConditionalGeneration` 组装网络，
`Qwen4ExpTextModel` 和 `Qwen4ExpTextDecoderLayer` 按 `layer_types` 选择 GDN 或 QSA；
Trainer 根据 `accelerator` / `fsdp_config` 建立拓扑并切分参数。

| 模块     | 模型族/实现                                                                                                                                                                                                     | 作用                                 |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 混合注意力  | 公共 [GatedDeltaNetModule](../../components/modules/attention/gated_delta_net/)、[CPGatedDeltaNetModule](../../components/modules/attention/gated_delta_net/cp_gated_delta_net.py)、公共 `QwenSparseAttentionModule` 和 HF 掩码分支 | GDN 使用短卷积和递推状态；QSA 使用索引/块稀疏注意力     |
| 前馈网络   | 公共 `GroupedExpertsModule` / `EPGroupedExperts`、共享专家 SwiGLU                                                                                                                                        | 路由专家使用分组矩阵乘和 EP 分发；保留 HF 路由规则 |
| 归一化与残差 | `rms_norm_fp32_affine`、`GatedResidualModule`                                                                                                                                                                     | 保留 hyper-connection 残差流和 HF 混合顺序   |
| PLE    | HF `Qwen4ExpTextPLELayer` + 本地 `_SequenceHistory`                                                                                                                                                          | 保留哈希、卷积、EOS 屏蔽和 padding mask 语义    |
| 视觉输入   | 公共 vision_attention / RoPE、HF merger + 本地 `Qwen4ExpVisionPatchProjection`                                                                                                                                       | 视觉 patch 使用等价线性整块投影，保留五维卷积参数       |
| 位置编码   | HF `Qwen4ExpTextRotaryEmbedding` / `Qwen4ExpVisionRotaryEmbedding`                                                                                                                                         | 非持久 RoPE buffer 在 meta 物化后重建       |
| MTP    | [components/mtp.py](components/mtp.py)                                                                                                                                                                     | 单层草稿预测，共享词嵌入和输出头                   |
| 权重转换   | [components/checkpoint.py](components/checkpoint.py)                                                                                                                                                       | GDN QKV/卷积行排列、专家/PLE 分片和 HF 格式往返   |

### 配置与权重契约

两份多模态配方均通过 `model.config.pretrained_model_name_or_path` 读取本地配置。

- 对照实现为 Transformers 5.24.1 的 `transformers.models.qwen4_exp`；该版本超出仓库默认的
  Transformers 版本范围，建议使用独立环境。模型接口和权重往返也在仓库支持的 Transformers 5.19.0
  上验证过。仅在实际加载模型时导入对应的 Transformers 模块。
- 训练使用完整序列，关闭 KV cache；传入非空缓存或显式开启 `use_cache` 会报错。
- `qwen4_exp_text` 对应 `Qwen4ExpForCausalLM`，`qwen4_exp` 对应 `Qwen4ExpForConditionalGeneration`。
  两个入口都在本目录加载 `Qwen4ExpTextModel`，纯文本模型只构建文本解码器和语言模型输出头。
- HF 检查点按 Q、K、V 分段，训练参数按 K 头分组；`from_pretrained`、HyperParallel 加载器及
  `save_pretrained` 使用模型实例声明的双向转换，直接调用 Torch `state_dict()` 得到的是训练布局，
  手工导入 HF 字典时须先调用 `convert_gdn_state`。
- GDN 构造顺序会影响相同随机种子下的初始权重，跨版本比较应加载同一份权重。

### A2 融合算子

两个多模态配方通过 `ops.gated_residual: auto` 按设备选择门控残差，通过 `ops.gdn` 和 `ops.causal_conv1d` 选择 AscendC。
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
的 Python 环境。请根据本机设备和 CANN 版本安装匹配的 PyTorch、torch\_npu、torchvision 以及
仓库要求的 Transformers；使用 `python -m pip install --no-deps -e .` 指向本工作树，避免默认
依赖约束把本地验证所需的 Transformers 版本降级。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)

### 模型来源

当前模型目录通过本地 `model.config.pretrained_model_name_or_path` 读取配置并随机初始化权重，适合从头训练；模型类也支持按
HF 格式保存和重载。`MODEL_DIR` 需包含 `config.json`、processor、分词器和聊天模板：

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
  --model.config.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.data_path="$QWEN4_EXP_DATA"
```

调整 CP/EP/FSDP 时同步覆盖 `--accelerator.cp_size`、`--accelerator.ep_size`、
`--fsdp_config.dp_shard_size`、`--fsdp_config.edp_shard_size`。

### 图片编码器并行

[四卡视觉并行配方](recipe/train_encoder_parallel.yaml) 使用 TP1、PP1、CP2、EP2、FSDP4 和单样本微批。
沿用上方直接使用 YAML 的训练命令，将配置路径改成该文件，并设置本地模型和数据路径。
[默认训练配方](recipe/qwen4_exp.yaml) 保持原来的图片和视频处理方式。开启视觉并行后支持纯文本和图片，
暂不支持视频、序列并行、loss 并行和通信重叠。全局序列长度必须能被 CP 度数整除。

[批处理适配器](components/batch.py) 用局部 `input_ids` 规划各 CP rank 的序列区间，另存全局
`vlm_global_input_ids` 供[视觉适配器](components/encoder_parallel.py) 解析跨分片的图片占位符。
进入模型前恢复全局 `input_ids` 并移除临时字段。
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

单卡使用 `--single`。当前精度验证尚未覆盖多卡断点续训，正式使用前请先用小模型确认保存和恢复路径。

### Codegen

本目录不包含 `generated/` 生成物，模型训练不依赖 Codegen。若需要查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行：

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --output ./outputs/qwen4_exp/codegen
```

输出仅用于查看，不要提交到仓库。

## 5. 回归测试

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

## 6. 限制与后续计划

- 训练要求 PP=1。TP 可分别开启 `sequence_parallel` 和 `loss_parallel`。SP 在图文融合后沿序列切分，
  先按 CP 再按 TP 分配，序列长度须能被 CP × TP 整除。Loss Parallel 在各 TP 卡的局部词表上计算交叉熵。
  缩卡验证使用 `mtp_loss_weight=0.0`，覆盖两种开关各自启用的场景。
- GDN 的 K、V 头数须能被 TP × CP 整除，EP=1 时共享专家中间维须能被 TP 整除，输入长度须能被 CP 整除。
- QSA 和 PLE 通过可微 AllGather 恢复完整上下文，输入越长显存和通信开销越高；四卡拓扑适合小尺寸
  验证，完整权重所需容量要按实际设备单独评估。
- 训练使用完整未拼接序列，不支持拼接独立文档，也不支持 KV cache；MTP 仅支持 1 个草稿层且共享
  词嵌入和输出头。
- 未验证项：完整预训练权重加载与训练、多卡断点续训、两次同配置确定性复跑、稳态性能和显存。

遇到启动问题时，先检查可见卡数、模型目录和 processor 文件、数据 JSONL、序列长度与 CP 度数的
整除关系。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
