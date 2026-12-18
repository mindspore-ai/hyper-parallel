# Kimi K3 训练指南

Kimi K3 的纯文本和图文对话共用 [VLM Trainer 入口](../../../scripts/train_vl.py)。
首次运行可先用[单卡示例](#单卡)完成一步训练，再用同一份数据切换到[单机 8 卡](#单机-8-卡)。

| [启动选项](recipe/run.sh) | 模型配置 | 设备数 | 全局批量 | 序列长度上限 |
| --- | --- | ---: | ---: | ---: |
| `--single` | [裁剪版 1.116B](recipe/kimi_k3_crop.yaml) | 1 | 1 | 512 |
| `--distributed` | [裁剪版 1.116B](recipe/kimi_k3_crop.yaml) | 8 | 8 | 512 |
| `--full` | [全量版 2.78T](recipe/kimi_k3.yaml) | 1,024（示例） | 128 | 2048 |

两份 YAML 默认训练 10 步，微批量均为 1。[load_model](modeling_kimi_k3.py) 从 Hugging Face 读取
`moonshotai/Kimi-K3` 的配置，再应用 `model.config_overrides`。**默认从随机权重开始训练。**
`load_base_model: false` 跳过预训练权重下载，`quantization_config: null` 清除发布版的 MXFP4 量化配置。

## 1. 目录结构

```text
hyper_parallel/models/kimi_k3/
├── README.md                        # 训练指南
├── __init__.py                      # 模型注册查询入口
├── kimi_k3_spec.py                   # 模型注册、权重导出和 FSDP 预取分组
├── modeling_kimi_k3.py               # 组装视觉塔、投影层、语言模型和输出头
├── omni_transform.py                 # 展开图像占位符并生成监督标签
├── packed_runtime.py                 # 处理文档边界、标签对齐和 CP 输入
├── pipeline.py                       # 划分流水线阶段
├── components/
│   ├── latent_moe.py                 # 路由专家、共享专家和潜空间投影
│   ├── quantile_balancing.py         # 路由统计与专家偏置更新
│   ├── vision.py                     # 时序视觉塔
│   └── spatial_patch_projection.py    # 将视觉特征映射到语言模型的隐藏维度
└── recipe/
    ├── kimi_k3.yaml                  # 沿用官方网络尺寸
    ├── kimi_k3_crop.yaml             # 覆盖语言模型、MoE 和视觉塔尺寸
    └── run.sh                        # 单卡、八卡和多机启动脚本
```

## 2. 原始模型与高性能实现

[官方 Kimi K3 源码](https://huggingface.co/moonshotai/Kimi-K3/tree/c7945ea0e737dcaddd22c68ddb7639b1407c081c)中，
`modeling_kimi_k3.py` 负责多模态输入和视觉塔，`modeling_kimi_linear.py` 定义语言模型。
[本地实现](modeling_kimi_k3.py)由 `KimiK3ForConditionalGeneration` 组装网络，
`KimiDecoderLayer` 根据层号选择注意力和前馈模块。Trainer 根据并行配置选择模型族实现并切分参数。

| 模块 | 模型族 | 作用 |
| --- | --- | --- |
| 混合注意力 | [KimiDeltaAttention](../../components/modules/attention/kimi_delta_attention/kimi_delta_attention.py)、[GatedMultiLatentAttention](../../components/modules/attention/gated_multi_latent_attention/README.md) | KDA 使用短卷积和递推状态。Gated MLA 使用 NoPE 和输出门控 |
| 前馈网络 | `MLP`、[KimiLatentMoE](components/latent_moe.py)、[GroupedExperts](../../components/modules/moe/grouped_experts/README.md) | 第 1 层用 SiTU MLP，其余层将路由专家分支投影到低维空间，再与共享专家输出相加 |
| 归一化与残差 | [RMSNorm](../../components/modules/common/rms_norm.py)、[AttentionResidual](../../components/modules/common/attention_residual.py) | 解码器和路由专家使用配置中的 `rms_norm_eps`，MLA 的 Q 和 KV 投影固定使用 `1e-6`。AttnRes 每 12 层划分一个块 |
| 视觉输入 | [TemporalVisionTransformer](components/vision.py)、[SpatialPatchProjection](components/spatial_patch_projection.py) | 视觉塔沿时间维池化并按 2 × 2 空间分组，投影层将每组特征映射到语言模型宽度 |

### 全量与裁剪配置

[全量版](recipe/kimi_k3.yaml)沿用官方网络尺寸。[裁剪版](recipe/kimi_k3_crop.yaml)将尺寸覆盖项集中在
`model.config_overrides` 下。调整模型规模时，修改以下字段即可。

- `text_config` 控制 Decoder 层数、隐藏维度、MLA 低秩维度和 MoE 专家配置。
- `text_config.linear_attn_config` 指定 KDA 和 Gated MLA 的层号，从 1 开始。裁剪版在第 4、8、12、13 层使用
  Gated MLA，其余层使用 KDA。Transformers 会整体替换这个字典，因此 YAML 也保留了每头维度、卷积核大小和门控参数。
- `vision_config` 控制视觉塔和投影层。修改隐藏维度时，保持 `text_hidden_size` 与 `text_config.hidden_size` 一致，
  `mm_hidden_size` 与 `vt_hidden_size` 一致。

两份配置都保留 163,840 个词表项、两个共享专家和 12 层的 AttnRes 块大小。裁剪版保留第 13 层，以覆盖首次跨块残差计算。
注意力分支、前馈分支和 Decoder 输出都使用公共 `AttentionResidual`。从头训练时，投影权重初始化为 0，
归一化权重初始化为 1。加载检查点时，三个位置都保留检查点中的权重。

| 配置项 | [全量版](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/config.json) | 裁剪版 |
| --- | ---: | ---: |
| Decoder 层数 | 93 | 13 |
| KDA / Gated MLA 层数 | 69 / 24 | 9 / 4 |
| 隐藏维度 / 注意力头数 | 7168 / 96 | 896 / 12 |
| MLA 的 Q / KV 低秩维度 | 1536 / 512 | 192 / 64 |
| 稠密 MLP 中间维度 | 33792 | 4224 |
| 路由专家总数 / 每个 token 选择数 | 896 / 16 | 112 / 8 |
| MoE 潜空间维度 / 专家中间维度 | 3584 / 3072 | 448 / 384 |
| 视觉塔层数 / 隐藏维度 | 27 / 1024 | 3 / 128 |
| 投影层输入 / 输出维度 | 4096 / 7168 | 512 / 896 |

## 3. 准备环境和数据

### 环境

从仓库根目录运行下列命令。先用 `npu-smi info` 确认可用设备，激活 CANN 和安装了 HyperParallel 的 Python 环境。
两份 YAML 都通过 `ops.kda` 和 `ops.causal_conv1d` 分别配置 KDA 递推和短卷积，默认使用 Ascend C。
请安装与设备和 CANN 版本匹配的 FLA-NPU。K3 分词器还依赖 `tiktoken`。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)
- [安装 FLA-NPU](../../components/functional/README.md#ascend-c--fla-npu)

### 模型来源

默认从 Hugging Face 获取固定版本的模型配置、分词器、处理器和所需 Python 源码。首次使用需要能访问 Hugging Face Hub。
两份 YAML 均启用 `trust_remote_code`，请只使用可信的模型版本。模型和处理器的 `revision` 应保持一致。

如需离线运行，可先下载配置、词表和处理器文件，将 `K3_SOURCE` 指向本地目录。
[run.sh](recipe/run.sh) 会同时覆盖模型和处理器的 `pretrained_model_name_or_path`。取消设置 `K3_SOURCE` 即可恢复使用 Hub。

```bash
export K3_SOURCE="$PWD/Kimi-K3"
hf download moonshotai/Kimi-K3 \
  --revision c7945ea0e737dcaddd22c68ddb7639b1407c081c \
  --include '*.py' --include '*.json' --include 'tiktoken.model' \
  --local-dir "$K3_SOURCE"
```

### 训练数据

`run.sh` 默认读取 `./data/kimi_k3/train.jsonl`。使用其他文件时，在启动前执行 `export K3_DATA=/path/to/train.jsonl`。
每行 JSON 包含一段 `messages` 对话。纯文本和图文样本可以写入同一文件。
图像路径可以是绝对路径，也可以相对于 JSONL 文件所在目录。下例第一行需要该目录下的 `images/cat.jpg`。

```jsonl
{"messages":[{"role":"user","content":[{"type":"image","image":"images/cat.jpg"},{"type":"text","text":"图里是什么动物？"}]},{"role":"assistant","content":"一只猫。"}]}
{"messages":[{"role":"user","content":"一周有几天？"},{"role":"assistant","content":"七天。"}]}
```

[KimiK3OmniTransform](omni_transform.py)要求最后一条消息来自 `assistant`。SFT 只监督最后一轮回答，
图像和提示词不计入损失。[OmniPackingLoader](../../data/batching/build_dataloader.py)将多个样本打包，
[KimiK3PackedRuntime](packed_runtime.py)保留文档边界，防止上一条样本预测下一条样本的首个 token。
图像展开后的整条对话必须放入 `dataset.data_config.max_seq_len`。裁剪版默认 512，全量版默认 2048。

## 4. 快速开始

### 单卡

没有现成数据时，可在临时目录写入一条纯文本对话，运行一步检查训练流程。该命令只为本次启动指定数据文件。

```bash
sample_dir=$(mktemp -d)
cat > "$sample_dir/train.jsonl" <<'JSONL'
{"messages":[{"role":"user","content":"一周有几天？"},{"role":"assistant","content":"七天。"}]}
JSONL
K3_DATA="$sample_dir/train.jsonl" bash hyper_parallel/models/kimi_k3/recipe/run.sh --single --training.max_steps=1
```

准备好[训练数据](#训练数据)后，使用裁剪版默认配置运行 10 步。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --single
```

图像展开后如需更长的序列，可在命令末尾添加 `--dataset.data_config.max_seq_len=1024`。

### 直接使用 YAML

以下命令将裁剪版 YAML 直接传给 [scripts/train_vl.py](../../../scripts/train_vl.py)，使用 Hub 上的模型配置和本地训练数据。

```bash
export HCCL_DETERMINISTIC=true OMP_NUM_THREADS=1
torchrun --standalone --nproc-per-node=1 scripts/train_vl.py \
  hyper_parallel/models/kimi_k3/recipe/kimi_k3_crop.yaml \
  --dataset.data_path="${K3_DATA:-./data/kimi_k3/train.jsonl}"
```

直接使用 `torchrun` 加载本地模型目录时，在命令末尾同时添加
`--model.pretrained_model_name_or_path="$K3_SOURCE"` 和
`--dataset.model_assets.pretrained_model_name_or_path="$K3_SOURCE"`。

### 单机 8 卡

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed
```

八卡和单卡共用 [kimi_k3_crop.yaml](recipe/kimi_k3_crop.yaml)。[run.sh](recipe/run.sh) 在启动时覆盖并行参数，
开启 TP=2、SP、Ulysses CP=2、EP=4 和 MoonEP。稠密参数按 4 卡分片，专家参数按 2 卡分片。
添加 `--model.config_overrides.text_config.moonep=false` 可切换到常规 all-to-all。

视觉塔和投影层在 TP、CP 上保留完整输入。首个流水线阶段按图像的全局位置，将对应特征写入本地 CP 和 SP
片段。纯文本批次跳过视觉分支。[QB](components/quantile_balancing.py) 在统计路由时排除 padding，
Trainer 在每次优化器更新后同步统计并更新专家偏置。

### 全量多机

[kimi_k3.yaml](recipe/kimi_k3.yaml) 给出 128 台、每台 8 卡的拓扑示例。
TP=4、CP=2、PP=4、DP=32，合计 1,024 卡。EP=64 复用每个流水线阶段内的设备。
稠密参数按 64 卡分片，专家参数按 4 卡分片。全局批量为 128，每个数据并行副本执行 4 个微批次。
[流水线](pipeline.py)采用 1F1B，在第 24、48、72 层之后切分，同时传递残差和 AttnRes 历史。

先按集群的可用显存和互联条件评估训练规模。这套全量拓扑仅完成离线构图与分片规划，尚未做多机训练验证。
在每台机器上设置相同的 `MASTER_ADDR`、`MASTER_PORT` 和可访问的模型、数据路径。
`NODE_RANK` 由各节点分别设置为 0 到 127。以下示例在第 0 个节点执行。

```bash
export NNODES=128 NPROC_PER_NODE=8 NODE_RANK=0
export MASTER_ADDR=10.0.0.1 MASTER_PORT=29500  # 替换为第 0 个节点的可达地址和空闲端口
bash hyper_parallel/models/kimi_k3/recipe/run.sh --full
```

### 保存和恢复检查点

两份 YAML 默认关闭检查点保存。以下示例使用相同的八卡配置和训练数据，在第 5 步保存 Trainer 分布式检查点，
再从该检查点恢复到第 10 步。`training.max_steps` 表示目标总步数。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed \
  --checkpoint.save_ckpt=true --training.max_steps=5

bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed \
  --checkpoint.restore_from=./outputs/kimi_k3/crop_8p/global_step_5 \
  --checkpoint.save_ckpt=true --training.max_steps=10
```

单卡使用 `--single`，检查点目录为 `./outputs/kimi_k3/crop`。训练时每 5 步保存一次。
恢复时默认读取模型、优化器、训练步数和数据加载器状态。

### Codegen

只检查网络结构和分片计划时，使用单进程在 meta 设备上构图，无需训练数据或预训练权重。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/kimi_k3/recipe/kimi_k3_crop.yaml \
  --output ./outputs/kimi_k3/codegen
```

将配置文件名换成 `kimi_k3.yaml` 即可生成全量网络。使用本地配置时，在命令末尾添加
`--model.pretrained_model_name_or_path="$K3_SOURCE"`。输出目录包含模型源码和 `.diff` 文件。[Codegen 指南](../../../docs/guide/codegen.zh.md)

## 5. 限制与后续计划

- 修改并行度时，注意力头数须能被 TP × CP 整除，路由专家数须能被 EP 整除。序列长度上限也须能被 TP × CP 整除。
- PP 训练使用 Trainer 分布式检查点，暂不支持从各流水线阶段直接导出完整 Hugging Face 权重。
- [K3 流水线适配](pipeline.py)支持连续分层，暂不支持 MPipe 预处理副本。

遇到启动问题时，先检查可见卡数、Hub 连接或本地处理器和词表、图像路径以及展开后的序列长度。
常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
