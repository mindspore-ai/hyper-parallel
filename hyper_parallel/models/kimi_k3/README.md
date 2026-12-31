# Kimi K3 训练指南

Kimi K3 的纯文本和图文对话共用 [VLM Trainer 入口](../../../scripts/train_vl.py)。
首次运行可先用[单卡示例](#单卡)完成一步训练，再用同一份数据切换到[单机 8 卡](#单机-8-卡)。

| [启动选项](recipe/run.sh) | 模型配置 | 全局批量 | 序列长度上限 |
| --- | --- | ---: | ---: |
| `--single` | [裁剪版 1.116B](recipe/kimi_k3_crop.yaml) | 1 | 4096 |
| `--distributed` | [裁剪版 1.116B](recipe/kimi_k3_crop.yaml) | 8 | 4096 |
| `--full` | [全量版 2.78T](recipe/kimi_k3.yaml) | 128 | 4096 |

两份 YAML 默认训练 10 步，微批量均为 1。[load_model](modeling_kimi_k3.py) 从 Hugging Face 读取
`moonshotai/Kimi-K3` 的配置，再应用 `model.config_overrides`。**默认从随机权重开始训练。**
`load_base_model: false` 跳过预训练权重下载，`quantization_config: null` 清除发布版的 MXFP4 量化配置。

## 1. 目录结构

```text
hyper_parallel/models/kimi_k3/
├── README.md                        # 训练指南
├── __init__.py                      # 模型注册查询入口
├── kimi_k3_spec.py                   # 模型注册、权重导出和 FSDP 计划
├── modeling_kimi_k3.py               # 组装视觉塔、投影层、语言模型和输出头
├── pipeline.py                       # PP 分段、虚拟流水线与 MPipe 视觉前处理
├── data/
│   ├── __init__.py
│   ├── batch.py                      # 整理图文样本，在 CP 切分前对齐标签和掩码
│   ├── omni_transform.py             # 展开图像占位符并构造单条对话的监督标签
│   └── packed_runtime.py             # 构造 Dense 和 Packed 输入，处理文档边界和图像索引
├── components/
│   ├── __init__.py
│   ├── headwise_muon.py              # 按模型维度为 Muon 划分注意力头和专家矩阵
│   ├── latent_moe.py                 # 路由专家、共享专家和潜空间投影
│   ├── mtp.py                        # 单层多 token 预测、文档内移位、跨分片交换与辅助损失
│   ├── quantile_balancing.py         # 路由统计与专家偏置更新
│   ├── vision.py                     # 时序视觉塔
│   ├── vision_attention.py           # 视觉注意力和 Ulysses 序列交换
│   ├── encoder_parallel.py           # 视觉分片输入和时空池化
│   └── spatial_patch_projection.py    # 将视觉特征映射到语言模型的隐藏维度
└── recipe/
    ├── kimi_k3.yaml                  # 沿用官方网络尺寸
    ├── kimi_k3_crop.yaml             # 覆盖语言模型、MoE 和视觉塔尺寸
    └── run.sh                        # 单卡、八卡和多机启动脚本
```

## 2. 原始模型与高性能实现

[官方 Kimi K3 源码](https://huggingface.co/moonshotai/Kimi-K3/tree/main)中，
`modeling_kimi_k3.py` 负责多模态输入和视觉塔，`modeling_kimi_linear.py` 定义语言模型。
[HyperParallel 实现](modeling_kimi_k3.py)由 `KimiK3ForConditionalGeneration` 组装网络，
`KimiDecoderLayer` 根据层号选择注意力和前馈模块。Trainer 根据并行配置选择模型族实现并切分参数。

| 模块 | 模型族 | 作用 |
| --- | --- | --- |
| 混合注意力 | [KimiDeltaAttention](../../components/modules/attention/kimi_delta_attention/kimi_delta_attention.py)、[GatedMultiLatentAttention](../../components/modules/attention/gated_multi_latent_attention/README.md) | KDA 使用短卷积和递推状态。Gated MLA 使用 NoPE 和输出门控 |
| 前馈网络 | `MLP`、[KimiLatentMoE](components/latent_moe.py)、[GroupedExperts](../../components/modules/moe/grouped_experts/README.md) | 第 1 层用 SiTU MLP，其余层将路由专家分支投影到低维空间，再与共享专家输出相加 |
| 归一化与残差 | [RMSNorm](../../components/modules/common/rms_norm.py)、[AttentionResidual](../../components/modules/common/attention_residual.py) | 解码器和路由专家使用 `rms_norm_eps`，MLA 的 Q 和 KV 低秩投影使用 `1e-6`。AttnRes 块长由 `attn_res_block_size` 控制 |
| 视觉输入 | [TemporalVisionTransformer](components/vision.py)、[SpatialPatchProjection](components/spatial_patch_projection.py) | 视觉塔沿时间维池化并按 2 × 2 空间分组，投影层将每组特征映射到语言模型宽度 |
| 多 token 预测 | [MTPLayer](../../components/modules/common/mtp.py) | 融合主干隐藏状态与下一位置的输入特征，通过共享输出头预测下下个 token |

### 全量与裁剪配置

[全量版](recipe/kimi_k3.yaml)沿用官方网络尺寸。[裁剪版](recipe/kimi_k3_crop.yaml)将尺寸覆盖项集中在
`model.config_overrides` 下。调整模型规模时，修改以下字段即可。

- `text_config` 控制 Decoder 层数、隐藏维度、MLA 低秩维度和 MoE 专家配置。
- K3 默认按 HF 的顺序在 FC2 输出上乘路由权重。如需复现 Megatron 的顺序，将 `model.config_overrides.text_config.routing_weight_mode` 设为 `before_fc2`。两者在低精度下的舍入位置不同。
- `text_config.linear_attn_config` 指定 KDA 和 Gated MLA 的层号，从 1 开始。裁剪版在第 4、8、12、13 层使用
  Gated MLA，其余层使用 KDA。Transformers 会整体替换这个字典，因此 YAML 也保留了每头维度、卷积核大小和门控参数。
- `vision_config` 控制视觉塔和投影层。修改隐藏维度时，保持 `text_hidden_size` 与 `text_config.hidden_size` 一致，
  `mm_hidden_size` 与 `vt_hidden_size` 一致。

两份配置都保留 163,840 个词表项和两个共享专家。全量版沿用发布配置的 AttnRes 块长 12。
裁剪版设为 5，13 层按 **5 + 5 + 3** 分块，在第 6、11 层进入新块，保留最后一个不满 5 层的块。
已有断点续训时应保持原分块方式。即使参数形状相同，改变块长也会改变残差历史。
注意力分支、前馈分支和 Decoder 输出都使用公共 `AttentionResidual`。从头训练时，投影权重初始化为 0，
归一化权重初始化为 1。加载检查点时，三个位置都保留检查点中的权重。

| 配置项 | [全量版](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) | 裁剪版 |
| --- | ---: | ---: |
| Decoder 层数 | 93 | 13 |
| AttnRes 块长 | 12 | 5 |
| KDA / Gated MLA 层数 | 69 / 24 | 9 / 4 |
| 隐藏维度 / 注意力头数 | 7168 / 96 | 896 / 12 |
| MLA 的 Q / KV 低秩维度 | 1536 / 512 | 192 / 64 |
| 稠密 MLP 中间维度 | 33792 | 4224 |
| 路由专家总数 / 每个 token 选择数 | 896 / 16 | 112 / 8 |
| MoE 潜空间维度 / 专家中间维度 | 3584 / 3072 | 448 / 384 |
| 视觉塔层数 / 隐藏维度 | 27 / 1024 | 3 / 128 |
| 投影层输入 / 输出维度 | 4096 / 7168 | 512 / 896 |

### 从头初始化与复现

[K3 适配器](kimi_k3_spec.py)为 HP 原生模型启用[参数初始化计划](../initialization.py)。
框架先收集最终参数名和规则，在流水线切分、分片和存储分配完成后，只初始化本阶段持有的参数。
KDA 与 Gated MLA 的本地和 CP 实现共用规则，MTP 复用主干组件。

| 参数 | 从头训练时采用的规则 |
| --- | --- |
| Embedding、所有 Linear，含视觉塔的 Linear、投影层和 MTP 融合层 | 零均值正态，标准差为 `text_config.initializer_range`，bias 和词表 padding 行置零 |
| 视觉 patch 卷积、可学习空间位置 | 卷积权重用视觉配置的标准差，默认 0.02，bias 置零。空间位置用标准正态 |
| KDA | `A_log = log(U(1, 16))`，`dt_bias = 0`，输出归一化权重为 1，短卷积沿用 fan-in 均匀分布 |
| 路由专家 | 记文本标准差为 σ，主干总层数为 L。`gate_up_proj` 用 σ，`down_proj` 用 σ / √(2L) |
| 路由器 | 权重沿用 fan-in 均匀分布，校正偏置为 0 |

旧流程会先随机初始化部分组件，再由模型对同一投影重新抽样。省去重复抽样会改变后续随机数的位置。
需要逐元素复现实验时，请使用同一份完整初始权重。只有随机种子相同，无法保证迁移前后的张量相同。
从 HF 主干启动 MTP 或恢复联合训练，请遵循下文的检查点加载方式。
如果自行调用 `load_pretrained_weights(..., strict=False)` 导入同布局的部分权重，
请用 `missing_actions` 逐项指定缺失参数的处理方式。`preserve` 保留已有有效值，
`initialize` 只对该参数执行初始化规则。分片 DTensor 缺项目前仅支持保留有效值。

### 单层多 token 预测（MTP）

两份配置默认关闭 MTP。将 `model.config_overrides.text_config.num_nextn_predict_layers` 从 `0` 改为 `1` 即可开启。
例如，在[准备好数据](#训练数据)后执行以下命令。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --single \
  --model.config_overrides.text_config.num_nextn_predict_layers=1 \
  --model.config_overrides.text_config.mtp_loss_scaling_factor=0.3
```

[预测层](components/mtp.py)复用公共 [MTPLayer](../../components/modules/common/mtp.py)，将输出 AttnRes 之后、
最终归一化之前的隐藏状态与文档内下一个位置的文本或图像特征融合。预测层使用独立的 Gated MLA、普通残差和
Latent MoE，与主干共享输出头。裁剪版启用后约为 1.182B。无标签时跳过辅助预测，返回的 logits 始终来自主干。

主干预测下一 token，辅助分支预测下下个 token。两个交叉熵分别求和，辅助项乘以正数系数（默认 0.3），
相加后统一除以整步主任务有效 token 数。打包时不跨文档移位，CP 和 SP 交换相邻分片的边界特征。
PP 将融合后的输入特征随主干激活传给末段，末段负责移位和辅助预测。

`text_config.mtp_loss_chunk_size` 默认按 512 个 token 分块计算辅助交叉熵。长序列只重算各块的输出投影与损失，
无需保留整段辅助 logits。分块可能改变矩阵乘法的舍入顺序。做单卡精度对照时，可在显存允许的范围内将该值设为
微批量乘以序列长度，使辅助投影与完整词表参考路径使用相同的输入形状。

预测块位于主干层列表之外。裁剪版若要同时重算全部 13 层和预测块，可将 YAML 的 `activation_checkpoint` 替换为

```yaml
activation_checkpoint:
  mode: hybrid
  full:
    recompute_layer: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
  selective:
    recompute: [language_model.mtp.mtp_block]
```

### 切换优化器

裁剪版和全量版默认都使用 [Per-Head Muon](components/headwise_muon.py)。
在这两份 YAML 文件中，保留 `fp32_main_params` 和 `adamw_config`，只需替换 `optimizer._target_`。
Trainer 的命令行参数不支持覆盖 `_target_`。

| 优化器 | YAML 中的 `optimizer._target_` |
| --- | --- |
| Per-Head Muon | `hyper_parallel.models.kimi_k3.components.headwise_muon.build_per_head_muon` |
| AdamW | `hyper_parallel.components.optim.AdamW` |

K3 从实际模型配置读取头宽和低秩维度，为[公共 Muon](../../core/optimizer/muon.py)提供
`reshape_fn`。KDA 的 Q/K/V、MLA 的 Q 和交错存放的 K/V、视觉塔的融合 QKV 分别按头执行
Newton–Schulz 正交化。MLA 共享的 Q 和 KV 低秩投影按投影边界拆分。路由专家的 Gate 和 Up 各自更新。
Embedding、词表输出头、KDA 短卷积、AttnRes 投影和一维参数走 AdamW。

默认 Muon 沿用 `adamw_config` 的学习率和权重衰减，使用 `legacy`、5 次迭代、动量 0.95、
Nesterov 和 RMS 匹配系数 0.2。如需覆盖 Muon 参数，可在 `optimizer` 内添加 `muon_config`。
切回 AdamW 时一并移除额外的 `muon_config`。两种优化器的状态结构不同，完整续训需使用相同优化器的断点。

### 纯文本训练

`model.config_overrides.k3_vision_enabled` 默认为 `true`。设为 `false` 时，模型仅构建语言部分，
不保存视觉塔和投影层的权重，也不为它们创建优化器状态。请移除视觉冻结配置，使用纯文本输入，
并关闭 Encoder Parallel 和 MPipe。严格续训时保持该开关与保存时一致。

### 视觉注意力

各配方均用 `model.config_overrides.vision_config.attn_implementation` 选择[视觉塔](components/vision.py)
所有层的注意力实现，默认值为 `sdpa`。单独修改顶层 `model.attn_implementation` 不会切换视觉塔。

- `sdpa` 按图像或视频片段调用公共 `vision_attention`，再按原顺序拼接输出。
  [OpSelect](../../../docs/guide/op_select.zh.md) 自动选择后端。显式设置 `ops.attention` 会同时影响视觉和语言注意力算子。
- `eager` 沿用原精度对照路径，将所有 patch 放在一起计算，用块对角掩码隔离不同片段。

视觉塔的 `norm_type=rmsnorm` 使用 `torch.nn.RMSNorm`，与 MoonViT 一样沿用 PyTorch 的默认
epsilon 和反向计算路径。投影层仍使用 `projector_ln_eps`。
两种注意力都允许同一片段内的所有 patch 双向交互。复现早期实验时可切回 `eager`。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --single \
  --model.config_overrides.vision_config.attn_implementation=eager
```

单独构建视觉塔时，显式传入的 `TemporalVisionTransformer(config=config, attention_backend="sdpa")`
会覆盖视觉配置中的选择。

### FSDP 包装与预取

K3 在 [模型注册](kimi_k3_spec.py)中使用公共 [transformer_fsdp_plan](../fsdp_plan.py)。
框架根据当前流水线阶段的实际模块生成计划。稀疏层依次包装注意力、路由器、路由专家和共享专家。
视觉分支独立预取，纯文本训练不会从解码器预取视觉塔或投影层。默认对视觉 patch 嵌入和视觉块启用
FSDP 通信融合。流水线并行暂不支持通信融合，K3 在分段后保留预取并关闭计划中的融合。前向与反向预取深度由
`fsdp_config.forward_prefetch_depth` 和 `fsdp_config.backward_prefetch_depth` 控制，默认均为 1。

### 解码器上下文并行

`accelerator.cp_size` 设置总并行度。两份配方在 `model.config_overrides.text_config` 下分别配置
`kda_cp` 和 `mla_cp`，默认均为纯 Ulysses。CP1 使用本地实现。下例在 TP1、CP2 上使用 KDA State CP
和 Gated MLA 的 latent KV AllGather。启用 MTP 时，预测层沿用 `mla_cp`。

```yaml
accelerator:
  tp_size: 1
  cp_size: 2
model:
  config_overrides:
    text_config:
      kda_cp:
        ulysses_degree: 1
        state_backend: ascendc
        state_cp_method: p2p
      mla_cp:
        strategy: latent_kv_head
        ulysses_degree: 1
        kv_exchange: all_gather
        overlap: true
```

两类注意力各自的 `ulysses_degree` 须整除 CP，剩余并行度分别用于 KDA 状态传递和 MLA 的 KV 交换。

- **KDA**　省略整个配置块、留空或设 `ulysses_degree: null` 时，先交换再卷积。非空配置未写该字段时默认为 1。
  显式指定并行度时先卷积再交换。State CP 使用 `ascendc` 或 `triton`，与本地算子 `ops.kda` 独立。
  通信方式可选 `p2p`、`allgather`、`alltoallv`、`recursive_doubling`、`grouped_allgather_p2p`。
- **[Gated MLA](../../components/modules/attention/gated_multi_latent_attention/README.md)**　`strategy` 可选
  `expanded_ulysses`（默认）或 `latent_kv_head`，`overlap` 控制通信计算重叠。省略 `ulysses_degree`
  或设为 `null` 时取 CP。小于 CP 时要求 TP1，`kv_exchange` 可选 `all_gather` 或 `all_to_all_v`。

### 视觉并行

裁剪配方默认关闭视觉并行。设为 `accelerator.encoder_parallel.enabled: true` 后，[框架](../../distributed/encoder_parallel/runtime.py)
在每个外层 DP 副本内复用解码器的 CP 和 TP 进程组。视觉数据并行度由框架根据 `encoder_cp_size` 推导，
YAML 不接受单独的 `encoder_dp_size` 字段。

```text
encoder_dp_size = (cp_size * tp_size) // encoder_cp_size
```

例如，`--distributed` 将解码器设为 CP=2、TP=2。在裁剪版 YAML 中修改以下字段，
保留 `accelerator` 中的其他配置，即可得到 Encoder DP=2、Encoder CP=2。
将 `encoder_cp_size` 改为 1 则得到 Encoder DP=4。

```yaml
accelerator:
  encoder_parallel:
    enabled: true
    encoder_cp_size: 2
    projector_mode: leader
```

`encoder_cp_size` 必须同时整除 `cp_size × tp_size` 和视觉 Q/K/V 头数。裁剪模型有两个视觉头，支持 1 或 2。
Encoder DP 将不同图像或视频片段分配给各组，Encoder CP 在组内切分同一片段的 patch，
用 [Ulysses](components/vision_attention.py) 交换序列与注意力头。只有一张图片时，部分组可能仅执行占位计算。

[视觉适配器](components/encoder_parallel.py)在各组的首个进程还原片段，做时间平均、空间合并和投影，
再按解码器各分片的 token 区间回填特征。
`wqkv` 和 `wo` 仍属于原视觉 block，单卡与并行模式共用权重键。
当前请使用 `leader`、`balance_cost: attention`、`overlap: false`，关闭编译、布局验证和视觉重计算。
普通 PP 和 VPP 仅在首个物理段内执行视觉并行。MPipe 按微批分配视觉计算，开启视觉并行时，
由负责该微批的物理段切分图片，按解码器的本地序列区间将投影特征送到首段融合。PP 不计入 Encoder DP 或 Encoder CP。

## 3. 准备环境和数据

### 环境

安装 HyperParallel 和分词器依赖 `tiktoken`，从仓库根目录运行下列命令。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)
- [安装线性注意力算子依赖](../../components/functional/README.md#ascend-c--fla-npu)

### 模型来源

默认从 Hugging Face 获取固定版本的模型配置、分词器、处理器和所需 Python 源码。首次使用需要能访问 Hugging Face Hub。
两份 YAML 均启用 `trust_remote_code`，请只使用可信的模型版本。模型和处理器的 `revision` 应保持一致。

离线运行时，按 YAML 中的 `revision` 下载上述文件，将 `K3_SOURCE` 指向下载目录。
[run.sh](recipe/run.sh) 会同时设置模型和处理器的 `pretrained_model_name_or_path`。

### 训练数据

两份 YAML 的 `dataset.data_path` 默认指向仓库根目录下的 `data/kimi_k3/train.jsonl`。
**训练数据由使用者准备。** 仓库不附带该目录，下载模型时也不会生成训练数据。
已有 JSONL 文件时，将环境变量 `K3_DATA` 指向该文件，`run.sh` 会覆盖默认设置，无需创建默认目录。

首次试跑可用以下命令创建一条纯文本样本。已有训练文件时跳过此步。

```bash
mkdir -p data/kimi_k3
(
  set -o noclobber
  cat > data/kimi_k3/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"一周有几天？"},{"role":"assistant","content":"七天。"}]}
JSONL
)
```

每行 JSON 包含一段 `messages` 对话，纯文本和图文样本可以混用。
图文训练还需准备对应的图片。将图片与 JSONL 文件放在同一目录后，可按下例添加一行。
相对文件名从 JSONL 所在目录解析。

```jsonl
{"messages":[{"role":"user","content":[{"type":"image","image":"cat.jpg"},{"type":"text","text":"图里是什么动物？"}]},{"role":"assistant","content":"一只猫。"}]}
```

数据按以下顺序进入模型。

1. [KimiK3OmniTransform](data/omni_transform.py) 调用处理器，按每张图像的特征数展开占位符，在单条对话内生成 `shift_labels`。
   最后一条消息必须来自 `assistant`。SFT 只监督最后一轮回答，图像和提示词不计入损失。
   文本和图像展开后的所有真实 token 都参与 QB 路由统计。使用自定义数据源时，需为每条样本提供与
   `input_ids` 同形的布尔字段 `token_valid_mask`，真实位置为 `True`，打包时新增的填充位置自动补为 `False`。
2. [OmniPackingLoader](../../data/batching/build_dataloader.py) 将多条对话打包。
   [K3 数据层](data/batch.py) 记录图像所在行，在 CP 切分前对齐监督掩码。已移位的标签直接复用，原始标签按文档移位。
3. [KimiK3PackedRuntime](data/packed_runtime.py) 为 KDA 和 Gated MLA 提供文档边界，按有效 token 生成路由掩码，
   并为当前 CP/SP 分片生成 `image_feature_indices`。非图像位置的索引为 `-1`。

自定义 YAML 时，图文入口沿用配方的 `KimiK3OmniCollator` 和 `KimiK3OmniBatch`。
单独接入 Text Trainer 时，使用 `KimiK3TextBatch`，并按数据是否已移位设置 `labels_are_shifted`。

两份 YAML 的 `dataset.data_config.max_seq_len` 均为 **4096**。上限包含对话模板、文本和图像展开后的全部 token。
单条对话超过上限时，数据转换会报错。可缩短对话、减少图像 token，或调整该配置。

## 4. 快速开始

### 单卡

准备好[训练数据](#训练数据)后，使用裁剪版运行 10 步。首次检查训练流程时，可追加 `--training.max_steps=1`。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --single
```

### 直接使用 YAML

以下命令将裁剪版 YAML 直接传给 [scripts/train_vl.py](../../../scripts/train_vl.py)，使用 YAML 中的模型和数据配置。

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_vl.py \
  hyper_parallel/models/kimi_k3/recipe/kimi_k3_crop.yaml
```

直接使用 `torchrun` 时，如需指定训练文件，追加 `--dataset.data_path="$K3_DATA"`。如需指定模型目录，同时追加
`--model.pretrained_model_name_or_path="$K3_SOURCE"` 和
`--dataset.model_assets.pretrained_model_name_or_path="$K3_SOURCE"`。

### 单机 8 卡

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed
```

八卡和单卡共用 [kimi_k3_crop.yaml](recipe/kimi_k3_crop.yaml)。[run.sh](recipe/run.sh) 在启动时覆盖并行参数，
开启 TP=2、SP、Ulysses CP=2、EP=4 和 MoonEP。稠密参数按 4 卡分片，专家参数按 2 卡分片。
添加 `--accelerator.ep_config.moonep=false` 可切换到常规 all-to-all。

默认关闭[视觉并行](#视觉并行)，视觉塔和投影层在 TP、CP 上保留完整输入。解码器按图像的全局位置，
将对应特征写入当前 CP 和 SP 片段。启用视觉模块时，纯文本批次使用占位输入保持视觉分支的零梯度。[QB](components/quantile_balancing.py) 在统计路由时排除 padding，
Trainer 在每次优化器更新后同步统计并更新专家偏置。

### 虚拟流水线与 MPipe

VPP 在每个 PP 进程上交错执行多个解码器分段，MPipe 按微批分配视觉前向，首段完成图文融合。
两者可单独使用或组合。以 [13 层裁剪版](recipe/kimi_k3_crop.yaml)为例，设置 `accelerator.pp_size: 2`，
再按下表选择调度和切点。使用 MPipe 时同时开启 `dataloader.get_batch.mpipe`。

| 训练方式 | `pipeline.schedule` | `pipeline.virtual_stages_per_rank` | `pipeline.split_points` | `dataloader.get_batch.mpipe` |
| --- | --- | ---: | --- | --- |
| 普通 PP | `1f1b` | 1 | `[6]` | `false` |
| VPP | `interleaved_1f1b` | 2 | `[3, 6, 10]` | `false` |
| MPipe | `mpipe` | 1 | `[6]` | `true` |
| MPipe + VPP | `mpipe` | 2 | `[3, 6, 10]` | `true` |

切点表示下一段的起始层号，从 0 开始。各段按全局层号传递残差、AttnRes 历史及可选的 MTP 嵌入。
MPipe 只在首段保存和更新视觉权重，可叠加 DP 和 FSDP，需关闭编译。TP 或 CP 大于 1 时，视觉并行可选。

- `accelerator.encoder_parallel.enabled: true` 时，使用展平的图文序列，在段内分配视觉计算。例如 TP2、CP2、Encoder CP2 对应 Encoder DP2。
- `accelerator.encoder_parallel.enabled: false` 时，负责该微批的段内各 TP/CP 进程重复计算完整图像，首段按本地 token 位置回填特征。

`pipeline.owner_backward` 控制视觉反向的位置。

- `false`（默认）时，首段重算视觉前向并执行反向。
- `true` 时，各段保留所负责微批的视觉计算图，收到特征梯度后执行反向，沿 PP 组求和视觉参数梯度。

两种模式均支持 Decoder 激活 Swap，视觉前缀常驻设备。将裁剪配方的 `activation_checkpoint` 替换为以下配置，
可卸载每个虚拟段内前 3 层的注意力激活。层号从各段的 0 开始。

```yaml
activation_checkpoint:
  mode: selective
  selective:
    swap:
      self_attn: [0, 1, 2]
```

同一段、同一微批的反向与前向计算序号之差至少为 4 才会触发 Swap。普通两段 1F1B 达不到该间隔。
PP2 使用 MPipe 时，每卡 1 段至少需要 4 个微批才有卸载机会，每卡 2 段至少需要 2 个微批。
切换分段方式续训时使用 Trainer 的 DCP 检查点，并保持全局批量和样本顺序一致。

### 全量多机

[全量版](recipe/kimi_k3.yaml)的并行示例为 TP=4、CP=2、PP=4、DP=32，EP=64 复用流水线阶段内的进程。
稠密参数和专家参数的分片度分别为 64 和 4。全局批量为 128，每个数据并行副本执行 4 个微批次。
[流水线](pipeline.py)采用 1F1B，在第 24、48、72 层之后切分，同时传递残差和 AttnRes 历史。

全量拓扑仅完成离线构图与分片规划，尚未做多机训练验证。启动前设置 `NNODES`、`NPROC_PER_NODE`，
使两者乘积等于 TP × CP × PP × DP。所有节点共用 `MASTER_ADDR` 和 `MASTER_PORT`，
分别设置从 0 开始的 `NODE_RANK`，然后在各节点执行同一命令。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --full
```

### 保存和恢复检查点

MTP 联合训练请保持层数和损失系数不变，使用 Trainer 分布式检查点恢复模型及优化器。
从仅含主干的可训练 HF 权重起训时，先构建并初始化开启 MTP 的模型，在创建优化器前调用
[`initialize_from_hf_backbone(model, path)`](kimi_k3_spec.py)，保留预测层的初始参数。
显式调用同文件的 `export_hf_backbone(model, state_dict)` 会返回层数设为 0 的配置副本和主干权重，丢弃辅助分支。

两份 YAML 默认关闭检查点保存。以下示例使用相同的八卡配置和训练数据，在第 5 步保存 Trainer 分布式检查点，
再从该检查点恢复到第 10 步。`training.max_steps` 表示目标总步数。
第二次启动前，将 `K3_CHECKPOINT` 指向上一次训练生成的 `global_step_5` 目录。

```bash
bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed \
  --checkpoint.save_ckpt=true --training.max_steps=5

bash hyper_parallel/models/kimi_k3/recipe/run.sh --distributed \
  --checkpoint.restore_from="${K3_CHECKPOINT:?}" \
  --checkpoint.save_ckpt=true --training.max_steps=10
```

单卡使用 `--single`。启用保存后，每 5 步在 `checkpoint.checkpoint_dir` 下生成一个检查点。
恢复时默认读取模型、优化器、训练步数和数据加载器状态。

### Codegen

只检查网络结构和分片计划时，使用单进程在 meta 设备上构图，无需训练数据或预训练权重。
将 `K3_CODEGEN_DIR` 设为生成代码的输出目录。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/kimi_k3/recipe/kimi_k3_crop.yaml \
  --output "${K3_CODEGEN_DIR:?}"
```

将配置文件名换成 `kimi_k3.yaml` 即可生成全量网络。使用本地配置时，在命令末尾添加
`--model.pretrained_model_name_or_path="$K3_SOURCE"`。输出目录包含模型源码和 `.diff` 文件。[Codegen 指南](../../../docs/guide/codegen.zh.md)

## 5. 验证

使用 1.116B 裁剪版（9 层 KDA、4 层 Gated MLA，112 个路由专家选 8）。
序列长度 4096，GBS 8，MBS 1。VLM 启用 3 层视觉塔，每条序列含一张 112 × 112 图像。

八卡 HP（DP2 × TP2 × CP2，FSDP4、EP4）与单卡标杆从相同检查点续训 500 步，均使用 BF16 。

| 模型 | Loss 绝对误差（平均 / 最大） | 裁剪前全局梯度范数相对误差（平均 / 最大） |
| --- | ---: | ---: |
| LLM | 0.0002755 / 0.0011580 | 0.178% / 2.181% |
| VLM | 0.0004135 / 0.0016241 | 0.227% / 4.133% |

两组每步均达到 Loss 绝对误差小于 0.01、梯度范数相对误差不超过 5% 的目标。
单卡对比中，HP 的 LLM 和 VLM 单步耗时中位数比标杆分别降低 42.6% 和 44.5%，峰值已分配显存分别降低 10.4% 和 10.2%。

## 6. 限制与后续计划

- 修改并行度时，各类注意力头数须能被 TP × 对应的 Ulysses 并行度整除，路由专家数须能被 EP 整除。序列长度上限也须能被 TP × CP 整除。
- PP 训练使用 Trainer 分布式检查点，暂不支持从各流水线阶段直接导出完整 Hugging Face 权重。

遇到启动问题时，先检查模型与处理器版本、训练数据、图像文件以及展开后的序列长度。
常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
