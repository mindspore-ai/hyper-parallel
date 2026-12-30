# GLM5 Next 并行训练指南

<!-- markdownlint-configure-file {"MD033": {"allowed_elements": ["details", "summary"]}} -->

本目录提供与 Transformers 前向接口兼容的 [Glm5NextForConditionalGeneration](modeling_glm5_next.py)。
[快速开始](#4-快速开始)用离线文本训练 3 步。[验证](#5-验证)用 WikiText-2 和 CC12M 对比单卡与四卡的训练精度。

## 1. 目录结构

```text
hyper_parallel/models/glm5_next/
├── README.md                         # 训练指南
├── __init__.py                       # 模型入口
├── glm5_next_spec.py                 # 模型注册和并行策略
├── modeling_glm5_next.py             # 模型结构、前向和损失
├── components/
│   ├── __init__.py
│   ├── batch.py                      # 构造 LM 和 MTP 标签
│   ├── encoder_parallel.py           # 视觉注意力替换和 Encoder-CP 注册
│   ├── image_metadata.py             # 图像网格和占位符校验
│   ├── linear_attention.py           # KDA 线性注意力
│   ├── kpool_attention.py            # KPool 稀疏注意力
│   ├── mhc.py                        # mHC 残差连接
│   ├── moe.py                        # 路由和分组专家
│   ├── mtp.py                        # 多 token 预测
│   ├── packed.py                     # TND 文档边界和监督权重
│   └── vision_parallel.py            # 图像分配、分片编码和特征回传
└── recipes/
    └── train.yaml                    # 单卡和四卡训练
```

## 2. 原始模型与高性能实现

训练模型复用 Transformers 的视觉塔、嵌入、归一化、路由器、共享专家和输出头，保留主干权重名。

| 模块 | 训练实现 |
| --- | --- |
| [KDA](components/linear_attention.py) | TP 按头切分投影和门控，CP 支持 Ulysses、State CP 和两者混合 |
| [KPool](components/kpool_attention.py) | TP 汇总各头的教师分布，CP 分片查询并收集 KV |
| [mHC](components/mhc.py) | 支持 Ascend 融合算子 |
| [MoE](components/moe.py) | 内置 GroupedExperts，FP32 选路后将权重转为专家输入的 dtype |
| [MTP](components/mtp.py) | 追加一层，复用嵌入和 LM head。TP 按 256 个位置分块计算全词表交叉熵。设 `mtp_weight=0` 可关闭 |

训练配方通过 `transformers.AutoConfig.from_pretrained` 读取 HF 配置，在 `text_config` 下覆盖训练参数。
保留原始 `model_type` 和 `architectures` 即可自动选择 GLM5 Next。外层 `from_config` 随机初始化参数，
从已有权重启动时使用下方[训练对照](#复现训练对照)中的 `from_pretrained` 配置。

## 3. 准备环境和数据

在仓库根目录运行命令。用 `npu-smi info` 确认可用设备。

- 安装 HyperParallel、支持 `glm5_next` 的 Transformers，以及匹配的 PyTorch、torch_npu 和 CANN。
- 快速开始还需要 fla_npu、mHC V2 和 KPool 融合算子。基础精度验证见[复现步骤](#复现训练对照)，融合算子的形状和版本要求见[全融合验证](#tnd-全融合验证)。

编辑 [train.yaml](recipes/train.yaml) 中的两个路径。

| 配置项 | 填写内容 |
| --- | --- |
| `model.config.pretrained_model_name_or_path` | 含 `config.json` 和分词器的本地目录 |
| `dataset.data_path` | 离线文本的文件前缀，省略 `.bin` 和 `.idx` |

## 4. 快速开始

两种方式共用一份配方，随机初始化模型，冻结视觉塔，默认训练 3 步。

### 单卡

```bash
torchrun --standalone --nproc-per-node=1 scripts/train_lm.py hyper_parallel/models/glm5_next/recipes/train.yaml \
  --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=1 --fsdp_config.edp_shard_size=1
```

### 单机 4 卡

```bash
torchrun --standalone --nproc-per-node=4 scripts/train_lm.py hyper_parallel/models/glm5_next/recipes/train.yaml
```

默认启用 FSDP4、CP2、EP2 和全层重算。序列长度 2304，全局批量 4，每卡微批量 1。

### 在 A5 上启用 MegaKDA、MegaMoE 和 MegaMHC

安装包含 [MegaKDA 支持](https://github.com/mindspore-ai/hyper-multicore/pull/111) 和
[MegaMHC 零行修复](https://github.com/mindspore-ai/hyper-multicore/pull/163) 的 Hyper-Multicore。
在四卡配方中合并以下配置，保留其余字段。三个算子可独立启用，默认配方不变。

```yaml
model:
  config:
    text_config:
      mhc_backend: mega
      use_grouped_experts: true
      use_megamoe: true
ops:
  kda: mega
  causal_conv1d: ascendc
  mhc_post: native
```

- MegaKDA 处理本地或 Pure Ulysses 交换后的序列。保持 `kda_cp` 未设置，Q、K、V 的头数须一致。
- MegaMoE 通过 EP 分组专家执行，示例使用 EP2，路由的 top-k 取自 `num_experts_per_tok`。
- MegaMHC 要求 4 个残差流和 20 次 Sinkhorn 迭代。它融合注意力残差更新与 FFN 系数计算，保留 GLM 当前层的加权输入和 RMSNorm。`mhc_post` 控制 FFN 后的残差更新。

### KDA 上下文并行

默认使用 Pure Ulysses。要在 CP2 下使用 State CP，在配方现有的 `model.config.text_config` 下添加以下配置。

```yaml
kda_cp:
  ulysses_degree: 1
  state_backend: ascendc
  state_cp_method: p2p
```

| `ulysses_degree` | CP4 下的执行方式 |
| --- | --- |
| `null` 或省略整个 `kda_cp` | Pure Ulysses，交换后卷积 |
| 1 | State CP4 |
| 2 | Ulysses 2 × State CP2 |

配置非空且未指定 `ulysses_degree` 时，`ulysses_degree` 默认为 1。显式设为 CP 大小时，先卷积再执行 Ulysses。
State CP 需要 `state_backend: ascendc` 或 `triton`。Ulysses 并行度须整除 CP。
`state_cp_method` 可选 `p2p`、`allgather`、`alltoallv`、`recursive_doubling`、`grouped_allgather_p2p`。
`alltoallv` 仅对打包序列按文档依赖选择通信对象，普通稠密输入仍使用 AllGather。
分组模式通过 `allgather_group_size` 指定组大小，须整除 State CP 并行度。
Ascend C 的 P2P 可设置 `p2p_head_chunks`。重算时可设置 `reuse_cp_state_on_recompute: true`。
这些选项只作用于 KDA，KPool 和视觉编码器的通信方式保持不变。

### 图文训练

按下文生成配置后，可直接启动四卡 FSDP + CP2 + EP2 图文训练。

```bash
torchrun --standalone --nproc-per-node=4 scripts/train_vl.py "$root/cc100/E100.yaml"
```

[图文验证配置](#复现训练对照)读取预处理的连续图文行。Omni 在 CP 切分前构造 LM 和 MTP 标签。
默认每个 CP rank 编码完整图片，再按本地占位符选取视觉特征。

### 开启 TND 文档隔离

在文本或图文配置的 `dataloader.get_batch` 下添加以下字段，保留原有的 `_target_`。

```yaml
runtime_input_adapter:
  _target_: hyper_parallel.models.glm5_next.components.packed.Glm5NextPackedRuntime
```

- 文本使用 `attention_mode: compressed`，在 `dataset.data_config` 下设置
  `inter_document_masking: true`，从 IDX 中读取真实文档边界。训练标签已预移位。
- 图文特征使用未移位标签。每个样本用一维整数 `cu_seq_lens` 标记文档边界，
  例如两段各 512 个 token 的图文输入使用 `[0, 512, 1024]`。每张图片的占位符必须在同一文档内。
- 展平前保留各行的边界，展平后按连续区间切分 CP。总长度需满足 CP 和 TP 对齐要求。
  同一文档可以跨卡。LM 与 MTP 在文档末尾分别屏蔽最后一个和两个预测位置。

### 开启 Encoder-CP

复制上面的 `E100.yaml`，在已有的 `accelerator` 下增加 `encoder_parallel`，在顶层增加 `plan_overrides`。
保存为 `E100-enc2.yaml`，使用相同的四卡命令启动。也可对 N、M 组使用相同配置。

```yaml
accelerator:
  encoder_parallel:
    enabled: true
    encoder_cp_size: 2
    packed_attention: true
plan_overrides:
  - match: "model.visual.blocks.*.attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.models.glm5_next.components.encoder_parallel.replace_vision_attention
```

`encoder_cp_size` 必须同时整除解码器 CP × TP 和视觉注意力头数。下文裁剪模型支持 1 或 2。
设为 1 可对照整图编码，`packed_attention: false` 可对照逐图计算。默认冻结视觉塔，
删除 `model.freeze_config` 可联合训练。当前只支持图片。

## 5. 验证

### 结构和模块精度

在仓库根目录创建独立的验证目录。下方训练对照也使用这个目录。

```bash
root=$(mktemp -d "$PWD/glm-precision.XXXXXXXX")
export root
```

<details>
<summary>八层裁剪模型配置（复制执行）</summary>

```bash
cat > "$root/config.json" <<'JSON'
{
  "architectures": ["Glm5NextForConditionalGeneration"],
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "dtype": "bfloat16",
    "eos_token_id": [154820, 154827, 154829],
    "first_k_dense_replace": 3,
    "hc_eps": 1e-06,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 0,
    "hidden_act": "silu",
    "hidden_size": 512,
    "index_head_dim": 128,
    "index_kpool": 4,
    "index_kpool_always_select_tail": true,
    "index_kpool_compress": true,
    "index_n_heads": 4,
    "index_topk": 256,
    "index_share_for_mtp_iteration": true,
    "indexer_rope_interleave": true,
    "indexer_types": ["full", "full", "full", "full", "full", "full", "full", "full"],
    "initializer_range": 0.02,
    "intermediate_size": 1536,
    "kv_lora_rank": 512,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention", "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"],
    "linear_attn_config": {
      "num_heads": 4,
      "gate_lower_bound": -5.0,
      "head_dim": 128,
      "short_conv_kernel_size": 4,
      "kda_layers": [0, 1, 2, 4, 5, 6],
      "full_attn_layers": [3, 7]
    },
    "max_position_embeddings": 1048576,
    "mhc": true,
    "mla_use_nope": true,
    "mlp_layer_types": ["dense", "dense", "dense", "sparse", "sparse", "sparse", "sparse", "sparse"],
    "model_type": "glm5_next_text",
    "moe_intermediate_size": 256,
    "moe_router_dtype": "float32",
    "n_group": 1,
    "n_routed_experts": 16,
    "n_shared_experts": 1,
    "norm_topk_prob": true,
    "num_attention_heads": 4,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 8,
    "num_key_value_heads": 4,
    "num_nextn_predict_layers": 1,
    "output_router_logits": false,
    "pad_token_id": 154820,
    "q_lora_rank": 128,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-05,
    "routed_scaling_factor": 2.5,
    "router_aux_loss_coef": 0.001,
    "scoring_func": "sigmoid",
    "swiglu_limit": 10.0,
    "tie_word_embeddings": false,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_cache": false,
    "v_head_dim": 256,
    "vocab_size": 154880
  },
  "vision_config": {
    "attention_bias": true,
    "attention_dropout": 0.0,
    "depth": 1,
    "hidden_act": "silu",
    "hidden_size": 128,
    "image_size": 448,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 512,
    "model_type": "glm5_next_vision",
    "num_heads": 2,
    "out_hidden_size": 512,
    "patch_size": 14,
    "projection_intermediate_size": 320,
    "rms_norm_eps": 1e-05,
    "spatial_merge_size": 2,
    "swiglu_limit": 10.0,
    "temporal_patch_size": 2
  },
  "image_token_id": 154854,
  "video_token_id": 154855,
  "image_start_token_id": 154830,
  "image_end_token_id": 154831,
  "video_start_token_id": 154832,
  "video_end_token_id": 154833,
  "tie_word_embeddings": false,
  "model_type": "glm5_next",
  "transformers_version": "5.16.0"
}
JSON
```

</details>

运行模型单测，覆盖同权重下的前向与反向、BF16 注意力梯度、TP 布局和跨 CP 的 MTP 目标。

```bash
python -m pytest -q tests/ut/auto_models/models/glm5_next
```

### 单卡与四卡训练精度

使用[八层裁剪模型](#结构和模块精度)和[验证配置](#复现训练对照)。
WikiText-2 每步监督 4096 个 token。CC12M 每行两对图文，只监督描述和 EOS。

<details>
<summary>模型配置与训练参数</summary>

| 项目 | 裁剪配置及验证目的 |
| --- | --- |
| 语言主干 | 8 层，隐藏维度 512。第 3、7 层为 KPool，其余 6 层为 KDA。 |
| KDA 与 mHC | KDA 为 4 头 × 128，CP2 后每卡 2 头。mHC 保留 4 条残差流和 20 次 Sinkhorn 迭代。 |
| KPool | KV rank 512，NoPE，每块 4 个 token。序列长 1024 时共有 256 个完整块，选块预算 256 个 token，即最多 64 块。 |
| 前馈层 | 前 3 层为稠密 MLP，后 5 层为 MoE。每个 MoE 从 16 个路由专家中选 4 个，另有 1 个共享专家。 |
| MTP | 开启后追加第 8 层，合计 9 层，其中 3 层 KPool、6 层 MoE。关闭和开启时分别约 2.14 亿和 2.23 亿参数。 |
| 视觉与词表 | 冻结单层视觉塔，保留 154880 个词表项及多模态特殊 token。 |

A5 实验使用 Ascend 950DT、CANN 9.2、PyTorch 和 torch_npu 2.14、Transformers 5.24.1。
固定 seed 42、全局批量 4、每行 1024 个位置、BF16 主干、FP32 主权重和梯度规约。
AdamW 学习率固定为 1e-5，梯度裁剪阈值为 1.0。注意力和选路使用 eager/native，关闭重算。

PP 和微批量均为 1。A 到 E 组的 TP 为 1。A/B/C 每步累积 4 次。D 的普通参数和专家参数均分 4 片，每步累积 1 次。
E 的普通参数分 4 片，专家参数分 2 片，每步累积 2 次。EP 复用现有 rank。
T 组以 TP2 切分词表和注意力头，普通参数和专家参数均用 FSDP2，每步累积 2 次。
N 和 M 组在 TP2 下叠加 CP2 和 EP2，普通参数和专家参数均分 2 片，每步累积 4 次。
M 组在图文融合后沿 TP 维切分 CP 本地序列，KDA 每卡处理 1 个头。

</details>

| 对照 | 参考端 | 对照端 | 训练目标和注意力布局 |
| --- | --- | --- | --- |
| A/B | Transformers 单卡 | HyperParallel 单卡 | 关闭 MTP 和 KL，B 使用 expanded |
| C/D | HyperParallel 单卡 | 四卡 FSDP | MTP 0.1、KL 0.01，均使用 absorbed |
| D/E | 四卡 FSDP | 四卡 FSDP + CP2 + EP2 | 与 C/D 相同，仅改变并行布局 |
| D/T | 四卡 FSDP | 四卡 TP2 × FSDP2 | 与 C/D 相同，关闭 SP 和 loss parallel |
| D/N | 四卡 FSDP | 四卡 FSDP2 + CP2 + EP2 + TP2 | 关闭 SP 和 loss parallel |
| D/M | 四卡 FSDP | 四卡 FSDP2 + CP2 + EP2 + TP2 + SP | 开启 SP，关闭 loss parallel |

先跑 100 步，通过后从初始权重重新跑 500 步。每组以左侧为基准，**全程最大 loss 绝对差 < 0.01 或最大相对差 < 1%** 即通过。

**A5 标准 Trainer 结果**

两组数据集的六项对照均通过。每格为全程最大 loss 绝对差 / 最大相对差。

| 对照 | WikiText-2 · 100 步 | WikiText-2 · 500 步 | CC12M · 100 步 | CC12M · 500 步 |
| --- | ---: | ---: | ---: | ---: |
| A/B | 0.0027 / 0.0225% | 0.0027 / 0.0225% | 0.0103 / 0.0865% | 0.0131 / 0.1105% |
| C/D | 0.0020 / 0.0154% | 0.0020 / 0.0154% | 0.0082 / 0.0636% | 0.0083 / 0.0793% |
| D/E | 0.0019 / 0.0146% | 0.0019 / 0.0179% | 0.0068 / 0.0543% | 0.0109 / 0.0825% |
| D/T | 0.0020 / 0.0153% | 0.0020 / 0.0158% | 0.0091 / 0.0700% | 0.00865 / 0.1043% |
| D/N | 0.0020 / 0.0151% | 0.0020 / 0.0172% | 0.0133 / 0.1014% | 0.0115 / 0.0870% |
| D/M | 0.0019 / 0.0143% | 0.0019 / 0.0153% | 0.0058 / 0.0449% | 0.00851 / 0.0913% |

逐步核对有效监督 token 数，检查 loss 与梯度范数均为有限值。梯度范数用于诊断。
D/M 的 500 步梯度范数最大相对差为 WikiText-2 0.889%、CC12M 2.903%。

### TND 全融合验证

A5 上的 19 组对照均通过 100 步验证。每格依次为 **loss 最大绝对差 / loss 最大相对差 / 梯度范数最大相对差**。
以左侧为基准，要求 loss 最大绝对差 < 0.01 或最大相对差 < 1%，且每步梯度范数相对差 ≤ 5%。
本次 19 组均通过 loss 相对误差标准。

> **复现前检查**：A5 的 CANN 9.2 `MhcPreSinkhorn` 只接受隐藏维度 4096 或 7168。
> 本次使用 4096。实验还为不接受 `sparse_indices_mode` 的 `pool_key_indexer` 省略了该参数。
> 本分支未包含此公共组件修改。使用该版本接口时，需另行应用兼容修复才能运行全融合配置。

<details>
<summary>相对八层基准的配置变更</summary>

- 在[八层配置](#结构和模块精度)中将 `text_config.hidden_size` 和 `vision_config.out_hidden_size` 都改成 4096。
  以 seed 42 重新初始化 HF 主干，HP 加载同一组主干权重，仅额外初始化 MTP。冻结视觉塔。
- 使用 Ascend 950DT、CANN 9.2、torch 和 torch_npu 2.14、Transformers 5.24.1、fla-npu A5 26.10.0+feature。
  每行 1024 个位置，GBS 4，默认 MBS 1，AdamW 学习率 1e-5，BF16 主干，FP32 主权重和梯度规约。
- 按[文档隔离配置](#开启-tnd-文档隔离)启用 TND。WikiText-2 按换行重建 IDX 文档边界，
  CC12M 每行两对图文，`cu_seq_lens` 为 `[0, 512, 1024]`。逐文档基准按相同边界拆分，
  分别前反向，按有效监督 token 数加权后每个全局批量更新一次。
- HP 沿用 [train.yaml](recipes/train.yaml) 的融合配置和全量重算。
  使用共享权重时把以下模型字段写入权重目录的 `config.json`，训练 YAML 保留 `from_pretrained`。

```json
{
  "text_config": {
    "mhc_backend": "cann",
    "kpool_layout": "absorbed",
    "mtp_weight": 0.1,
    "indexer_loss_coeff": 0.01
  }
}
```

```yaml
activation_checkpoint:
  mode: full
ops:
  kda: ascendc
  causal_conv1d: ascendc
  mhc_post: cann
  pooled_indexer: cann
  block_sparse_mla: cann
  pooled_indexer_kl: cann
  rope: native
  rms_norm: native
```

HF 与 HP 对照时将 MTP 和 KL 系数都设为 0，HP 仍使用 absorbed。其余对照开启 MTP 和 KL。
并行度沿用上表。M 为 FSDP2 + TP2 + CP2 + EP2 + SP，N 为同配置关闭 SP。

</details>

| 对照 | WikiText-2 | CC12M |
| --- | ---: | ---: |
| HF 逐文档 / HP TND | 0.01216 / 0.124% / 1.134% | 0.0444 / 0.432% / 2.767% |
| HP 逐文档 / HP TND | 0.0159 / 0.122% / 1.577% | 0.0474 / 0.417% / 2.908% |
| 单卡 MBS1 / MBS2 | 0.0106 / 0.081% / 1.279% | 0.0609 / 0.564% / 2.932% |
| 单卡 / FSDP4 | 0.0164 / 0.132% / 1.222% | 0.0445 / 0.337% / 3.061% |
| FSDP4 / E | 0.0162 / 0.134% / 1.697% | 0.0477 / 0.412% / 3.553% |
| FSDP4 / T | 0.0183 / 0.146% / 2.259% | 0.0649 / 0.467% / 3.878% |
| FSDP4 / N | 0.0206 / 0.176% / 1.957% | 0.0542 / 0.466% / 3.068% |
| FSDP4 / M | 0.0195 / 0.153% / 2.311% | 0.042 / 0.339% / 3.771% |
| N / M（SP 开关） | 0.0114 / 0.090% / 1.360% | 0.0756 / 0.542% / 2.554% |
| M / M + Encoder CP2 | — | 0.0648 / 0.467% / 3.032% |

CC12M 额外验证了 3 组重算对照。关闭重算时，M 与 M + Encoder CP2 的三项误差为
0.0648 / 0.467% / 3.032%。两种布局分别开关重算，100 步 loss 和梯度范数在日志精度下均一致。

### 复现训练对照

先执行[裁剪配置](#结构和模块精度)中的两个准备命令，再在同一 Bash 会话中操作。已有权重和预处理数据时可直接生成 YAML。

<details>
<summary>1. 安装依赖并下载分词器、WikiText-2 和 CC12M</summary>

使用已安装 CANN 9.2、PyTorch 2.14、torch_npu 2.14 和匹配版 torchvision 的 A5 环境。
实验使用 Transformers 5.24.1，覆盖仓库默认版本。HF 基线使用 PyTorch 实现，请勿安装
`causal-conv1d` 和 `flash-linear-attention`。

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -eo pipefail
echo "$root"
sed 's/^transformers.*/transformers==5.24.1/' requirements.txt > "$root/requirements.txt"
python -m pip install -r "$root/requirements.txt" \
  tokenizers==0.23.3 safetensors==0.8.0 pyarrow==26.0.1 Pillow==13.0.0 pytest==7.4.4
python -m pip install --no-deps -e .
python -c 'import torch_npu, hyper_parallel, transformers.models.glm5_next.modeling_glm5_next as m; print(hyper_parallel.__file__, m.__file__)'

mkdir "$root/tokenizer"
hf=https://huggingface.co
for file in tokenizer.json tokenizer_config.json; do
  curl -fL --retry 3 "$hf/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/$file" \
    -o "$root/tokenizer/$file"
done
mkdir "$root/processor"
for file in config.json processor_config.json chat_template.jinja; do
  curl -fL --retry 3 "$hf/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/$file" \
    -o "$root/processor/$file"
done
cp "$root/tokenizer/"*.json "$root/processor/"
wiki="$hf/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3"
cc="$hf/datasets/ooutlierr/cc12m-recaptioned/resolve/a2dbc6f6b01004cc3c6a39cbf904cc7bb2830b7e"
curl -fL --retry 3 "$wiki/wikitext-2-raw-v1/train-00000-of-00001.parquet" -o "$root/train.parquet"
curl -fL --retry 3 "$cc/cc12m-train-0000.tar" -o "$root/cc12m-train-0000.tar"
```

</details>

**2. 准备共享权重和数据**

CC12M 预处理约需额外 29 GiB 空间。两个窗口共用一份图像补丁。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 HCCL_DETERMINISTIC=true
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
```

- 权重。使用 `$root/config.json` 和 PyTorch CPU seed 42，先初始化 HF 模型并保存到 `base/`。
  继续用同一随机数流构建 HP 模型，在 `text_config` 下设置 `mtp_weight=0.1`、`indexer_loss_coeff=0.01`、
  `kpool_layout=absorbed`，加载 base 的全部主干参数后保存到 `full/`。两份权重均为 FP32，使用 eager。
  仅初始化额外层时关闭 GroupedExperts，保存前移除该开关。训练时除 A 组外均启用 GroupedExperts。
  两份权重均用 `config.save_pretrained` 保存配置，用 `safetensors.torch.save_file` 保存连续的
  `model.state_dict()` 张量到 `model.safetensors`，保留 HF 模块参数名。默认的 `model.save_pretrained`
  会转换部分 mHC 和 KDA 参数名，当前加载路径无法直接匹配这些键。
- WikiText-2。按原顺序跳过空白行，不追加特殊 token。用 IndexedDatasetBuilder 写入 `wiki/data`，
  每 4096 个 token 一个文档，保留尾段，共 2,440,670 个 token。
- CC12M。顺序读取首个 tar 的 image.jpg 和 original_caption.txt 配对，排除 ID 1、3、4、6、7、2274。
  前 800 和 4000 对分别对应 100 和 500 步。按原始顺序向 `cc100/manifest.json` 和 `cc500/manifest.json`
  写入 JSON 数组，每行一个对象 `{"features": "/绝对路径/行号.safetensors"}`。Omni 按 seed 42 打乱。
  每行两个连续 512 token 段，字段如下。

| 字段 | 每行内容 |
| --- | --- |
| input_ids | 每段依次为 154830、400 个 154854、154831、最多 109 个描述 token、EOS 和补齐至 512 的 154820 |
| labels | 与输入等长，只保留描述和 EOS，其他为 -100，无需移位 |
| image_grid_thw | 两行 `[1, 40, 40]` |
| pixel_values | FP32，形状 `[3200, 1176]`，两张图的补丁依次拼接 |

图片先校正 EXIF，转 RGB，按 Lanczos 缩放至 224×224，保存为质量 91 的 JPEG。
重读后除以 255，使用抗锯齿 bicubic 插值到 560×560，裁到 [0, 1]，按 Processor 的均值和标准差归一化。
复制为两帧，每个补丁 14×14，按 2×2 合并块、块内行列、通道、时间、补丁内行列的顺序展开。

<details>
<summary>核对权重、数据和原实验配置</summary>

D/T 使用 A5 特性实验重新初始化的八层权重。两套权重的配置和 seed 相同，张量值有差异。
复现 D/T 时，两组都使用下表第二行的 `full/`，从初始权重分别启动两个窗口。

| 实验 | `base/model.safetensors` SHA-256 | `full/model.safetensors` SHA-256 |
| --- | --- | --- |
| A 至 E 原始对照 | `820bdd3116e4c9855f64c59614ae8f392407dd2b466be85e58922af21ae2948e` | `3f8b1f15e0575ffc2c8d9621f87d56349d3c5b6680037e94070e54e52eb0daf2` |
| A5 D/T | `ccbc05b4b8ce6ee5322e700375ef82f6b55331ccf48c18517a360289b58064f3` | `35234fff38fd7b89d9540286acdbc14616d99bb79071d64a745297368e26bc5a` |

```bash
(cd "$root" && sha256sum {base,full}/model.safetensors)
(cd "$root" && sha256sum -c <<'SHA'
19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d  tokenizer/tokenizer.json
98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc  tokenizer/tokenizer_config.json
e0df5ff8b7c62b8cd0222a3be21ffcbce3393d6ab389181f6cec3cbcaddf1d52  wiki/data.bin
a2a2ad57131bd8b9d869a30ce7f2c68d45bbb400ccae66255e94e39bba03196b  wiki/data.idx
SHA
)
(cd "$root" && cat images/{0..3999}.jpg | sha256sum | grep '^ea6becc6fd8afb4ba6e41d795bdd51ee31e5f76347263165374d48f77b5900c6 ')
```

</details>

**3. 生成 32 份独立 YAML**

<details>
<summary>文本和图文验证配置（复制执行）</summary>

```bash
for steps in 100 500; do
  for data in wiki cc; do
    run="$root/$data$steps"
    mkdir -p "$run"
    for group in A B C D E T N M; do
      weights=full; mtp=true; sp=false; tp=1; cp=1; shards=1; experts=1
      case "$group" in
        A|B) weights=base; mtp=false ;;
        D) shards=4; experts=4 ;;
        E) shards=4; experts=2; cp=2 ;;
        T) shards=2; experts=2; tp=2 ;;
        N) shards=2; experts=2; tp=2; cp=2 ;;
        M) shards=2; experts=2; tp=2; cp=2; sp=true ;;
      esac
      duration="train_iters: $steps"
      if [ "$data" = cc ]; then
        duration=$(printf 'epochs: 1\n  max_steps: %s' "$steps")
      fi
      {
        cat <<YAML
model:
  _target_: hyper_parallel.models._transformers.HyperAutoModelForImageTextToText.from_pretrained
  torch_dtype: float32
  attn_implementation: eager
  freeze_config: model.visual*
  pretrained_model_name_or_path: $root/$weights
  local_files_only: true
YAML
        if [ "$group" = A ]; then
          cat <<YAML
  model_spec:
    _target_: hyper_parallel.models.adapter_spec.ModelAdapterSpec
    architecture: Glm5NextForConditionalGeneration
    model_type: glm5_next
  force_hf: true
YAML
        fi
        cat <<YAML
training:
  eval_iters: 0
  global_batch_size: 4
  micro_batch_size: 1
  backend: hccl
  init_device: meta
  loss_aggregation: token_weighted
  max_grad_norm: 1.0
  seed: 42
  $duration
  enable_full_determinism: true
accelerator:
  tp_size: $tp
  sequence_parallel: $sp
  loss_parallel: false
  cp_size: $cp
  ep_size: $cp
fsdp_config:
  dp_shard_size: $shards
  edp_shard_size: $experts
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
    custom_params:
      model.language_model.layers.*.*_hc.*:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.A_log:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.dt_bias:
        param_dtype: float32
YAML
        if [ "$data" = cc ]; then
          cat <<YAML
      model.visual.*:
        param_dtype: float32
dataset:
  training_mode: pretrain
  model_assets:
    _target_: hyper_parallel.data.omni.build_auto_processor
    pretrained_model_name_or_path: $root/processor
    local_files_only: true
    trust_remote_code: false
  data_transform:
    _target_: hyper_parallel.models.glm5_next.components.batch.Glm5NextFeatureTransform
  _target_: hyper_parallel.data.omni.build_online_omni_mapping_dataset
  data_path: $run/manifest.json
  data_config:
    max_seq_len: 1024
dataloader:
  _target_: hyper_parallel.data.batching.FixedBatchDataLoader
  collate_fn:
    _target_: hyper_parallel.data.batching.build_omni_collate_fn
    pad_to_length: false
  get_batch:
    _target_: hyper_parallel.models.glm5_next.components.batch.Glm5NextOmniBatch
    image_token_id: 154854
    mtp: $mtp
  sampler_type: single
  use_background_prefetcher: false
YAML
        else
          cat <<YAML
dataset:
  model_assets:
    chat_template: null
    tokenizer:
      _target_: hyper_parallel.data.text.build_tokenizer.AutoTokenizer.from_pretrained
      pretrained_model_name_or_path: $root/tokenizer
      local_files_only: true
      tokenizer_type: hf
  _target_: hyper_parallel.data.text.build_dataset.build_indexed_text_dataset
  data_path: $root/wiki/data
  data_config:
    max_seq_len: 1024
    split: 1, 0, 0
    mock_data: false
    distributed_walk: true
    is_dataset_from_mr: false
    simple_blend: 'no'
    data_lazy_load: true
    skip_data_check: true
    labels_are_shifted: true
    create_attention_mask_in_dataloader: false
    create_ltor_fields_in_dataloader: false
    reset_position_ids: false
    reset_attention_mask: false
    eod_mask_loss: false
    low_level_dataset:
      _target_: hyper_parallel.data.offline.dataset.GPTDataset
dataloader:
  _target_: hyper_parallel.data.batching.FixedBatchDataLoader
  collate_fn:
    _target_: hyper_parallel.data.batching.build_indexed_collate_fn
  get_batch:
    _target_: hyper_parallel.models.glm5_next.components.batch.Glm5NextBatch
    source_type: offline
    attention_mode: compressed
    reset_position_ids: false
  sampler_type: single
  use_background_prefetcher: false
YAML
        fi
        cat <<YAML
optimizer:
  _target_: hyper_parallel.components.optim.AdamW
  fp32_main_params: true
  adamw_config:
    adamw_lr: 1.0e-05
    adamw_weight_decay: 0.01
    adamw_betas:
    - 0.9
    - 0.999
    adamw_eps: 1.0e-08
lr_scheduler:
  _target_: hyper_parallel.components.optim.MultiLRScheduler
  lr_decay_style: constant
  lr_config:
    lr: 1.0e-05
    lr_warmup_steps: 0
    min_lr: 0.0
checkpoint:
  save_ckpt: false
  checkpoint_dir: $run/ckpt$group
  restore_from: null
  save_steps: 500
  save_epochs: 1
  is_async: false
  save_optimizer: true
  save_train_state: true
model_init_dtype: float32
ops:
  kda: native
  causal_conv1d: native
  mhc_post: native
  pooled_indexer: native
  block_sparse_mla: native
  pooled_indexer_kl: native
  rope: native
  rms_norm: native
loss_fn: null
YAML
      } > "$run/$group$steps.yaml"
    done
  done
done
```

</details>

**4. 训练并比较结果**

只验证 TP 时，将下方循环改为 `for group in D T; do`。

```bash
set -eo pipefail
steps=100  # 两个数据集通过后改成 500，重新运行本段
for data in wiki cc; do
    run="$root/$data$steps"
    entry=scripts/train_lm.py
    if [ "$data" = cc ]; then entry=scripts/train_vl.py; fi
    for group in A B C D E T N M; do
      case "$group" in D|E|T|N|M) cards=4 ;; *) cards=1 ;; esac
      export ASCEND_RT_VISIBLE_DEVICES=0
      if [ "$cards" = 4 ]; then export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3; fi
      torchrun --standalone --nproc-per-node="$cards" "$entry" "$run/$group$steps.yaml" 2>&1 | tee "$run/$group$steps.log"
    done
done
```

按 step 对齐各组日志，检查步号连续且 `training/total_loss` 和 `training/grad_norm` 有限。
按上表对比总 loss，逐步计算绝对差和相对差，分母取参考端 loss 绝对值与 1e-12 的较大值。
日志按 6 位有效数字输出，不包含逐样本哈希。C/D/E/T/N/M 的 loss 含 0.1 倍 MTP，KL 通过反向注入。
梯度范数仅供诊断。

CC12M 的两个窗口分别从 800 对和 4000 对图文构建索引，采样顺序不同，500 步的前 100 步不能代替独立预检。

<details>
<summary>独立视觉塔对照</summary>

使用上面的 CC12M 行文件和裁剪配置，取前 40 张图片，固定回归目标。以下命令分别运行原生 HF、单卡替换、
双卡 Encoder-CP 和重复实验。每次使用新的输出目录。

```bash
export HYPER_PARALLEL_PRECISION_DIR="$root/vision500"
export HYPER_PARALLEL_PRECISION_CONFIG="$root/config.json"
export HYPER_PARALLEL_PRECISION_DATA="$root/vision500.safetensors"
export HYPER_PARALLEL_PRECISION_STEPS=500 PRECISION_GBS=1
export ASCEND_RT_VISIBLE_DEVICES=0,1
python - "$root/cc100/manifest.json" <<'PYTHON'
import json, os, sys
import torch
from safetensors.torch import load_file, save_file

generator = torch.Generator().manual_seed(42)
tensors = {}
for i, row in enumerate(json.load(open(sys.argv[1]))[:20]):
    features = load_file(row["features"])
    pixels = features["pixel_values"].reshape(2, 1600, 1176)
    grids = features["image_grid_thw"].reshape(2, 1, 3)
    for j in range(2):
        n = 2 * i + j
        tensors[f"{n}/pixel_values"] = pixels[j].clone()
        tensors[f"{n}/image_grid_thw"] = grids[j].clone()
        tensors[f"{n}/target"] = torch.randn(400, 512, generator=generator)
        tensors[f"{n}/source_index"] = torch.tensor([n])
save_file(tensors, os.environ["HYPER_PARALLEL_PRECISION_DATA"],
          metadata=dict(format="glm5-vision-replay-v1", records="40", merge_size="2", out_hidden_size="512"))
PYTHON
suite=tests/torch/encoder_parallel
pytest -s "$suite/test_glm5_next_precision_500.py" -k 'not calibration'
python "$suite/_precision_500_compare.py" --root "$HYPER_PARALLEL_PRECISION_DIR" --steps 500
```

</details>

## 6. 限制与后续计划

- PP 固定为 1。TP 训练关闭词表损失并行。词表和 KPool 头数须能被 TP 整除，KDA 头数须能被 TP × Ulysses 并行度整除。
- 图文配方默认微批量 1，支持 CP1 或 CP2。TND 单卡另验证了微批量 2。
- 500 步结果仅覆盖裁剪模型。全融合和重算对照覆盖 100 步。全尺寸训练、全融合长测和断点续训仍待验证。
- 早期 MVBench 长测曾超限，当前版本尚未复验。
