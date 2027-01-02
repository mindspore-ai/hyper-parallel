# 算子后端选型与接入

[English](op_select.md) | **简体中文**

OpSelect 让高性能模块通过统一的算子接口调用不同硬件上的实现。训练时可按设备自动选择融合算子，也可用同一份模型配置把单个算子族切换到基础 PyTorch 参考实现，用于精度定位。

选型已接入基础 functional、普通/Offset RMSNorm、SwiGLU MLP、mHC Post、pipelined mHC 的 Sinkhorn，以及 GQA/MLA 共用 RoPE。DeepSeek V4.1 视觉 RMSNorm 和 Qwen3-VL-MoE async Ulysses 的本地 RMSNorm/RoPE 也读取同一配置。专家计算、视觉与文本注意力、DeepSeek DSA 和线性注意力的本地计算也使用 OpSelect。

## 快速开始

在 Trainer YAML 的根节点添加 `ops`。下面的配置将 RMSNorm 固定到参考实现，其余算子族按各自的默认规则选择。

```yaml
ops:
  rms_norm: native
```

| 配置值 | 行为 |
|------|------|
| 省略 `ops`、写 `ops: {}` 或省略某个族 | 统一使用 `auto`，按当前 variant 和设备的候选顺序选择。 |
| `auto` | 针对当前设备和实际调用的变体，按优先级选择首个可用实现。 |
| `native` | 固定使用基础 PyTorch 算子组成的参考实现。 |
| `torch_npu`、`cann`、`sdpa` 等实现名 | 固定使用指定实现。设备、变体或依赖不匹配时，在该变体首次调用时报错。 |

使用 `auto` 时，NPU 和 GPU 的训练配方可复用同一组 `ops` 配置。需要固定后端时，分别在各自的 YAML 中填写对应实现名。例如 NPU 配方可写 `attention: torch_npu`，CUDA 配方可写 `attention: sdpa`。

也可以使用 `--ops.<算子族>=<实现>` 新增或覆盖一个算子族的配置，例如 `--ops.deepseek_sparse_attention=native`。已经接入的模块和独立 PyTorch 调用均读取此配置。

## 选型如何生效

公共算子不接收 `backend` 参数，后端统一由 YAML 的 `ops:` 或 `ops.set_backends()` 配置。旧 `mhc_post`、`grouped_swiglu`、`causal_conv1d`、`gdn`、`kda` 的 `backend=` 调用应迁移为对应 family 配置；未配置的族统一使用 `auto`。

1. **配置加载。** Trainer 校验算子族名、重复键和值类型。显式实现名必须在该族的注册目录中存在。
2. **模块调用。** 算子族对应一个 YAML 键。每个变体对应一种调用契约，规定输入、输出、布局、数据类型和梯度。例如 `swiglu(x)` 接收拼接后的 Gate/Up，`swiglu_clamped(gate, up, limit)` 接收分开的输入。模块通过函数入口确定变体，`ops.swiglu` 为两个变体提供同一个选择值。
3. **调用时解析。** Trainer 通过 `ops.set_backends()` 设置进程配置。公共函数显式传入执行设备，选择器按 family、variant、配置后端和完整 device 构造四字段缓存 key，不读取 Tensor，也不按 dtype、shape 或参数位置选型。`auto` 按该 variant、设备的注册顺序尝试加载依赖。后端选定后，输入限制由实现检查；输入或内核错误直接报出，不切换实现。

Torch 设备类型使用 `npu`、`cuda` 和 `cpu`。解析时只使用公共函数显式提供的执行设备，不以 dtype 或 shape 过滤候选；模型可先在 `meta` 上构建，加载到训练设备后再执行算子。[算子目录与运行时](../../hyper_parallel/components/ops/catalog.py) · [Trainer 模型构建](../../hyper_parallel/trainer/base.py)

### 确认实际后端

第 1 个全局训练步完成后，Trainer 通过 `ops.used_backends()` 汇总各 rank 当前配置生效后已用的 `(Op, Variant, Backend)`，由全局 rank 0 去重、排序并打印到 `stderr`。这张表独立于日志级别，同一变体本步使用了多个后端时会分行列出。[首步输出实现](../../hyper_parallel/trainer/base.py)

```text
Fused operator backends used in training step 1

Op        Variant      Backend
--------  -----------  ---------
rms_norm  fp32_affine  torch_npu
swiglu    standard     native
```

做精度对照时，保持 checkpoint、输入、随机种子、dtype 和并行配置一致，每次只把一个算子族改成 `native`。先用首步表格确认改动命中了目标变体，再比较输出、梯度或一步更新结果。如果目标族没有出现在表格中，检查首步输入是否覆盖对应分支，以及该层是否安装了调用 OpSelect 的模块或 wrapper。

## 算子支持矩阵

各设备列按优先级从左到右列出 `auto` 候选。列出的后端均可显式填写。表中所有变体也都可在三种设备上显式选择 `native`。RMSNorm、SwiGLU 和单次 Grouped Matmul 在 NPU 上的 `auto` 只有 `torch_npu` 候选，需要参考实现时请显式填写 `native`。[注册目录](../../hyper_parallel/components/ops/catalog.py) · [自动选择顺序](../../hyper_parallel/components/ops/auto_policy.py)

配置仍按 family 填写；公共函数决定调用的 variant，`auto` 按该 variant 和输入设备选择候选。显式后端也必须支持本次调用的 variant。下表每个 family 仅在首行填写，后续首列留空表示沿用该 family；每个 variant 独立一行，列出可选后端及优先级；输入还需满足下文的后端使用限制。

| `ops` 配置键（family） | variant | 用途 | Ascend NPU `auto` 候选 | CUDA GPU `auto` 候选 | CPU `auto` 候选 |
|------|------|------|------|------|------|
| `chunked_cross_entropy` | `standard` | 投影与分块交叉熵求和 | `native` | `native` | `native` |
| `rms_norm` | `standard` | 常规 RMSNorm | `torch_npu` | `native` | `native` |
|  | `fp32_affine` | FP32 归一化与仿射缩放 | `torch_npu` | `native` | `native` |
| `swiglu` | `standard` | 拼接 Gate/Up 输入的 SwiGLU | `torch_npu` | `native` | `native` |
|  | `clamped_fp32` | 独立 Gate/Up 输入、FP32 裁剪 | `torch_npu` | `native` | `native` |
| `situ` | `standard` | SiTU，独立的 gate 和 up 投影 | `ascendc`, `native` | `native` | `native` |
|  | `packed` | SiTU，gate 在前的拼接投影 | `ascendc`, `native` | `native` | `native` |
| `block_attention_residuals` | `standard` | 块残差的深度注意力混合 | `ascendc`, `native` | `native` | `native` |
| `gated_residual` | `standard` | 门控残差混合与可选注入权重 | `ascendc`, `native` | `native` | `native` |
| `rope` | `half` | 半分布局旋转，支持部分 head 维度 | `torch_npu`, `native` | `native` | `native` |
|  | `interleaved` | 相邻对布局旋转，支持部分 head 维度 | `torch_npu`, `native` | `native` | `native` |
|  | `interleaved_single` | 单 Tensor 相邻对旋转，避免重复计算 | `torch_npu`, `native` | `native` | `native` |
| `pooled_indexer` | `standard` | 完整池化块评分／TopK 与原始 token 路由 | `native`；`cann` 显式选择 | `native` | `native` |
| `block_sparse_attention` | `standard` | QSA 独立 Q/K/V 的块稀疏 attention | `native`；`cann` 显式选择 | `native` | `native` |
| `block_sparse_mla` | `standard` | GLM 共享 latent KV 的块稀疏 MLA | `native`；`cann` 显式选择 | `native` | `native` |
| `pooled_indexer_kl` | `standard` | 外部块级 teacher 的 student KL sum | `native`；`cann` 显式选择 | `native` | `native` |
| `mhc_post` | `standard` | 变换输出与残差流混合 | `cann`, `omni`, `native` | `native` | `native` |
| `sinkhorn` | `standard` | mHC 混合矩阵归一化 | `omni`, `native` | `native` | `native` |
| `grouped_matmul` | `standard` | 按专家排列的单次无 bias 分组矩阵乘 | `torch_npu` | `torch_grouped_mm`, `native` | `native` |
| `grouped_swiglu` | `standard` | 非量化专家的 Gate、Up 和 Down 计算 | `torch_npu`, `native` | `torch_grouped_mm`, `native` | `native` |
| `moe_router` | `deepseek_v41` | V4.1 TopK 路由 | `megagate`, `native` | `native` | `native` |
| `moe_token_permute` | `standard` | 按专家顺序重排 token | `torch_npu`, `native` | `native` | `native` |
| `moe_token_unpermute` | `standard` | 路由权重加权与 token 还原 | `torch_npu`, `native` | `native` | `native` |
| `attention` | `vision` | 视觉注意力 | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `gqa` | 分组查询注意力 | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `mla` | 投影后状态的多头潜在注意力 | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `mla_with_stats` | Packed 因果 MLA，可返回 teacher softmax 统计量 | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
| `gdn` | `zero_state` | Gated DeltaNet 局部零状态计算 | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `kda` | `zero_state` | Kimi Delta Attention 局部零状态计算 | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `causal_conv1d` | `standard` | GDN/KDA 的局部因果短卷积与 SiLU | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `dsa_indexer` | `compressed_causal_topk` | V4.1 压缩索引 | `cann`, `native` | `native` | `native` |
|  | `packed_causal_topk` | V3.2 packed 文档内索引 | `cann`, `native` | `native` | `native` |
| `deepseek_sparse_attention` | `compressed_banks` | V4.1 压缩 KV 稀疏注意力 | `cann`, `native` | `native` | `native` |
|  | `absorbed_with_stats` | V3.2 稀疏 MLA 与统计量 | `cann`, `native` | `native` | `native` |
|  | `absorbed_with_parameter_sink` | 带 parameter sink 的稀疏 MLA | `omni`, `native` | `native` | `native` |
| `dsa_indexer_kl` | `compressed_teacher` | V4.1 压缩 teacher 的 Indexer KL | `cann`, `native` | `native` | `native` |
|  | `packed_sparse_teacher` | V3.2 packed 稀疏 teacher 的 Indexer KL | `cann`, `native` | `native` | `native` |
|  | `packed_dense_teacher` | V3.2 packed dense warm-up teacher 的 Indexer KL | `cann`, `native` | `native` | `native` |

`moe_token_permute` 和 `moe_token_unpermute` 是两个独立算子族，均使用 `standard` variant，可分别配置后端。原 `ops.moe_token_reorder` 配置需拆为这两个键；原公共接口 `moe_token_reorder` / `moe_token_restore` 分别改为 `moe_token_permute` / `moe_token_unpermute`。两者共享槽位映射契约，可以混用 native 与 torch_npu 后端。

## 训练时启用 Cut Cross Entropy（CCE）

`chunked_cross_entropy` 的 `auto` 保留原生序列分块。Ascend 910B 可显式选择 `ascendc`。每个 rank 的训练环境需安装 [ascendc_cce 扩展](../../extensions/ascendc_cce/README.md)。初始化 CANN 环境后，在仓库根目录运行 `python -m pip install --no-build-isolation --no-deps ./extensions/ascendc_cce`。使用 BF16 隐状态和输出权重，标签为对齐的 int64。直接调用扩展时传入完整词表权重。使用[词表并行](chunk_loss.zh.md)时，Trainer 在 LM head 内将 FSDP 收集后的本地词表权重传给算子，并在 TP 组内合并统计量。原生后端使用 `chunk_size` 切分投影，序列并行时两种后端都用它限制通信窗口。融合后端自行切分投影。

已用 `ChunkedCausalLMLoss` 的训练任务只需将下列选择合并到原有 `ops` 中。新任务可参照下面的配置指定损失类。

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
ops:
  chunked_cross_entropy: ascendc
```

默认在反向重算投影，不保留 logits。内核根据输入形状和设备容量选择分块、遍历和搬运方式。需要减少重算时，可以添加一个与 `ops` 同级的可选字段。

```yaml
cce:
  cache: 256MiB
```

- `recompute` 是默认值。省略整个 `cce` 段效果相同。
- 正整数加 `B`、`MiB` 或 `GiB` 限制**一次前向**保留的 BF16 投影。按补齐后的整段保存，最多半个词表，不足一段则重算。两次调用同时存活时，示例中每卡最多保留 512 MiB 投影。该值不限制总训练峰值。
- `full` 保存全部补齐后的 BF16 投影。请先确认有足够显存。无需求导时会跳过缓存。

如需保存全部 logits，请显式使用 `full`。即使字节预算足够大，预算模式仍只保存最多半个词表。

```yaml
ops:
  chunked_cross_entropy: ascendc
cce:
  cache: full
```

默认分块且没有忽略标签时，每次调用全缓存占用 `2 × B × ceil(S / 256) × 256 × ceil(V / 128) × 128` 字节。以单条本地序列 S=4096、V=163840 为例，前向保留 1.25 GiB，反向读取同一份投影。词表并行时按本地词表宽度和收集后的序列长度估算缓存。启用序列并行后，框架用 ReduceScatter 合并隐状态梯度。FSDP 的梯度规约精度影响跨卡通信及其显存峰值，不改变 CCE 的分块、缓存类型或本地累加精度。

建议从 `recompute` 开始。用本地 token 数和实际输出权重 `[V, H]` 估算缓存收益。若缓存覆盖词表比例为 `f`，可跳过约 `f` 的反向重投影。四次矩阵乘等成本时，输出头前后向的矩阵计算量约减少 `f / 4`，实际耗时还受数据搬运影响。以默认分块、无忽略标签、单样本、H=7168、V=163840 为例，256 MiB 预算在序列长 4096 时能保存 30720 列，覆盖 18.75%。长度增至 16384 时只能保存 5120 列，覆盖 3.125%。此时全缓存每张图需要 5 GiB。评估峰值时还要计入梯度和临时工作区。

**FSDP 下如何选预算**

投影在 `cce_grad` 执行时仍然存活。正常反向完成这个节点后，autograd 会释放该图保存的投影引用。`retain_graph=True`、其他未反向的微批以及外部引用会延长占用。分配器保留和异步流复用还会影响设备显示的空闲显存。

先在 `recompute` 下预热，逐卡测量完整训练步和 CCE 反向各自的峰值。单图时，如果最高点出现在释放投影之后的梯度归约或优化器更新，两者峰值之差可用于估算初始预算。为其他并发分配和显存碎片留出余量。多图时还要扣除归约期间仍然存活的投影。按实际归约精度、重分片策略和最大并发微批数复测每张卡，检查峰值和耗时。

从实验版迁移时，删除调度开关。原有 `store_logits: true` 改为 `cache: full`。限额模式将 `cache_bytes` 整除 `max_live_graphs` 并带上单位，例如每卡 512 MiB 且同时保留两张图改为 `cache: 256MiB`。商为零时删除 `cce` 段。旧字段会触发配置错误。

直接调用时，`projection_cache` 临时覆盖缓存策略。若同一卡上至多同时保留两次调用的计算图，以下配置为每次调用分配至多 256 MiB 的投影缓存。按调度给出并存调用数，激活重算也应在同一上下文中。预算不包含工作区、参数、梯度、分配器舍入或通信缓冲。全量保存可用 `projection_cache(store_logits=True)`，不能与正预算组合。

```python
from hyper_parallel.components.ops import chunked_cross_entropy, ops, projection_cache

ops.set_backends({**ops.get_backends(), "chunked_cross_entropy": "ascendc"})
with projection_cache(cache_bytes=512 * 2**20, max_live_graphs=2):
    loss_sum = chunked_cross_entropy(hidden_states, aligned_targets, lm_head_weight)
    loss_sum.backward()
```

## 算子配置迁移

GQA、MLA、V3.2 dense warm-up 以及 V4.1 视觉注意力共用 `ops.attention`。视觉 packed 输入按图调用，避免跨图访问，每张图会单独发起一次计算。文本 packed 输入传累积文档终点。显式传入的自定义 attention 回调仍由调用方管理。

V3.2 和 V4.1 共用下列三个选项。删除 CSA2 模块的 `use_fused_ops`。原值为 `true` 时可使用下例，原值为 `false` 时将三项都设为 `native`。省略配置会启用 `auto`。V4.1 的候选池仍在模块内计算。TP、候选池及硬件不支持的压缩率请使用 `native`。

```yaml
ops:
  dsa_indexer: cann
  deepseek_sparse_attention: cann
  dsa_indexer_kl: cann
```

从 `hyper_parallel.components.ops` 导入 `situ`、`situ_packed`、`block_attention_residuals` 和 `gated_residual`。删除调用处的 `backend` 参数。两种 SiTU 布局共用 `ops.situ`。将模型的 `attention_residual_backend`（`attn_res_backend`）和 `gated_residual_backend`（`gated_res_backend`）分别迁移到 `ops.block_attention_residuals` 和 `ops.gated_residual`。旧值 `eager` 或 `torch` 对应 `native`，`ascendc` 或 `cann` 对应 `ascendc`。省略配置时 NPU 优先尝试 AscendC。

SiTU 依赖 ops-nn，两个残差算子依赖 ops-transformer，训练需同时安装前反向算子。块注意力残差的 AscendC 反向算子要求 `T >= 64`、`H >= 2048`。门控残差的融合计算需要 FP16 或 BF16。残差流为 FP32 时，仅混合分支按 autocast 或下投影权重的精度计算，输出恢复为 FP32。全 FP32 计算请显式选择 `native`。详见[依赖与接口说明](../../hyper_parallel/components/functional/README.md#cann-dependencies-and-errors)。

把 GDN/KDA 模块的 `backend`、`conv_backend` 移到顶层的 `ops.gdn` / `ops.kda` 和 `ops.causal_conv1d`。原 `eager` 对应 `native`，原 `triton` 对应 `triton_ascend`，`ascendc` 保持原名。跨 rank 递推需要在模块上另设 `state_backend: triton` 或 `state_backend: ascendc`。纯 Ulysses 和单卡无需此项。CP 负责交换卷积历史、按文档边界裁剪前缀并传回梯度。Qwen4 Exp 直接构建 GDN 模块。

Attention 公共入口与模块目录使用一致的完整名称：`grouped_query_attention`、`multi_latent_attention`（含 `multi_latent_attention_with_stats`）和 `deepseek_sparse_attention_*`。稀疏注意力配置键为 `deepseek_sparse_attention`，实现位于 [`dsa/sparse_attention.py`](../../hyper_parallel/components/ops/impl/dsa/sparse_attention.py)，原 `dsa_sparse_attention` 配置和入口、`gqa_attention` 和 `mla_attention*` 入口需迁移到对应的新名称。

### 后端依赖与使用限制

- `torch_grouped_mm` 要求 BF16 输入、CUDA compute capability 8.0 或更高，以及 PyTorch 提供的 grouped matmul。`sdpa` 使用 PyTorch 的 `scaled_dot_product_attention`。[Grouped Matmul 实现](../../hyper_parallel/components/ops/impl/grouped_matmul.py) · [Attention 实现](../../hyper_parallel/components/ops/impl/attention.py)
- NPU 上的 `torch_npu`、`cann` 和 `omni` 需要对应的可选扩展和算子符号。`cann` 按变体使用 `cann_ops_transformer`、`torch_npu` 或两者。mHC post 的 CANN/Omni 路径使用 FP16 或 BF16 的子层输出与残差，以及 FP32 的混合系数；FP32 状态需显式配置 `mhc_post: native`，`auto` 不按 dtype 跳过融合实现。`megagate` 需要独立的 HyperMulticore 原生组件，并要求非空的批量输入和 `sqrtsoftplus` 路由打分。[安装指南](../installation.zh.md) · [mHC post 实现](../../hyper_parallel/components/ops/impl/mhc_post.py) · [MoE 路由实现](../../hyper_parallel/components/ops/impl/moe_router.py)
- Omni 需要同时安装 `omni_training_custom_ops` Python 扩展和匹配的训练算子库，并在启动 Python 前加载训练算子 vendor 的环境。仅能 import Python 包不代表 ACLNN 动态库正确。mHC post 的每个 stream 隐藏宽度范围为 `[384, 24576]`。[Omni 构建与安装](../../hyper_parallel/components/modules/README.md#install-custom-operators)
- `triton_ascend` 需要 FLA 0.6.0 和 Triton-Ascend 3.6.0 或更高版本。短卷积使用 FLA 的 `causal_conv1d`。GDN 和 KDA 在本地执行和跨卡状态更新中都会调用 FLA 内核。这三个族的 `ascendc` 需要独立的 `fla_npu.ops.ascendc`，安装 FLA 不会提供这些接口。[KDA 依赖说明](../../hyper_parallel/components/functional/_triton/kimi_delta_attention/KDA_README.md)
- 融合 GDN 要求 chunk size 64、Q/K/V head dim 128、BF16 Q/K/V/beta 和 FP32 gate。融合 KDA 要求 chunk size 64、head dim 128、BF16 Q/K/V 和 `-5 <= lower_bound < 0`；Triton 路径还要求 BF16 gate/beta，AscendC 路径要求 Q/K/V head 数相同。融合短卷积要求非空输入和 dilation 1；AscendC 还要求 kernel width 2/3/4、通道数为 16 的倍数及匹配的 FP16/BF16 输入、权重和可选 bias。[GDN](../../hyper_parallel/components/ops/impl/gdn.py) · [KDA](../../hyper_parallel/components/ops/impl/kda.py) · [短卷积](../../hyper_parallel/components/ops/impl/causal_conv1d.py)
- GDN、KDA 和短卷积的公共接口提供本地零状态计算。跨 rank 递归状态和卷积 halo 仍由原 CP wrapper 管理。[KDA 上下文并行](kda_context_parallel.zh.md) · [GDN 与 KDA 的 TND 路径](linear_attention_tnd_cp.md)
- DeepSeek 稀疏算子的融合限制需按 variant 判断。`compressed_banks/cann` 要求 BF16、D512 和 window 128，TopK 需满足后端的形状约束；A2/A3 在带 compressed TopK 时要求压缩比 4，不支持压缩比 2。`absorbed_with_stats/cann` 优先使用 torch-npu 的 `npu_sparse_flash_attention_grad`，旧版本才依赖扩展的反向接口。在 Packed 稀疏训练和 Dense Warmup 中，Indexer KL 直接返回 CANN 融合算子的损失值和梯度。计算损失值时，算子在取对数前将概率下限设为 `1e-8`，因此极小概率下的损失值可能与 Native 不同。反向梯度仍使用未截断的 Softmax 概率。[稀疏注意力](../../hyper_parallel/components/ops/impl/dsa/sparse_attention.py) · [KL 实现](../../hyper_parallel/components/ops/impl/dsa/indexer_kl.py)
- `moe_token_unpermute` 保留调用者传入的路由权重精度；native 按输入 dtype 的类型提升规则完成加权和累加，最终输出 dtype 与 expert states 一致，NPU 后端直接传入原始权重。需要权重舍入时，在调用前显式使用 `weights.to(states.dtype)`；算子内部不再预先舍入权重。

## 在高性能模块中接入

从 `hyper_parallel.components.ops` 导入对应函数，在 `forward` 里直接调用。模块继续管理权重、投影和 checkpoint 转换。以下片段展示已经接入的 SwiGLU 调用约定：

```python
from hyper_parallel.components.ops import swiglu


def forward(self, x):
    gate_up = self.linear_fc1(x)
    return self.linear_fc2(swiglu(gate_up))
```

兼容的 `functional.sinkhorn_knopps` 和单 Tensor RoPE 入口也读取 `ops` 配置。`use_fused_rotary_pos_emb` 只作为历史参数接收；单 Tensor interleaved RoPE 保留相邻对输出，GQA/MLA 的 BSND 适配返回半带布局。普通 RMSNorm 保持完整归一化/仿射后恢复输入 dtype；Offset 和视觉 RMSNorm 使用 `fp32_affine`，保留原参数及 checkpoint 表示。`functional.mhc_post(..., backend=...)` 调用需迁移为 `ops.set_backends({"mhc_post": ...})`。

## 设置和查询后端

Python 入口在模型构建或编译前设置当前进程的后端，算子按实际输入选型。[配置与查询实现](../../hyper_parallel/components/ops/factory.py)

| 接口 | 语义 |
|------|------|
| `ops.set_backends(selections: Mapping[str, str]) -> None` | 完整替换当前进程配置，并清理解析缓存和使用统计。省略的族统一使用 `auto`。`{}` 恢复所有族的 `auto` 选择。 |
| `ops.get_backends() -> dict[str, str]` | 返回显式配置的独立副本，缺省的族以字典中缺少该键表示。 |
| `ops.used_backends() -> tuple[tuple[str, str, str], ...]` | 返回当前配置生效后成功选用的 `(op, variant, backend)` 三元组，结果去重。查询保留累计记录。 |

配置无效时抛出 `ValueError`，原配置、缓存和使用统计继续有效。输入字典及查询副本可独立修改。

```python
import torch

from hyper_parallel.components.ops import ops, swiglu

ops.set_backends({"swiglu": "native"})
x = torch.randn(2, 8, requires_grad=True)
output = swiglu(x)
output.sum().backward()

print(ops.get_backends())    # {'swiglu': 'native'}
print(ops.used_backends())   # (('swiglu', 'standard', 'native'),)
```

在 `torchrun` 的每个 worker 中执行 `ops.set_backends(config.get("ops", {}))`。一次完整的前向、反向及 checkpoint 重计算使用同一配置。顺序 A/B 在当前执行完成后设置下一份配置，同进程内所有模型会使用新配置。并发运行不同后端配置可使用独立进程。

`torch.compile` 在捕获时对配置状态建立 guard，切换配置后的调用匹配新配置。CUDA/NPU 静态图在切换后重新捕获。

## 在第三方训练框架中使用

在 Transformers、TorchTitan 或自定义训练程序的每个 worker 中设置进程配置，用户自己的计算代码可以直接调用公共算子，无需包裹训练流程。以下 CPU 示例验证这一独立入口：

```python
import torch

from hyper_parallel.components.ops import ops, rms_norm

ops.set_backends({"rms_norm": "native"})
hidden_states = torch.randn(2, 8, requires_grad=True)
weight = torch.ones(8, requires_grad=True)
output = rms_norm(hidden_states, weight, eps=1e-6)
output.sum().backward()
print(ops.used_backends())
```

第三方 step-end callback 可以读取 `ops.used_backends()`。请在首步前反向完成后检查实际命中，并单独验证整网训练。

## 注册新算子族或后端

完整开发流程、两层精度基线、测试接入和交付标准见 [OpSelect 算子开发流程与验收标准](../contributing/op_select_development.zh.md)。下面介绍注册接口与目录约定。

1. **从参考实现确定契约。** 在 `components/ops/impl/` 的算子族模块中同时维护契约与实现。独立族使用 `<配置键>.py`；共享布局和实现逻辑的关联族可归入领域子包，例如 `dsa/`。配置键由 `OpSpec` 定义，不随内部路径改变。公共参数类型随领域包维护，由 ops 包入口导出；内部辅助模块不供 functional/module 直接导入。用 `Protocol` 描述参考实现所需的入参、返回值和梯度语义，用 `OpSpec` 指定族名和变体名。同族可以有多个变体。内核专有的参数由实现绑定，例如 Grouped Matmul 的 NPU 分组编码。[Grouped Matmul 契约与适配](../../hyper_parallel/components/ops/impl/grouped_matmul.py)
2. **登记实现。** 用 `register_family` 一次登记族内全部变体，再对每个变体调用 `register_impl`。`load` 是无参加载器，可返回函数、实现了 `__call__` 的对象或 `nn.Module`。可在实现内部封装 `torch.autograd.Function` 来定义反向。训练参数由模型模块持有，在调用时传入。不登记基于 Tensor 的兼容性回调。公共入口检查通用契约，所选后端检查其特有限制；dtype、shape 和布局不参与选型或缓存 key。可选包或算子缺失时，加载器使用 `ImplementationUnavailable` 告知自动选择继续检查下一候选。[注册接口](../../hyper_parallel/components/ops/registry.py) · [依赖检查](../../hyper_parallel/components/ops/_dependency.py)
3. **设置默认顺序并导出。** 新族在 `catalog.py` 中组装，目录封存前用 `auto_policy.py` 的 `set_auto_order` 设置每个变体和设备的默认顺序。在族文件中显式定义公共函数，再在 `ops/__init__.py` 中显式导入并加入 `__all__`。注册表只管理后端契约和实现，不生成公共函数。只新增同一变体的后端时，复用现有入口。[包入口](../../hyper_parallel/components/ops/__init__.py) · [自动选择策略](../../hyper_parallel/components/ops/auto_policy.py)
4. **验证前向、反向和选型。** 用相同输入对比融合与参考实现的结果和梯度，覆盖相关 dtype、布局和边界输入，再通过一个实际模块调用检查配置与首步输出。

以 SwiGLU 为例，`impl/swiglu.py` 同时登记两个变体。以下片段展示 `standard` 变体的实现登记、默认顺序和包入口。[SwiGLU 完整注册](../../hyper_parallel/components/ops/impl/swiglu.py)

```python
# impl/swiglu.py 中的契约
class SwiGLUFn(Protocol):
    """将 Gate/Up 投影均分，计算 SiLU(Gate) * Up；投影权重由调用者管理。"""

    def __call__(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """沿 dim 均分 Gate 和 Up，返回 SiLU(Gate) * Up。

        Args:
            x: 沿 dim 拼接的 Gate/Up 投影，该维度长度须为偶数。
            dim: 拼接投影所在维度。

        Returns:
            dim 维度减半的激活结果。
        """


SWIGLU = OpSpec[SwiGLUFn](config_key="swiglu")

# Public dispatcher in impl/swiglu.py (full docstring omitted here)
def swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Split packed projections and compute SiLU(gate) * up."""
    operation = _select_for_call(SWIGLU, device=x.device)
    return operation(x, dim)

# impl/swiglu.py 中的注册函数
registry.register_family("swiglu", specs=(SWIGLU, SWIGLU_CLAMPED))
registry.register_impl(SWIGLU, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
registry.register_impl(SWIGLU, name="torch_npu", devices=("npu",), load=_load_npu)
# 同一注册函数继续登记 SWIGLU_CLAMPED 的实现。

# auto_policy.py
registry.set_auto_order(SWIGLU, device="npu", candidates=("torch_npu",))
registry.set_auto_order(SWIGLU, device="cuda", candidates=("native",))
registry.set_auto_order(SWIGLU, device="cpu", candidates=("native",))

# Explicit export in ops/__init__.py
from .impl.swiglu import swiglu

# Call sites
from hyper_parallel.components.ops import swiglu
```

Protocol 描述后端实现接收的参数、返回值和实现语义。公共函数独立维护完整的类型标注和 Google 风格 docstring，说明算法、公共参数、形状、布局、精度和返回值。两者签名可能不同，例如 Attention 的公共入口接收 module，后端契约接收已解析的 causal、scale 等参数。

Protocol 用于表达后端类型契约，当前没有强制的静态类型检查门禁。注册器和选择器的 callable 检查不校验完整签名、Tensor 形状或梯度；这些约束由公共入口和契约测试验证。

公共函数调用 `factory._select_for_call(spec, device=execution_device)`，执行设备由算子语义明确指定，例如 `x.device` 或 `query.device`；第一个公共参数可以是 module 或 Python 标量。缓存 key 为 `(family, variant, selection, device)`，不保存 Tensor、dtype、shape 或排除候选。每次读取配置，配置替换时清空缓存。输入验证在每次实际执行中生效，不因缓存命中而跳过。`registry.py` 持有共享实例，`catalog.py` 组装并封存，factory 不导入 catalog，避免循环依赖。

IDE 补全、参数提示、跳转和文档直接来自公共函数源码及 `ops/__init__.py` 中的显式导入。新增或删除接口时，同步修改族文件、包导入和 `__all__`，并运行公共 API 和相关算子测试。保留并打包 `py.typed`，不再生成或维护 `.pyi`，构建和 CI 无需执行接口生成步骤。

## Qwen 门控残差与池化稀疏训练

GR 复用公共 `GatedResidual` 模块，使用 `ops.gated_residual` 配置。`pooled_indexer`、
`block_sparse_attention` / `block_sparse_mla`、`pooled_indexer_kl` 分别负责池化选路、主 attention 和 student KL。
GLM 的共享 D512 KV 使用 `block_sparse_mla`；QSA 的独立 K/V 使用 `block_sparse_attention`。两者均保留 `native` 参考。
上述四个池化稀疏算子族的 `auto` 默认选择 `native`，安装配套官方算子后可显式选择 `cann`。

混合模型配置显式选择 GR、KDA/GDN 与 mHC 的融合后端；单独配置 sparse attention 不会自动切换这些模块。
融合路径的浮点结果不要求逐 bit 一致，正式使用前仍需按目标模型、形状和并行组合验收。
QSA/KPool 的模型接入与输入范围分别见
[QSA](../../hyper_parallel/components/modules/attention/qwen_sparse_attention/README.md) 和
[KPool](../../hyper_parallel/components/modules/attention/kpool_sparse_attention/README.md)。

### MoE 调用点迁移

`GroupedExperts` 的本地、EP 和 MoonEP 阶段通过公共 ops 执行分组乘法与 token 重排/还原。
SharedExpert 的 SwiGLU 和 MegaGate 的 `deepseek_v41` 路由也读取进程级配置，参数所有权和 checkpoint 键保持原样。
原 `functional.grouped_matmul`、`functional.npu_grouped_swiglu` 和两个 token 排列包装已删除；
改用 `components.ops`。`moe_token_permute` 返回 `(states, order, slot_positions)`，两个映射均为 int64，
`moe_token_unpermute` 必须提供 `[tokens, top_k]` 概率。不同后端可混用同一 slot 映射。
标准 grouped matmul 仅接受无 bias 的专家分组及累计结束位置；bias、`main_grad`、
非标准 grouping 的 NPU 专用桥仍属于 ops 实现内部，不属于公共选型契约。
旧 EP 执行器的 `use_grouped_gemm` 保留逐专家与整组计算的算法选择；token 排列的 fused 开关已删除。
使用 `MegaGateModule` 时，非 `sqrtsoftplus`、空输入等不满足 MegaGate 内核契约的场景应显式配置
`moe_router: native`，执行错误不会回退。量化专家与 MegaMoE 仍使用各自的实现。
