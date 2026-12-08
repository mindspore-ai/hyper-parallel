# DeepSeek Sparse Attention

`DeepseekSparseAttention` 提供 DeepSeek-V3.2 的稀疏注意力，使用 Indexer 为每个 query
选择参与计算的 key。训练配方通过替换完整的注意力模块接入，支持单卡和 KV AllGather 上下文并行。

## YAML 配置

下面是 TP1、CP2 的配置片段，合入已有模型训练配方；完整示例见
[V3.2 并行配方](../../../../models/deepseek_v32/recipes/train_parallel_offline.yaml)。

```yaml
accelerator:
  tp_size: 1
  cp_size: 2
  sequence_parallel: false

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.DeepseekSparseAttention
        kv_cp_size: 2
        kv_cp_strategy: allgather
        cp_comm_overlap: true
```

CP 的三个配置参数写在 `replace.implementation` 下：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `kv_cp_size` | `1` | 上下文并行大小，与 `accelerator.cp_size` 保持一致；1 表示不开启 CP。 |
| `kv_cp_strategy` | `allgather` | KV 通信策略，当前仅支持 `allgather`。 |
| `cp_comm_overlap` | `false` | 是否启用异步 KV 收集。 |

TP 度和总 CP 度仍写在 `accelerator` 中，改 `accelerator.cp_size` 时须同步改 `kv_cp_size`。
`*.self_attn` 匹配完整的注意力模块，框架自动选择本地或上下文并行实现；
通用规则见 [Attention YAML 配置通用规则](../README.MD#yaml-配置通用规则)。

## 参数切分：sparse_attention_sharding

[`sparse_attention_sharding`](deepseek_sparse_attention_family.py) 声明参数和输入输出的并行布局。
下面是 TP > 1 时的参数切分方式，线性层权重的形状为 `[输出维, 输入维]`：

| 参数 | TP 布局 | 切分方式 |
| --- | --- | --- |
| `q_b_proj`、`kv_b_proj` | `Shard(0)` | 按输出维切分，每张卡负责部分主注意力头；若有 bias 则同样切分 |
| `o_proj.weight` | `Shard(1)` | 按输入维切分，与本卡负责的注意力头对应 |
| `o_proj.bias`（若有） | `Replicate()` | 在 TP 组内复制 |
| `linear_qkv`、`q_a_layernorm`、`kv_a_layernorm` 的全部参数 | `Replicate()` | 低秩投影和归一化保持完整 |
| `indexer.wq_b`、`indexer.wk`、`indexer.k_norm`、`indexer.weights_proj` 的全部参数 | `Replicate()` | Indexer 在 TP 组内复制，保留完整的 Indexer 头 |

CP 按序列维切分输入和输出，不切分参数。例如 TP2 × CP2 时，每张卡负责一半主注意力头和
一半 query token，Indexer 仍保留完整的头数。TP1 时所有参数都不做 TP 切分。

表中描述的是计算布局；启用 FSDP 后，参数的存储分片仍由 FSDP 管理。

## 主干跨层 IndexShare

IndexShare 在同一次模型前向中复用主干层的 Indexer 选择结果。每组的 Full 层计算 Indexer 投影和 Top-K，
后续 Shared 层使用同一组的 Top-K，因此只在 Full 层创建 Indexer 参数。每层都计算自己的主注意力 Q、KV、
注意力权重及输出投影。未配置共享时，各层运行独立的 Indexer。

### 配置与模型接入

接入方可用角色列表或周期配置生成每层的共享计划。下面是模型构建器处理的配置示例。

```yaml
dsa_index_topk_freq: 4
dsa_index_share_loss: served
```

频率 `4`、偏移 `0` 时，每组按 `[full, shared, shared, shared]` 排列。角色列表可指定不等长的组，
例如六层模型可配置 `[full, shared, shared, full, shared, full]`。每个 `full` 开始一个新组。

| 模型 config 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `dsa_indexer_types` / `indexer_types` | 未设置 | 角色列表长度须等于 `num_hidden_layers`，首项须为 `full`，其余项为 `full` 或 `shared` |
| `dsa_index_topk_freq` / `index_topk_freq` | 周期模式下为 `4` | 相邻 Full 层的周期长度，须为正整数。设为 `1` 时各层均为 Full |
| `dsa_index_skip_topk_offset` / `index_skip_topk_offset` | 周期模式下为 `0` | 周期偏移，须为非负整数。例如频率 `4`、偏移 `3` 时，Full 层位于 `0、1、2、6、10…` |
| `dsa_index_share_loss` | `served` | `served` 使用组内各层的 teacher，`leader` 仅使用 Full 层的 teacher |

显式角色列表优先于周期配置。同一设置同时提供两种字段时，非空的 `dsa_` 字段优先。频率或偏移任一项
显式配置即可选择周期模式。

Attention 初始化时根据模型配置和全局层号确定本层的 Full/Shared 角色、Indexer 参数归属和 KL 系数。
启用共享的模型前向从 `index_state = None` 开始，逐层读取并传递状态。Full 层产生新状态，
Shared 层返回同一个状态。

```python
from hyper_parallel.components.modules import DeepseekSparseAttention

attentions = [
    DeepseekSparseAttention(config=config, layer_idx=layer_idx)
    for layer_idx in range(config.num_hidden_layers)
]
```

启用共享时，attention 接收 `index_state` 并返回 `(output, None, index_state)`。普通组件构建
保持 `(output, None)`。当前交付 DSA 组件接口，GLM-5.2 的模型接入将在后续适配中使用该接口。

### KL 监督与 dense warm-up

Top-K 从计算图分离。`served` 将 `dsa_loss_coeff` 按实际组大小分摊到每层，最后一组也使用实际层数。
每层用自身注意力作为 teacher，对 Full 层保留计算图的 Indexer 投影计算 KL，梯度回到该 Full 层的 Indexer。
`leader` 由 Full 层独立使用完整的 loss 系数，Shared 层的 Indexer loss 系数为零。
评估模式、冻结 DSA 或有效系数为零时，跳过 Indexer KL。

Dense warm-up 中，各层计算自己的 dense attention，组内跳过 Top-K 选择。`served` 继续复用 Full 层的
Indexer 投影。仅当本层有效 KL 系数非零时，dense 路径才准备 FlashAttention 的 softmax max/sum。

### 并行、权重与验证范围

- CP 下，Full 层 gather Indexer Key、主注意力 latent KV 和 RoPE Key。Shared 层仍 gather 自己的后两路
  张量，并消费本 rank 的 Top-K 行。组内各层须使用相同的 query 切分、packed 文档边界、key 顺序、
  `index_topk` 和 dense/sparse 阶段。
- 共享组须位于同一流水线 stage。启用 activation checkpoint 时，使用 `use_reentrant=False`，将本次
  forward 的状态作为显式参数交给重计算。
- 共享配置决定参数树。加载全 Full 的 HF 权重时，Shared 层原有的 `indexer.*` 权重不再有目标参数。
  Shared 布局保存的 checkpoint 缺少相应权重，恢复训练须保持相同的角色配置。
- 主干共享支持训练时的 Local 和 CP 路径。Top-K offload 和推理 KV cache 属于独立的执行场景。
- [单元测试](../../../../../tests/ut/components/modules/test_dsa_indexer_share.py)覆盖默认兼容性、Top-K 复用、
  参数归属、loss 系数、forward 状态隔离、重计算前向和梯度，以及模拟 CP gather。真实多卡 CP 数值与吞吐需在目标环境验证。
