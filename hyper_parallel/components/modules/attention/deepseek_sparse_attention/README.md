# DeepSeek Sparse Attention

`DeepseekSparseAttention` 提供 DeepSeek-V3.2 的稀疏注意力，使用 Indexer 为每个 query
选择参与计算的 key。训练配方通过替换完整的注意力模块接入，支持单卡、KV AllGather 和按文档因果前缀分发的 AllToAllV 上下文并行。
DSA 与 CSA2 共用任务分配、Index K 路由、普通 TND 选择打包和低秩 qr 分发；模型数学分别保留。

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

配置参数写在 HF 整模块替换的 `replace.implementation` 下；原生模型也可直接调用
`DeepseekSparseAttention(config=..., mesh=..., ...)` 模块族工厂，不需要方法替换。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `kv_cp_size` | `1` | 与作业 CP 大小一致。 |
| `kv_cp_strategy` | `allgather` | 保留旧配置兼容；实际 bank 传输由下面两个参数独立决定。 |
| `main_kv_comm` | `all_gather` | 主 latent KV 和 RoPE K：`all_gather` / `all_to_all_v`。 |
| `index_k_comm` | `all_gather` | Index K：`all_gather` / `all_to_all_v`。 |
| `indexer_load_balance` | `none` | 只均衡无梯度的选择计算：`none` / `zigzag` / `greedy` / `hybrid`。 |
| `indexer_balance_block_size` | 未填 | greedy/hybrid 默认 2048；none/zigzag 不应显式填写。 |
| `indexer_zigzag_min_length` | 未填 | hybrid 必填的原文档长度阈值；其他模式不填。 |
| `exclude_indexer_recompute` | `false` | 在 HyperParallel 重计算中复用本次调用的 TopK ID 或 dense 学生统计量。 |
| `cp_comm_overlap` | `false` | 开启时允许 worker 投影、LI 与 bank 传输重叠；关闭时先消费 bank，再计算。 |

例如，在上面的 TP1/CP2 attention 配置中加入：

```yaml
        main_kv_comm: all_to_all_v
        index_k_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
```

zigzag、greedy 和 hybrid 都为每个 worker 分配恰好 `local_tokens` 个真实查询，
使一次 worker 投影与 owner 投影的行数一致。hybrid 先预留长文档的等长头尾对。
greedy 和 hybrid 把待分配文档的开头余数和短文档按长度降序拼成等长块，
跨文档的块仍逐段保留文档边界。每卡分到相同数量的完整块。
若完整块数不足以再分一轮，预留相应数量的高成本块，与零散尾行一起拼接后按行均分。
不同 worker 的可见 K 长度、片段数和远端收发量仍可能不同。
TopK 回传保留算子给出的槽位顺序。分段变化时，分数相等或极接近的候选可能换序或跨过选取边界。
需要逐位对照时，应从相同初始状态、输入和确定性级别出发，在目标算子版本上逐项检查
TopK、梯度和优化器状态。普通确定性和 Torch-NPU Level 3 可能产生不同的选点。

这些高级 CP 选项当前要求 TP1、CP>1、eager、物理输入 `[1, local_tokens, hidden]`。
普通 AG 路径保留 `[B, local_tokens, hidden]`；若逻辑 batch 大于 1，应先使用经过联合验证的
CP 前展平数据入口，不能仅在本地 attention 内 reshape 来替代全局文档规划。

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
| `indexer.index_kpool_compress_gate`、`indexer.index_kpool_compress_ape` | `Replicate()` | 启用 KPool 时，随 Indexer 在 TP 组内复制 |

CP 按序列维切分输入和输出，不切分参数。例如 TP2 × CP2 时，每张卡负责一半主注意力头和
一半 query token，Indexer 仍保留完整的头数。TP1 时所有参数都不做 TP 切分。

表中描述的是计算布局；启用 FSDP 后，参数的存储分片仍由 FSDP 管理。

## 前向、梯度与公共计划

1. `preflight_attention` 将完整文档边界与本 rank 的 Q 相交，生成原 owner 的因果 K 前缀。
   同一文档跨原 batch 行时保留重复前缀，反向仍累加所有贡献。
2. `prepare_attention_inputs` 生成主 Q/latent KV/RoPE K，以及可微的 owner Index K/weights。
   sparse 均衡且开启 overlap 时，owner Index Q 的投影与 RoPE 留到 TopK 返回提交之后；其他路径在此完成。
3. CP 成员借用 `CPBatchPlan(ratios=(1,), windows=())`：公共模块负责文档路由、任务分配、pack 缓存；
   不重复实现 CSA2 的规划，不引入 CSA2 的压缩或 SWA；DSA 的 Full/Shared 角色沿用主干实现。
4. 均衡开启时，`launch_indexer_inputs` 发送 detached qr、weights 和原位置 cos/sin；worker 重投影 Q，
   用 `packed_lightning_indexer` 选择，`launch_result` 返回 TopK。等 dtype 字段共用一次输入传输，
   不同 dtype 保留各自精度。TopK 保持文档内 ID、原槽位和 `-1`，不额外排序。
5. Index K A2AV 合并 worker 与 owner 的请求；worker 只读无梯度 bank，KL 保留 owner 的可微前缀。
   main KV 按 owner 文档前缀发送。两个路由独立，不能用 worker 的分配替代主 attention 布局。
   main KV 和未均衡 Index K 使用公共可微 A2AV；均衡 Index K 才使用 owner KL 区间的受限反向。
6. SFA 与 teacher/KL 复用连续主 Q/RoPE Q；DSA 消费端不再产生随后被切掉的零 padding 尾部。
   公共 `dsa_sparse_attention` 接口仍默认保留旧输出宽度。
7. backward 由现有通信 autograd 实现反向传输和多源 SUM。SFA 优先使用支持 `value=None` 的
   TorchNPU 或扩展接口，直接返回合并的 dK，避免分别转低精度再相加。BF16 舍入可能与旧求和不同。
   单独使用 SFA 时，若 TorchNPU 要求显式 V 且未安装扩展，则保留传两份 K 并相加 dK、dV 的路径。
   完整 DSA 的 Lightning Indexer 仍依赖扩展。

`cp_comm_overlap=True` 当前提交顺序是输入分发 → Index K → main KV → LI 后 TopK 返回。
worker 投影可覆盖 Index K 等待，LI 可覆盖 main KV；TopK 返回提交后，执行 owner Index Q 投影、
RoPE 和主 Q 布局整理，再等待使用这些通信结果。owner Index Q 仍参与 KL 梯度，worker 选择仍为
无梯度计算；二者的投影形状和数学不变，参数调用保留在同一次 attention/FSDP/重计算边界内。
**同组 main KV 尚未完成时，TopK 仍可能排队。** 此开关不等于所有通信已隐藏，也没有新增反向
launch/wait 调度。latent KV 与 RoPE K 复用同一份路由，分别通信，避免拼接和拆分后的连续化复制。

dense warm-up 不执行 worker LI/TopK，自动使用有效 `mode="none"` 的计划；主 KV 和 Index K
的传输选项仍生效。切到 sparse 后恢复配置的选择策略。dense KL 本身的均衡不在此次功能中。

`packed_document_plan` 在 CPU 上根据全局文档边界和本 rank 的分片计算 Q 交集与因果 K 前缀。
它按边界、批大小、分片长度和 CP 拓扑缓存，文档边界改变时重新计算。
不可变 `CPBatchPlan` 仅含主机端文档与路由，可跨层复用；调用者可通过 `cp_batch_plan` 传入。
模块校验完整长度、CP size/rank 与选项，拒绝过期计划。长度 tensor 的有界缓存按完整端点、设备和
创建 stream 区分，并兼容 inference 后训练。这里未接入 Trainer 预取，不保存训练激活，也不改变
数据迭代器和断点续训游标。

## Indexer 重计算

在 attention 的 `implementation` 下设置 `exclude_indexer_recompute: true`，并使用 HyperParallel
的 eager checkpoint。这个选项本身不会启用重计算。所有 CP rank 应使用相同配置。

- 稀疏训练按本次调用保存原 query 顺序的 int32 TopK ID。重放跳过 LI，开启均衡时也跳过
  worker 输入分发、重投影和结果回传。异步句柄和 worker 激活不跨重放复用。
- 均衡且 `index_k_comm: all_to_all_v` 时，首次前向发送选择和 KL 所需前缀的并集，
  重放只发送原 query 所在 rank 的 KL 前缀。原有可微梯度路径和累加精度保持不变。
  `all_gather` 的通信范围不变。owner 学生投影、主 attention 和 KL 仍参与重计算。
- Dense warm-up 仅复用本层学生分数的 FP32 最大值和指数和。不同层的主 attention 和 teacher 仍独立计算。

以每卡 8192 个 query、TopK 2048 为例，每个独立选择保留 64 MiB 的 ID，
dense 单个 Index K 头的统计量合计 64 KiB。按同时在内存中的层和 micro-batch 估算容量。
默认关闭，普通 Torch checkpoint 不会复用这些结果。

## 验证边界

CPU/Gloo 可验证路由、ID、空 worker、共享前缀梯度及重计算。它不能验收原生 LI、SFA tiling、
HCCL 掩盖或 FSDP 的硬件性能。切换 AG/A2AV 或共享 KV 归约时，应同时对照 FP32 参考与训练指标，
不要通过降低累加精度来复刻 BF16 通信的舍入。算子依赖见
[functional README](../../../functional/README.md#deepseek-v32-dsa)。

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

- CP 下，Full 层按配置交换 Indexer Key、主注意力 latent KV 和 RoPE Key。Shared 层仅交换自己的后两路
  张量，并消费本 rank 的 Top-K 行。组内各层须使用相同的 query 切分、packed 文档边界、key 顺序、
  `index_topk` 和 dense/sparse 阶段。均衡仅发生在 Full 层，Shared 层不重复投影、分发或调用 LI。
- 共享组须位于同一流水线 stage。启用 activation checkpoint 时，使用 `use_reentrant=False`，将本次
  forward 的状态作为显式参数交给重计算。
- 共享配置决定参数树。加载全 Full 的 HF 权重时，Shared 层原有的 `indexer.*` 权重不再有目标参数。
  Shared 布局保存的 checkpoint 缺少相应权重，恢复训练须保持相同的角色配置。
- 主干共享支持训练时的 Local 和 CP 路径。Top-K offload 和推理 KV cache 属于独立的执行场景。
- [单元测试](../../../../../tests/ut/components/modules/test_dsa_indexer_share.py)覆盖默认兼容性、Top-K 复用、
  参数归属、loss 系数、forward 状态隔离、重计算前向和梯度，以及模拟 CP gather。真实多卡 CP 数值与吞吐需在目标环境验证。

## MTP 的参数、Top-K 和 KV 共享

每个预测步都使用前一步的 hidden states 和当前步的未来 token。模型适配器把以下字段放入模型配置，
将逻辑步数和参数共享开关传给 `build_mtp`，并用同一份配置构造各层 DSA。

```yaml
mtp_num_layers: 5
mtp_share_parameters: true
mtp_dsa_indexer_types: [full, shared, full, shared, shared]
mtp_share_kv_cache: false
dsa_index_share_loss: served
```

| 配置 | 默认值 | 行为 |
| --- | --- | --- |
| `mtp_num_layers` | 未设置 | 逻辑预测步数。DSA 检查列表长度时也可读取 `num_nextn_predict_layers` |
| `mtp_share_parameters` | `false` | 开启时只构造 `layers.0`，重复使用它的三个 norm、融合投影和完整 decoder |
| `mtp_dsa_indexer_types` | 每步 Full | 每个逻辑步填写 `full` 或 `shared`，首步须为 Full。独立于主干配置 |
| `mtp_share_kv_cache` | `false` | 显式分组时要求共享参数且至少有一个 Shared。只保存组内后续步需要的 KV |
| `dsa_index_share_loss` | `served` | 显式分组时沿用主干的 `served` 或 `leader` 策略 |

示例的生产者步号为 `[0, 0, 2, 2, 2]`。两个 Full 分别负责 2 步和 3 步。
`served` 将各组的 KL 系数分别除以 2 和 3，各步用自己的注意力监督本组 Full 的 Indexer。
`leader` 仅在每组 Full 计算 KL。只含 Full 的配置和无共享的 DSA 一样返回 `(output, None)`。

| 模式 | Shared 的计算和梯度 |
| --- | --- |
| 独立计算 | 不设共享角色或全部填写 Full。各步独立生成 Top-K、KV 和 attention |
| 只共享 Top-K | 跳过 Indexer，沿用组内相同行的索引。当前步仍投影 KV、应用 RoPE、执行 CP 交换 |
| 同时共享 Top-K 和 KV | 只投影 Q 并应用 Query RoPE，复用 Full 在 CP 交换后保存的 KV。注意力梯度通过 KV 回到 Full |

标准 DSA 的 KV 为 `(latent_kv, key_rope)`。显式分组的 dense warm-up 不选 Top-K，复用 Indexer 的
投影和配置要求的 KV。每步仍有自己的 Query 和 teacher。Top-K 是离散选择，复用它不会保证与每步
独立选路得到相同的结果。跨步 KV 仅在当前 forward 内有效，不支持推理解码缓存。

### 兼容旧配置

省略 `mtp_dsa_indexer_types` 且设置 `index_share_for_mtp_iteration: true` 时，保留原有单组行为和参数树。
稀疏阶段默认复用 Step 0 的 Top-K 和 KV，仅由 Step 0 计算 KL。可显式设 `mtp_share_kv_cache: false`
切换为只共享 Top-K。旧模式允许独立参数，dense warm-up 各步独立计算。显式角色列表优先于旧开关。

### 适配器和权重

```python
from hyper_parallel.components.modules import DeepseekSparseAttention, MTPLayer, build_mtp

def make_layer(step):
    attention = DeepseekSparseAttention(
        config=config, layer_idx=config.num_hidden_layers + step, kv_cp_size=cp_size,
    )
    return MTPLayer(config.hidden_size, make_decoder(attention))

mtp = build_mtp(
    config.mtp_num_layers, layer_factory=make_layer,
    mtp_share_parameters=config.mtp_share_parameters,
)
```

`make_decoder` 由模型实现。decoder 接收可选的 `index_state=None` 和 `mtp_step=None`，透传给 attention。
有共享组时 DSA 返回 `(output, None, state)`，decoder 执行残差与 FFN 后返回 `(hidden_states, state)`。
无共享时 decoder 只返回 hidden states。MTP 循环每次 forward 从空状态开始，保留每步返回的新状态。
重复调用同一个物理层时，首步使用构造时的层号，后续携带状态的调用用 `mtp_step` 指定逻辑步号。
遇到 Full 时刷新状态，旧组不参与新组的计算。

独立参数模式为各个物理层分别保存权重，显式 Shared 层省去 `indexer.*`。共享参数模式只有
`layers.0.*`，所有逻辑步的梯度累积到该层。FSDP 和重计算按物理层配置，输入和监督按逻辑步数准备。
从旧版独立层切换到共享参数时，适配器需明确选取一份层权重并转换 checkpoint，组件不会自动合并多份权重。

### 定长输入与重计算

模型适配器在每次 MTP 前向开始前调用 [prepare_mtp_inputs](../../common/mtp.py)，得到各步定长的
`input_ids`、`decoder_kwargs` 和可选的 `targets`。主干的 `shift_labels` 已在全局序列上对齐到下一 token。
共享路径下每个 depth 的输入均为本地 `[B, S]`。普通 MTP 仍可传入一个完整的 ID 张量，沿用逐步裁剪。

```python
from hyper_parallel.components.modules import prepare_mtp_inputs

prepared = prepare_mtp_inputs(
    input_ids, num_depths=mtp.mtp_num_layers, position_ids=position_ids,
    next_token_labels=shift_labels, document_ends=cu_seq_lens_q[1:],
    token_mask=token_mask, cp_group=cp_group,
)
output = mtp(
    hidden_states, prepared.input_ids, embedding=embedding, head=head,
    decoder_kwargs=prepared.decoder_kwargs,
)
```

- `document_ends` 为全局累计物理文档端点，每个 batch 行都要结束一个文档。省略时每行视作一篇文档。
  CP 使用连续等长分片，同组各 rank 传入相同种类的字段和相同深度。准备阶段将所有 depth 需要的
  token 字段合成一批 P2P 请求，从右侧分片预取 D 个位置。同时传入标签和 padding mask 时多取一个位置，
  检查最后一个目标是否有效。若分片较短则从多个右侧 rank 分段取值。各步沿用相同的 `actual_seq_len`。
- 文档尾有 padding 时传入真实 token 的布尔 `token_mask`。decoder 将移位后的 `position_ids` 用于 RoPE，
  将 `token_mask`、`sequence_ids` 和 `num_sequences` 传给支持 mask 的 MoE，排除占位行的负载统计和均衡损失。
  文档末尾的真实 token 可以作为输入，此时没有后续目标，只有 loss 屏蔽该位置。
- `prepared.targets` 已逐步对齐，忽略位默认为 `-100`。完整词表可调用
  `compute_mtp_loss(output.logits, shift_labels, per_depth_targets=prepared.targets)`，分布式归约由适配器处理。
- 通过 HP 的 `activation_checkpoint` 配置对各 `MTPLayer` 做非重入重计算。输入准备放在重计算区间外，
  每组 Full 的状态作为后续步的显式输入保留到反向。重放 Full 可能再次执行 DSA 的 KV gather。

当模型中的两个 MTP 层分别位于 `model.mtp.layers.0` 和 `model.mtp.layers.1` 时，配置示例如下。

```yaml
activation_checkpoint:
  mode: selective
  selective:
    recompute:
      - model.mtp.layers.0
      - model.mtp.layers.1
```

## KPool 与 IndexShare 组合使用

在模型配置中设置 `index_kpool`，即可让 [DSA](deepseek_sparse_attention.py) 按块选择索引。
省略该字段时沿用逐 token 选路。两种选路都由同一个模块族根据 CP 度选择
`DeepseekSparseAttentionModule` 或 `CPDeepseekSparseAttentionModule`，沿用融合投影 `linear_qkv`、
位置编码、IndexShare 分组和输出投影。

下面的配置同时启用主干和 MTP 的分组共享。只需将 `mtp_share_kv_cache` 改为 `false`，
MTP Shared 步就会沿用相同块号，重新生成本步 KV。也可以去掉两份角色列表，独立执行 KPool。

```yaml
num_hidden_layers: 4
index_kpool: 64
index_kpool_always_select_tail: true
index_topk: 4096
dsa_indexer_types: [full, shared, full, shared]
dsa_index_share_loss: served
mtp_num_layers: 5
mtp_share_parameters: true
mtp_dsa_indexer_types: [full, shared, full, shared, shared]
mtp_share_kv_cache: true
```

- Full 用 gate 和块内位置参数池化 Indexer K，每份文档从首 token 重新分块。预算 `index_topk` 必须是
  `index_kpool` 的正整数倍。示例中每个 query 最多选择 64 个完整块，另加至多 63 个可见尾部 token。
- `IndexShareState.topk` 保存文档内的块号，`pool_size` 标明块长。Shared 直接复用块号，跳过 Indexer
  投影、池化和选块。`served` 复用 Full 的可求导投影，按组内各层的注意力计算分块 KL。
- 主注意力从原始 token KV 读取值。支持 NoPE 和 DSA 的 RoPE 配置，旋转通道参与 QK 打分。
  MTP 共享 KV 时沿用 `(latent_kv, key_rope)`，NoPE 的 `key_rope` 最后一维为零。
- [CP 成员](cp_deepseek_sparse_attention.py) 按块末 token 的归属分配池化工作，先交换跨 rank 的块边界。
  Full 联合收集主 KV 和池化 K，Shared 只收集本步需要的主 KV。打开 `cp_comm_overlap` 可在等待收集期间
  计算 Q 与 K 上投影权重的乘积。Packed CP 要求文档不跨 batch 行。
- KPool 的 CP 联合收集使用默认的 `main_kv_comm: all_gather`、`index_k_comm: all_gather` 和
  `indexer_load_balance: none`。逐 token 的负载均衡和 `all_to_all_v` 路由不适用于池化块。
  开启 `exclude_indexer_recompute` 后，重计算复用本次 Full 的块号，KL 所需的投影仍会重算。
- KPool 支持零 dropout 的稀疏训练，要求始终选择可见尾部，暂不支持 dense warm-up 和推理缓存。
  通过 `pooled_indexer`、`block_sparse_mla` 和 `pooled_indexer_kl` 设置算子后端。
- 原 [KPoolSparseAttention](../kpool_sparse_attention/README.md) 继续使用独立的 GLM 接口。
  DSA 可从具有池化参数和独立 Q、KV 降维投影的兼容源模块转换，构造时融合两份降维权重。
  普通逐 token DSA 权重不含池化参数，切换配置时需提供 gate 和块内位置权重。
