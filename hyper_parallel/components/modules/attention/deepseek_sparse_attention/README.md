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
| `main_kv_comm_fusion` | `false` | 将同路由、同 dtype 的 latent KV 和 RoPE K 拼成一次通信。接收后恢复连续字段。 |
| `indexer_load_balance` | `none` | 只均衡无梯度的选择计算：`none` / `zigzag` / `greedy` / `hybrid`。 |
| `indexer_balance_block_size` | 未填 | greedy/hybrid 默认 2048；none/zigzag 不应显式填写。 |
| `indexer_zigzag_min_length` | 未填 | hybrid 必填的原文档长度阈值；其他模式不填。 |
| `cp_comm_overlap` | `false` | 开启时允许 worker 投影、LI 与 bank 传输重叠；关闭时先消费 bank，再计算。 |

例如，在上面的 TP1/CP2 attention 配置中加入：

```yaml
        main_kv_comm: all_to_all_v
        index_k_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
        main_kv_comm_fusion: false
```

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
7. backward 由现有通信 autograd 实现反向传输和多源 SUM。SFA 使用 `value=None` 的原生共享 KV
   梯度接口，返回已合并 dK；避免分别转低精度再相加。数学不变，但 BF16 不承诺与旧求和逐位一致。

`cp_comm_overlap=True` 当前提交顺序是输入分发 → Index K → main KV → LI 后 TopK 返回。
worker 投影可覆盖 Index K 等待，LI 可覆盖 main KV；TopK 返回提交后，执行 owner Index Q 投影、
RoPE 和主 Q 布局整理，再等待使用这些通信结果。owner Index Q 仍参与 KL 梯度，worker 选择仍为
无梯度计算；二者的投影形状和数学不变，参数调用保留在同一次 attention/FSDP/重计算边界内。
**同组 main KV 尚未完成时，TopK 仍可能排队。** 此开关不等于所有通信已隐藏，也没有新增反向
launch/wait 调度。合并 main KV 只减少调用次数，不减少有效字节；是否加速需按文档分布和 CP 度实测。

dense warm-up 不执行 worker LI/TopK，自动使用有效 `mode="none"` 的计划；主 KV 和 Index K
的传输选项仍生效。切到 sparse 后恢复配置的选择策略。dense KL 本身的均衡不在此次功能中。

不可变 `CPBatchPlan` 仅含主机端文档与路由，可跨层复用；调用者可通过 `cp_batch_plan` 传入。
模块校验完整长度、CP size/rank 与选项，拒绝过期计划。长度 tensor 的有界缓存按完整端点、设备和
创建 stream 区分，并兼容 inference 后训练。这里未接入 Trainer 预取，不保存训练激活，也不改变
数据迭代器和断点续训游标。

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
