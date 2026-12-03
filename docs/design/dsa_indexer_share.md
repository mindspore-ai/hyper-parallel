# DSA IndexShare 与 MTP IndexShare/KVShare 设计

本文对应 [GitCode Issue #15](https://gitcode.com/yide12/hyper-parallel/issues/15)，描述当前 Hyper-Parallel 中 DSA 跨层共享和 MTP 跨预测步共享的实现。文档以代码行为为准；Issue 早期版本中关于“复用同一个 MTP layer instance”的描述已经失效。

当前实现有两个独立的共享范围：

- **主干 DSA 层间**：共享一个组内 leader 的 Indexer 投影结果和离散 Top-K。每个层仍使用自己的主注意力 Q、KV、Attention、Value 上投影和输出投影。
- **MTP step 间**：step 0 发布 detached Top-K 和保留梯度图的 KV bank；后续 step 只计算自己的 Query，复用 step 0 的 Top-K 与 KV bank。

MTP 的共享只发生在 forward-local 状态上。每个 MTP depth 都由 factory 构造独立的 `MTPLayer`、decoder、融合层和归一化层；MTP 参数不会因为开启 IndexShare/KVShare 而绑定。模型显式传入的 embedding 和 head 仍可由各 step 共同使用，这属于 MTP 模块外部的模型权重，不是 MTP depth 参数共享。

## 1. DSA 的基础计算

单层 DSA 有两条路径：

1. 主注意力路径通过融合投影生成 Query、低秩 KV 和 RoPE Key；Sparse 阶段只在 Top-K Key 上执行注意力，再使用 Value 上投影和输出投影得到层输出。
2. Indexer 路径对 `hidden_states` 和 Query latent 使用 `detach()` 后的特征，生成 Indexer Query、Indexer Key 和融合权重，经过 Top-K 选择得到离散路由。

训练态的 Indexer KL 使用主注意力统计量作为 detached Teacher。Indexer 学生投影本身保留计算图，因此 KL 梯度可以更新 Indexer 参数；主干输入和 Teacher 不接收这条辅助损失的梯度。Dense warm-up 时跳过 Sparse Top-K，使用 dense attention 路径，但仍沿用 Indexer 的辅助损失接口。

Context Parallel（CP）下，Local/CP DSA 模块需要收集 Key bank：

| 层角色 | 收集内容 |
| --- | --- |
| Full/leader 层 | Indexer Key、Latent KV、RoPE Key，共 3 路 |
| Shared 层 | 当前层自己的 Latent KV、RoPE Key，共 2 路 |
| MTP consumer | 直接读取 step 0 的完整 KV bank，不再收集 |

## 2. 通过 `layer_idx` 确定层角色

### 2.1 层号来源和主干/MTP 边界

`DeepseekSparseAttentionModule` 初始化时按以下顺序取得 `layer_idx`：

1. source module 的 `layer_idx`；
2. source module 的 `layer_number`；
3. attention config 的 `layer_idx`。

模型 adapter 必须为每个 DSA attention 设置全局、零基的层号。若启用了主干跨层共享而主干层缺少合法层号，模块会在构造阶段报错。

设 `num_hidden_layers` 为主干层数：

- `layer_idx < num_hidden_layers`：主干 DSA 层，参与主干 IndexShare 计划；
- `layer_idx >= num_hidden_layers`：MTP DSA 层，不参与主干层间 IndexShare；如果 `index_share_for_mtp_iteration=true`，该层进入 MTP IndexShare/KVShare 路径。

因此，MTP 的 step 识别不是依赖模块是否被重复引用，而是依赖 MTP adapter 分配的全局 `layer_idx` 和 `mtp_iteration`。

### 2.2 主干共享计划

`_resolve_index_share_plan` 的配置优先级如下：

1. `dsa_indexer_types`；
2. `indexer_types`；
3. `dsa_index_topk_freq` / `dsa_index_skip_topk_offset`；
4. `index_topk_freq` / `index_skip_topk_offset`；
5. 没有共享配置时，默认按 GLM cadence 每 4 层一组：`[full, shared, shared, shared]`，末尾允许短组。

显式角色列表的长度必须等于 `num_hidden_layers`，角色只能是 `full` 或 `shared`，并且第 0 层必须为 `full`。每个 `full` 角色开始一个新组，后续 `shared` 角色使用最近一个 Full 层作为 leader。例如：

```text
dsa_indexer_types = [full, shared, shared, full, shared]
leaders           = [   0,      0,      0,    3,      3]
```

使用频率配置时，resolver 根据 frequency 和 offset 生成同样的 leader 列表；尾部可以形成短组。`dsa_index_share_loss` 支持 `served` 和 `leader` 两种辅助损失策略。

### 2.3 参数所有权

构造 DSA 模块时，角色同时决定 Indexer 参数是否存在：

- Full/leader 层创建并注册自己的 `indexer` 子模块；
- Shared 层不创建 Indexer 参数，参数名、checkpoint 参数树和优化器状态中都没有该层的 Indexer；
- 主注意力的 `linear_qkv`、归一化层、`q_b_proj`、`kv_b_proj` 和 `o_proj` 仍然属于每个层自身。

这使得 Shared 层不是“有一套 Indexer 但运行时不调用”，而是从模块构造阶段就裁剪了主干共享的 Indexer 参数。

## 3. 主干 DSA 的状态传递

### 3.1 显式输入上下文

主干共享不再通过训练流程 hook 或 decoder forward hook 注入状态。调用方必须为每次模型 forward 创建新的 `IndexShareContext`，并把同一个对象作为 `index_share_context` 输入传给所有主干 DSA 层：

```python
index_share_context = IndexShareContext()
for layer in decoder_layers:
    hidden_states, _ = layer(
        hidden_states,
        index_share_context=index_share_context,
        **layer_kwargs,
    )
```

`IndexShareContext` 是公开导出的输入 carrier，内部按 leader layer id 保存本次 forward 的 `_IndexShareState`。它不能存入 module 属性、全局变量或跨 batch 复用。Shared 层必须在对应 leader 已经执行后才能读取状态；乱序执行会立即报错。

### 3.2 Full/leader 层

Full 层对自己的输入执行完整流程：

1. 主注意力 Q/KV 投影；
2. Indexer 投影和 CP Indexer Key gather；
3. Indexer Top-K；
4. 将 Indexer projection states 和 detached Top-K 写入 `IndexShareContext`；
5. 使用自己的主注意力 KV 执行 Sparse 或 Dense attention。

发布的 Indexer projection states 保留计算图，Top-K 只 detach 离散索引。这样同一共享组的多个 Teacher KL 可以共同反传到 leader 的 Indexer 参数。

### 3.3 Shared 层

Shared 层不执行 Indexer projection，也不收集 Indexer Key。它从上下文中读取 leader 的：

- Indexer Query/Key/merge-weight states；
- Sparse 阶段的 detached Top-K（Dense 阶段为 `None`）。

Shared 层仍使用自己的主注意力 Q、Latent KV 和 RoPE Key，并通过自己的 Attention、Value 上投影和输出投影生成输出。
共享组的 dense/sparse 阶段和 Top-K 配置由模型配置统一确定；forward 只校验共享投影的
batch/sequence 形状和 device。

### 3.4 KL 和梯度

设共享组大小为 `g`，Indexer KL 系数为 `lambda`：

- `leader`：只有 leader 计算 KL，Shared 层的辅助损失系数为 0；
- `served`：组内每个层用自己的主注意力 Teacher 计算 KL，每层系数为 `lambda / g`，`g` 使用实际组大小，包括尾部短组。

每层的有效系数在 module 初始化时计算并存为 `aux_loss_coefficient`。运行时只需按当前
`training`、`freeze_dsa` 和 MTP 是否实际带入共享 Top-K 状态，将系数置零或传入 KL 路径。
这假设 `dsa_loss_coeff` 在训练中固定；若训练流程需要动态调整它，应同步更新各层的有效系数。

Indexer 学生 projection 保留计算图，Top-K 不建立梯度边；主注意力 Teacher 和 Indexer 输入特征保持 detached。Dense warm-up 也使用同一个主干上下文，Full 层发布没有 Top-K 的 dense 状态，Shared 层复用该状态执行自己的 dense attention。

## 4. MTP IndexShare + KVShare

### 4.1 构造规则：每个 depth 独立

`build_mtp` 对 `depth=0..mtp_num_layers-1` 每次调用一次 `layer_factory(depth)`：

```python
layers = [layer_factory(depth) for depth in range(mtp_num_layers)]
mtp = MultiTokenPrediction(
    layers,
    index_share_for_mtp_iteration=True,
)
```

即使开启 MTP IndexShare/KVShare，`layers[0]`、`layers[1]` 等也必须是不同的模块实例。`MultiTokenPrediction` 会检查所有 MTP layer 中启用的 DSA attention path 是否一致，并为每个 path 设置 `mtp_index_share_key`。

MTP DSA layer 的 `layer_idx >= num_hidden_layers`，因此不会加入主干的 Full/Shared leader 计划。每个 MTP DSA layer 保留自己的完整参数树；Sparse consumer 只是在当前 forward 中跳过未使用的投影路径，不会把这些参数替换为 step 0 的参数。

### 4.2 MTP forward-local context

每次 `MultiTokenPrediction.forward` 创建一个私有的 `_MTPIndexShareContext`，并自动向每个 MTP decoder 传递：

- `mtp_index_share_context`；
- `mtp_iteration`；
- 非 CP 场景下自动生成的 `position_ids`，或 adapter 显式提供的位置和 packed metadata。

调用方不能覆盖 `mtp_index_share_context` 和 `mtp_iteration`。MTP context 不属于公共模块状态，也不能跨 forward、micro-batch 或 request 复用。forward 结束时会校验所有注册的 attention path 都完成了 Sparse 发布或 Dense 标记。

### 4.3 Step 0 producer

step 0 仍执行完整的当前 MTP layer 计算：

1. 当前 MTP layer 的融合层和 decoder；
2. 完整 `linear_qkv`，得到 Query、Latent KV、RoPE Key；
3. 当前 MTP layer 自己的 Indexer projection 和 Top-K；
4. CP 下的 Key bank gather；
5. Sparse attention、Value 上投影、输出投影和 step 0 KL。

Top-K detached 后发布到 `_MTPIndexShareContext`。同时发布 CP gather 完成后的 `latent_kv` 和已按 step 0 位置旋转的 `key_rope`。KV bank 不 detach，因此其计算图会被后续 consumer 共同使用。

### 4.4 Step k consumer

对于 `k > 0` 的 Sparse consumer：

1. 使用当前 MTP layer 自己的 hidden state、future embedding、Query projection 和 Query RoPE；
2. 对融合 `linear_qkv` 只切片执行 Query 输出行，跳过当前 layer 的 KV projection 和 KV LayerNorm；
3. 跳过当前 layer 的 Indexer projection、Top-K 和 KL；
4. 读取 step 0 的 `latent_kv`、`key_rope`、KV endpoints 和 Top-K；
5. 使用当前 layer 自己的 `kv_b_proj`、Attention 和输出投影完成输出。

因此，后续 step 只共享 IndexShare/KVShare 的 forward 状态，不共享 MTP layer 参数。consumer 自己的 Query、融合层、decoder、`kv_b_proj`、输出投影和归一化层仍参与计算；被跳过的 KV/Indexer 参数在该 Sparse step 中不会产生该路径的梯度。

### 4.5 Query 行映射与 Key 坐标

MTP teacher-forcing 每个 step 都会缩短 Query 序列。例如输入长度为 5 时：

```text
step 0 query positions: [1, 2, 3, 4]
step 1 query positions:    [2, 3, 4]
step 1 对应的 step-0 trajectory: [1, 2, 3]
```

Top-K 的第一维是 Query 行。consumer 使用 `target_position - mtp_iteration` 找到同一条 step-0 预测轨迹中的 producer 行；当没有显式位置时，代码使用当前 packed segment 内的相对行映射。映射会校验 segment 数量、每个 segment 的长度和 producer Top-K 行数。

Top-K 最后一维是 KV bank 坐标，始终指向 step 0 的 KV bank，不执行 `index - iteration`、负数过滤或 consumer bank 重编号。因此 consumer 直接使用 producer 的 Key 坐标，不会因为 Query 序列缩短而导致 Key index 失效。

Packed local 和 CP packed 路径按文档 segment 处理，不跨文档选择路由。CP MTP 需要 adapter 为每个 step 提供正确的 `position_ids` 和 packed sequence metadata；无法找到对应 producer trajectory 时直接报错。

### 4.6 MTP 反向传播

- Top-K 是离散 detached 状态，不参与反向；
- step 0 的 KV bank 保留计算图，所有 consumer attention 对同一 bank 的梯度在 step 0 的 KV projection、KV LayerNorm 和输入 hidden state 上累积；
- consumer 的 Query projection、`kv_b_proj`、decoder 和输出投影仍将梯度写入各自独立的 MTP layer；
- consumer 未执行的 Indexer 和 KV projection 参数不会因为参数绑定而获得 step 0 梯度。

### 4.7 Dense warm-up

Dense warm-up 没有 Sparse Top-K。step 0 会在 MTP context 中标记对应 attention path 为 dense；后续 step 看到该标记后不读取 Sparse producer state，而是各自执行独立的 dense attention。每次 MTP forward 都使用新的 context，不会混用上一轮 Sparse 状态。

## 5. CP、TP/FSDP 和 checkpoint

### 5.1 CP 通信

主干 DSA 的 CP gather 由层角色决定：Full 层收集 3 路，Shared 层收集当前层自己的 2 路。MTP step 0 正常执行 gather；consumer 的 `SparseAttentionInputs.mtp_shared_kv` 为真，`CPDeepseekSparseAttentionModule.exchange_attention()` 直接返回，不重复 gather。

由于 consumer 使用 producer 的完整 KV bank，Top-K Key 坐标不需要 rank offset 或跨 step 重编号。KV bank 的梯度仍沿已有 CP gather 反向归约到 step 0 的源 rank。

### 5.2 TP/FSDP

DSA sharding 根据模块实际拥有的参数生成。主干 Shared 层没有 Indexer 参数占位符；Full 层的 Indexer 参数按现有 DSA TP/FSDP 规则处理。MTP 各 depth 的参数实例独立注册，因此 FSDP/optimizer 不会因为 MTP IndexShare 把多个 depth 当成同一个参数对象。

### 5.3 激活重算

带共享状态的训练路径使用非重入 checkpoint：

- 主干 DSA 的 `IndexShareContext` 作为输入捕获到各层 checkpoint closure 中。每次完整模型 forward 都创建新 context，并将同一个 context 传给所有主干 DSA 层；
- `MultiTokenPrediction(checkpoint_layers=True)` 使用 Hyper-Parallel activation-memory API 的非重入
  checkpoint。单个 MTP layer 或 DSA attention 重算时沿用原 forward 的私有 context，step 0 producer
  不覆盖已发布的 KV 图；
- 若 checkpoint 包住整个 MTP forward，重算会重新进入 `MultiTokenPrediction.forward` 并创建新 context，
  因此重算中的 producer 必须重新发布，之后的 consumer 使用本次重算生成的状态。稀疏和 dense warm-up
  两条路径都遵循此规则；
- 训练态的 MTP KVShare，或需要反传 Indexer KL 的主干 IndexShare，不能使用首遍 `no_grad` 的重入式
  checkpoint；模块会检测并报错。使用 Hyper-Parallel `checkpoint` 时显式设 `use_reentrant=False`，
  或启用 `checkpoint_layers=True`；
- 重算不会消除所有共享状态占用：主干共享组需要保留 leader 的 Indexer 投影图以供多层 KL 使用，MTP
  consumer 需要保留 step 0 的 KV bank 及其梯度边。checkpoint 能重算 layer 内其他激活，但这些跨层
  共享的 live state 不能在 consumer 用完前释放。

## 6. 配置和接入契约

模型配置负责共享策略，module replacement 负责 CP 实现：

```yaml
model:
  config_overrides:
    # 主干 DSA IndexShare：显式列表优先于 frequency/offset
    dsa_indexer_types: [full, shared, shared, full, shared]
    dsa_index_topk_freq: 3
    dsa_index_skip_topk_offset: 0
    dsa_index_share_loss: served       # served | leader
    dsa_index_share_topk_offload: false
    dsa_dense_warm_up: false
    dsa_loss_coeff: 0.1

    # MTP 跨 step IndexShare + KVShare
    index_share_for_mtp_iteration: true

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.DeepseekSparseAttention
        kv_cp_size: 2
        kv_cp_strategy: allgather
        cp_comm_overlap: true
        dense_warmup: null
```

接入方需要满足以下契约：

1. 所有启用主干共享的 DSA layer 具有合法的全局 `layer_idx`，并按从小到大的顺序执行；
2. 模型 forward 为每次调用新建 `IndexShareContext`，并把它传入所有主干 DSA layer；
3. MTP factory 为每个 depth 创建独立 layer，并让所有 depth 的 DSA path 一致；
4. MTP DSA layer 的 `layer_idx` 大于等于 `num_hidden_layers`；
5. CP MTP 为每个 step 提供正确的 `position_ids` 和 sequence metadata；
6. 不在 caller 中手工传入 MTP context/iteration，统一由 `MultiTokenPrediction` 编排。

实现会对以下情况 fail-fast：共享计划非法、缺少 layer id、Shared layer 在 leader 之前执行、共享状态的 Top-K/shape/device/stage 不一致、MTP attention path 不一致、MTP `index_topk` 不一致、producer 状态缺失、CP MTP trajectory 不可映射，以及共享训练使用重入式 checkpoint。

## 7. 实现位置

- `hyper_parallel/components/modules/attention/deepseek_sparse_attention/deepseek_sparse_attention.py`
  - `layer_idx` 解析；
  - 主干 `_IndexSharePlan`、`IndexShareContext` 和 Full/Shared forward；
  - MTP producer/consumer 的 Top-K 与 KV bank 发布和消费。
- `hyper_parallel/components/modules/attention/deepseek_sparse_attention/cp_deepseek_sparse_attention.py`
  - Full/Shared 的 CP Key bank gather；
  - MTP consumer 的重复 gather 短路。
- `hyper_parallel/components/modules/common/mtp.py`
  - 每个 depth 的独立 MTP layer 构造；
  - `_MTPIndexShareContext` 生命周期；
  - Query trajectory 映射、packed metadata 和 checkpoint replay。
- `hyper_parallel/components/modules/attention/deepseek_sparse_attention/deepseek_sparse_attention_family.py`
  - DSA stages 和共享状态输入签名。

## 8. 当前验证范围

当前 CPU contract tests 覆盖：

- 主干 Full/Shared 的 `layer_idx` 角色解析和 leader 拓扑；
- 主干 Indexer 只计算一次、Shared 层复用 Top-K、`served`/`leader` KL 及梯度；
- 主干 Dense warm-up、CP Full/Shared gather 和非重入 checkpoint；
- MTP 每个 depth 的参数实例独立；
- MTP step 0 只执行一次 Indexer，consumer 只计算 Query；
- producer KV bank 的梯度回流和 consumer `kv_b_proj` 梯度；
- 普通 batch、packed local、CP 普通 batch 和 CP packed 的 Query 映射；
- consumer 跳过重复 KV gather；
- Dense warm-up 不发布 Sparse 状态；
- MTP 非重入 checkpoint replay 不覆盖首遍 producer 状态。

本地验证命令：

```bash
source /home/wyd/env_use/env_conda.sh 9.2.0 2.13.0
python -m compileall -q \
  hyper_parallel/components/modules/attention/deepseek_sparse_attention \
  hyper_parallel/components/modules/common/mtp.py
pytest -q \
  tests/ut/components/test_dsa_indexer_share.py \
  tests/ut/components/modules/test_mtp_index_share.py \
  tests/ut/components/modules/test_mtp.py \
  tests/ut/distributed/test_family_layout.py
```

当前该测试集合为 `37 passed`，另有 `36` 个 subtests 通过。目标模型规模下的 CANN MTP 数值、CP 多卡精度、长序列显存/吞吐和收敛性仍需在目标训练配方中单独验收。
