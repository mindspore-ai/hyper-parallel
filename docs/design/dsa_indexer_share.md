# DeepSeek-V3.2 DSA IndexShare 与 MTP KVShare 设计

本文对应 [GitCode Issue #15](https://gitcode.com/yide12/hyper-parallel/issues/15)，描述当前 Hyper-Parallel 实现与 GLM-5.2 MTP 训练方案的对齐方式。

## 1. 设计结论

实现区分两种共享：

- **主干 Transformer 层间**：每个共享组只复用 leader 的 Indexer 投影和离散 Top-K；每个层仍计算自己的 Query、KV、Attention 和输出投影。
- **MTP step 间**：step 0 计算并发布 Top-K 与经 CP gather 后的 KV bank；step 1 及以后复用两者，只计算自己的 Query。MTP consumer 不重新计算 KV、不重新执行 Indexer，也不再次进行 CP KV gather。

MTP 的共享 KV bank 包含 "latent_kv" 和已经按 step 0 位置旋转后的 "key_rope"。Query、Query RoPE、MTP 层的 hidden state 和预测 logits 仍按每个 step 独立计算；开启该模式时，各 step 重复使用同一个 MTP layer instance，因此参数共享，但运行时状态仍按 step 独立。

Top-K 的第 0 维是 Query 行，需要按 MTP 预测链映射到 consumer 行；Top-K 的最后一维是 KV bank 坐标，直接保留 step 0 的坐标。因为 consumer 使用的就是 step 0 KV bank，所以不做 key "index - step"，也不存在负数过滤或 consumer bank 越界问题。

## 2. 主干 DSA Indexer Share

### 2.1 分组

内部 IndexShare plan resolver 的配置优先级为：

1. "dsa_indexer_types"；
2. 模型的 "indexer_types"；
3. "dsa_index_topk_freq" / "dsa_index_skip_topk_offset"；
4. 没有频率配置时默认每层计算 Indexer。

GLM 的四层布局由模型配置显式提供，不能把频率 4 当作所有 DSA 模型的全局默认值。显式角色会决定每层是否拥有 Indexer 参数以及它所对应的 leader。

### 2.2 前向和梯度

leader 执行 Indexer projection、Top-K 和 sparse attention，并在本次 decoder forward 的内部 IndexShare context 中发布 student projection 与 detached Top-K。shared layer 复用 leader 的 Indexer 状态，但使用自己的主注意力 Q/KV。

"served" 模式让共享组内每个服务层产生自己的 teacher KL，按实际组大小缩放；"leader" 模式只由 leader 产生 KL。共享 Top-K 是离散值，不建立梯度边；leader 的 student projection 保留计算图，使共享组的 KL 梯度汇聚到 leader Indexer。

### 2.3 CP

主干 Full layer 收集 Indexer Key、Latent KV、RoPE Key 三路；Shared layer 不收集 Indexer Key，只收集自己的 Latent KV 和 RoPE Key。通信结果在同一次前向中消费，不能存入模块属性或跨 batch 复用。

## 3. MTP IndexShare + KVShare

### 3.1 step 0 生产者

MTP 编排器以 teacher-forcing 方式逐步缩短 query 序列。step 0 完整执行：

1. 主注意力 Q/KV projection；
2. Indexer projection 和 Top-K；
3. CP 下的 KV bank gather；
4. sparse attention、输出 projection 和 step 0 KL（如果启用）。

Top-K 只 detach 离散选择。step 0 的 "latent_kv"、"key_rope" 和它们的梯度图保留在私有 "_MTPIndexShareContext" 中。发布发生在 CP gather 之后，因此保存的是 consumer 可以直接读取的完整 KV bank。

### 3.2 step k consumer

对于 "k > 0"：

1. 用当前 step 的 hidden state 和 future embedding 计算当前 Query；
2. 从 "linear_qkv" 中只取 Query 行，跳过当前 step 的 KV projection 和 KV LayerNorm；
3. 跳过当前 step 的 Indexer projection 和 Top-K；
4. 复用 step 0 的 "latent_kv"、"key_rope" 和 KV endpoints；
5. 用当前 Query 位置减去 MTP iteration，选择同一预测链在 step 0 的 Top-K 行；
6. 关闭 consumer 的 Indexer KL，执行 sparse attention 和输出 projection。

因此，后续 step 的 attention 读取同一个 step 0 KV bank。后续 step 产生的 query/hidden/logits 仍会进入下一 MTP step，但不会把自己的 KV 写入这次共享 attention 的 bank。

### 3.3 Query 行映射和 KV 坐标

普通 batch 例子（输入长度为 5）：

~~~text
step 0 query positions: [1, 2, 3, 4]
step 1 query positions:    [2, 3, 4]
step 1 对应的 step-0 positions: [1, 2, 3]
~~~

packed local 路径按文档分别映射，不跨文档取行。映射只处理 Top-K 的 Query 行；Top-K 内的 key index 指向 step 0 KV bank，不重新编号。这样 "index = 0" 始终表示 step 0 bank 的第 0 行，"index = 3" 也仍然指向同一 bank 的第 3 行。

### 3.4 反向传播

共享 KV bank 不 detach。step 0 attention 和所有 consumer attention 对同一 KV 张量建立梯度边，反向时梯度在该张量上累积，再回到 step 0 的 "linear_qkv"、KV LayerNorm 和输入 hidden state。consumer 的 "linear_qkv" 只接收 Query 行的梯度；其 KV 行在 sparse MTP consumer 中没有前向使用。

### 3.5 Dense warm-up

Dense warm-up 没有 sparse Top-K。step 0 会在私有上下文中标记该 DSA 路径为 dense，所有 MTP step 继续独立执行普通 dense attention，不复用 sparse Top-K 或 KV bank。切换到 sparse 阶段后，每次 MTP forward 都会新建上下文。

## 4. CP 和重算

- MTP step 0 使用原有 CP gather，并把 gather 后的 KV bank 发布到上下文。
- MTP consumer 的 "SparseAttentionInputs.mtp_shared_kv" 标记为真，CP "exchange_attention()" 直接短路，不重复 gather。
- consumer 使用 producer 的 KV endpoints 和 Top-K 坐标，因此不需要 rank offset，也不需要聚合不同 step 的 Top-K。
- CP MTP 要求 adapter 为每个 step 提供 "position_ids"；packed/TND 输入使用 CP metadata 的 "key_ranges" 保持文档边界和 KV bank 坐标一致。
- 非重入 checkpoint replay 不覆盖首遍发布的 KV 图。step 0 replay 只校验已有状态，consumer replay 继续读取首遍的 Top-K 和 KV bank。重入 checkpoint 不用于带共享状态的训练路径。

## 5. 状态边界

"_MTPIndexShareContext" 是 MTP 组件内部的 forward-local carrier，不属于公共 API：

- 不保存到 attention 或 MTP module；
- 不跨 batch、micro-batch 或 request 复用；
- 每个 MTP forward 新建；
- step 0 未发布 Top-K/KV，或 consumer 的 DSA path 不匹配时立即报错；
- dense warm-up 由上下文显式标记，不静默混用 sparse state。

## 6. 配置

~~~yaml
model:
  config_overrides:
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
~~~

"index_share_for_mtp_iteration" 只对 "layer_idx >= num_hidden_layers" 的 MTP DSA attention 生效，且必须由 "MultiTokenPrediction" 为所有 step 注册一致的 attention path。共享开启时，MTP layer instance 会在各 prediction step 重复使用，因此 MTP 参数也按 GLM 方案共享；关闭时才由 factory 为每个 depth 构造独立 layer。模型 adapter 仍需负责 MTP 层构造、checkpoint 映射、loss 汇总和 serving 生命周期。

## 7. 验证范围

当前 CPU contract tests 覆盖：

- step 0 只执行一次 Indexer；
- consumer 复用 step 0 Top-K 行和 KV bank；
- consumer 不触发 fused KV projection；
- consumer 的 KV endpoints 使用 producer bank；
- packed 文档内 Query 行映射；
- consumer KV 梯度汇聚到 producer；
- CP consumer 跳过重复 KV gather；
- 非重入 checkpoint replay 不覆盖 producer 状态。

主干 IndexShare 的 CPU、CP 和 NPU 验证沿用现有测试与 smoke。目标模型规模的 MTP CANN 数值、CP MTP 精度、收敛和吞吐仍需在目标训练环境中补充验收。
