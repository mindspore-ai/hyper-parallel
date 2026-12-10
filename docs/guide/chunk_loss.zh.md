# Chunk Loss 使用与 Qwen3-MoE 接入指南

[English](chunk_loss.md) | **简体中文**

Chunk Loss 用于降低大词表语言模型在输出投影和交叉熵阶段的峰值显存。它先筛选当前 rank 上参与监督的 hidden 行，再分块执行
LM Head、FP32 交叉熵和一阶梯度计算，任何时刻都不会生成完整的
`[batch, local_sequence, vocabulary]` logits。

当前实现包含三层：

- `components/losses/chunked_cross_entropy.py`：与模型无关的分块线性交叉熵；
- `ChunkedCausalLMLoss` 和 Trainer 接线：负责标签交接、局部归一化与模型绑定；
- `models/qwen3_moe/adapter/runtime/chunked_loss.py`：Qwen3-MoE 在完整 LM Head 之前的专用适配。

## 1. 为什么必须在模型 forward 内接入

普通 causal-LM 前向先执行：

```text
final hidden [B, S_local, H]
    -> lm_head
full logits [B, S_local, V]
    -> FP32 cross entropy
loss
```

如果只在 `BaseTrainer.postforward()` 中新增一个 loss，模型已经生成了完整 logits，峰值显存已经
发生，事后删除 logits 不能消除该峰值。因此，启用 Chunk Loss 时，Trainer 会先把 loss-only
标签转换为模型输入协议；模型族 adapter 再在 root model 的 forward 内取得 final hidden，直接
调用分块 loss，并跳过原来的完整 `lm_head(hidden_states)`。

Qwen3-MoE adapter 返回 `ChunkedCausalLMOutput(logits=None)`。`ChunkedCausalLMLoss` 会再次检查
`logits is None`，若模型错误地走回完整 logits 路径会立即报错，而不是静默退化。

## 2. 输入、输出与显存复杂度

通用接口如下：

```python
from hyper_parallel.components.losses import chunked_cross_entropy

loss_sum = chunked_cross_entropy(
    hidden_states,
    targets,
    lm_head.weight,
    chunk_size=1024,
    ignore_index=-100,
)
```

| 参数 | 形状或类型 | 含义 |
| --- | --- | --- |
| `hidden_states` | `[B, S_local, H]`, floating | 当前 rank 的 final hidden |
| `targets` | `[B, S_local]`, `torch.long` | 已和 hidden 对齐的目标 token |
| `lm_head.weight` | `[V, H]`, floating | 当前 root forward 中可计算的完整 LM Head 权重 |
| `chunk_size` | positive `int` | 原序列块预算 `C`；压紧后每块最多 `B * C` 个有效行 |
| `ignore_index` | `int` | 不参与交叉熵的目标值 |

接口返回图连接的 FP32 标量 `loss_sum`，不在内部做 DP、CP、micro-batch 或 token 数归一化。

普通路径的主要输出临时量随 `B * S_local * V` 增长。Chunk Loss 把这一项限制为
`B * C * V`，但仍保留训练必须交还上游的 `dHidden [B, S_local, H]` 和累计的
`dWeight [V, H]`：

| 项目 | 普通完整 logits | Chunk Loss |
| --- | --- | --- |
| 单次 logits 范围 | `[B, S_local, V]` | 最多 `[B * C, V]` |
| 交叉熵主要临时量 | `O(B * S_local * V)` | `O(B * C * V)` |
| outer backward 前保留 | 完整 logits 图及必要激活 | `dHidden`、累计 `dWeight` |
| 参数/FSDP 梯度 | 必须存在 | 仍必须存在 |

因此它解决的是大词表输出阶段随序列长度增长的临时峰值，不会把模型参数、优化器状态、
FSDP all-gather 权重或最终参数梯度变成零。

## 3. 完整前反向流程

每次 loss 调用先展开已经对齐的 targets，一次性生成 `targets != ignore_index` 的索引。
全有效时直接复用 hidden；否则只 gather 有监督的行。之后每块最多处理 `B * chunk_size` 行：

1. 对有效 hidden 执行 `hidden_chunk @ weight.T`；
2. logits 转 FP32，计算 `reduction="sum"` 的交叉熵；
3. 用 `torch.func.grad_and_value` 求需要的一阶梯度，冻结的输入不求梯度；
4. 累加 `dWeight_chunk`，把 `dHidden_chunk` scatter 回原物理位置，其余位置为零；
5. 释放块级临时量，再处理下一块。

全忽略分片不调用 LM Head，但仍返回与 hidden 和权重连接的零 loss/零梯度，保留 FSDP 的梯度参与。
这些都是 eager Torch 操作，不依赖 `torch.compile` 或 Triton。动态 `nonzero` 可能引入一次设备同步；
索引在每次 loss 中生成一次，不在每个 chunk 内重复生成。

自定义 autograd Function 的 outer backward 不会重新生成 logits。它把保存的 `dHidden`、
`dWeight` 乘以上游标量，分别交回 decoder graph 与 LM Head 参数。这样支持 Trainer 的 token
加权和梯度累积，同时避免保存完整 logits graph。

该实现保证一阶梯度并显式拒绝二阶梯度。只为需要梯度的 hidden/权重保存 accumulator；
accumulator dtype 跟随输入和权重 dtype，交叉熵数值计算使用 FP32。压紧会改变块边界及
`dWeight` 累加顺序，低精度下应比较数值误差，不能要求逐 bit 相等。

## 4. Trainer 配置

在 `TrainerConfig` 根节点显式配置 loss：

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
  chunk_size: 1024
  ignore_index: -100
```

`BaseTrainer._build_loss()` 在模型完成替换、分片、FSDP、加载和 dtype 转换后构建该模块，并调用
它的 `bind_model(model, distributed_setup)`。Qwen3-MoE 的 provider 通过模型 adapter registry
自动解析，用户不需要在 recipe 中手写 forward patch。

每个 micro-batch 的 Trainer 流程是：

1. get-batch runtime 返回独立的 `model_inputs` 与 `loss_inputs`；
2. `ChunkedCausalLMLoss.prepare_model_inputs()` 从 loss 输入读取预先生成的 `shift_labels` 和 loss mask；
3. 从模型输入移除普通 `labels`、`shift_labels`，避免 Qwen 自己计算 eager loss；
4. 增加显式的 `chunk_loss_*` 参数并调用模型；
5. Qwen adapter 返回 `loss_sum`、`valid_token_count`、可选 MoE aux loss，且 `logits=None`；
6. loss 模块先形成当前 rank 的有效 token mean；
7. 现有 `mean_global_loss()` 再完成 DP/CP 与 micro-batch 的全局 token 加权；
8. backward 把预计算梯度交回普通 autograd 和 FSDP。

普通 `ModelOutputLoss` 也使用 `prepare_model_inputs`，在模型计算 CE 前把独立 `loss_mask`
应用到目标标签，确保 CE 分子和 Trainer 的 token 计数一致。原始 batch 和输入 token 不被修改。
只实现 `forward(model_output=..., labels=...)` 的自定义 loss 保留原生命周期。

通用 `chunked_cross_entropy` primitive 允许自定义 `ignore_index`。Trainer 的全局 token 计数目前
遵循数据层统一值 `-100`，所以 `ChunkedCausalLMLoss` 会在 bind 阶段拒绝其他值，防止局部 loss
和 DP/CP token 权重统计不同步。

## 5. 预先 shifted 的 labels 契约

默认要求 `shift_labels`。该 tensor 已经表示每个 hidden 位置要预测的下一个 token：

```text
hidden[:, 0:S, :] <-> shift_labels[:, 0:S]
```

先用 `loss_mask` 把无效目标覆盖为 `ignore_index`，再在输出投影前筛选 hidden。
prompt 即使不计算 loss，仍完整参与 decoder/attention/MoE，为后续答案提供上下文。
数据路径应在 CP 切分前完成 next-token shift，再把 input 和 target 一起切到各 rank。
CP=1 时可显式设置 `labels_are_shifted=false`，让 loss 同步 shift 原始 labels 和 mask；
CP>1 拒绝这种局部 shift，避免漏掉跨 rank 的目标。

## 6. Qwen3-MoE 专用行为

Qwen adapter 只在输入包含 `chunk_loss_targets` 时启用。普通推理或未配置 Chunk Loss 的训练仍调用
原始 Qwen forward。

Chunk Loss 路径按以下顺序执行：

1. 调用 `model.model(...)` 得到 `last_hidden_state`；
2. 校验 final hidden 与预先 shifted targets 对齐，并应用 loss mask；
3. 直接以 `model.lm_head.weight` 调用 `chunked_cross_entropy`；
4. 若 `output_router_logits=true`，用框架的 token-choice helper 计算同一 load-balancing 目标，
   保留原 `router_aux_loss_coef`。有效性来自二维 `router_attention_mask`，不能使用四维因果 mask
   或 SFT 的 loss mask；全 padding 时辅助 loss 与梯度为零；
5. 返回 `ChunkedCausalLMOutput`，明确令 `logits=None`。

训练路径要求 `use_cache=false`、`return_dict=true` 和 `logits_to_keep=0`。LM Head 当前必须是无
bias 的 `torch.nn.Linear`。adapter 的绑定是幂等的，未收到 Chunk Loss 参数时会回退原 forward。

## 7. FSDP、CP、EP 与当前限制

第一版支持 TP=1、PP=1、loss parallel 关闭时的普通 DP/FSDP、CP 和 EP 组合。以下边界会在首个
forward 之前 fail fast：

- TP>1：词表或 hidden 维分片需要分布式 softmax/交叉熵，不能直接把本地 shard 当完整权重；
- PP>1 且没有模型自有 pipeline partition：缺少最后 stage 的 loss 协议；
- loss parallel：会和当前完整词表 Chunk Loss 重复定义 logits/softmax 布局。

FSDP root forward 覆盖 Qwen decoder 和 LM Head；Chunk Loss 在该 forward 返回前使用 unshard 后
的 `lm_head.weight`。它产生的 `dWeight` 仍作为该 Parameter 的梯度交给既有 FSDP
reduce-scatter/reshard，不复制参数，也不绕开 FSDP 的梯度管理。

当前还不支持带 bias、LoRA/DoRA/QLoRA 或自定义投影语义的 LM Head，也不承诺
`torch.compile(fullgraph=true)` 下的图捕获。

## 8. 调优

较小的 `chunk_size` 降低块级 logits 峰值，但增加 LM Head、交叉熵和 Python 调度次数；较大的值
通常更快但峰值更高。建议从 1024 开始，再按词表大小、本地序列长度和设备实测选择。

## 9. Padding 元数据与执行范围

- `token_mask[B, S]`：`true` 表示真实输入 token，包含不监督的 prompt 和有效模态 token。
  packing/collator、离线 GPT padding 和 V4.1 对齐 padding 保留它，CP 切分、TP 广播和监控继续传递。
  预先 padding 的外部数据需提供 `token_mask` 或匹配形状的 tokenizer attention mask；
  不能从 `labels=-100` 或可能等于 EOS 的 pad ID 反推真实长度。
- `loss_mask` 与 `labels/shift_labels`：定义预测目标是否参与 CE，与输入有效性独立。
- 通用 `MoE(..., valid_token_mask=...)` 显式选择真实 token，在 dispatch 和 shared expert 前压紧，
  输出恢复原布局。原 `token_mask` 参数仍只控制 router 统计。模型 adapter 需要显式接线，
  仅替换一个原生 HF experts 子模块不会自动获得这个功能。
- `PackedAttentionRuntime` 在 CP=1 时每批生成一次 `packed_token_selection`，NPU FA 和
  通用 attention operator 复用索引及长度，省去 padding-only 文档。标准因果 attention 可以
  去掉文档内空洞；带 sliding window 的空洞不能压紧，否则窗口距离会变化，当前会报错。
  CP>1 保留物理布局，不把本地索引错误地用于已经交换所有权的 Q/K。
- V4.1 runtime 将输入有效性传给 `router_token_mask`，用于统计和辅助 loss；本次没有删除
  DSA compressor/indexer 所需的对齐块，也没有自动改写所有模型的 MoE forward。

## 10. SFT 参考与一次局部测量

[ms-swift 的 `prepare_logits_to_keep`](https://github.com/modelscope/ms-swift/blob/21a259877460dd0c967dcf6f52eed81e33d4359c/swift/trainers/mixin.py#L1323)
在支持的模型上选择用于输出投影的位置：单样本可选择监督位置，多样本等分支采用 suffix 裁剪。
[Cut Cross Entropy](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/utils.py)
也构造 valid 索引供线性 CE kernel 使用。这里借鉴投影前选择行的思路，保留现有 eager Torch 实现，
不移植其 CUDA/Triton 内核，也不做近似梯度过滤。

2026-12-08，单张 Ascend 910B3，BF16，`B=1, S=8192, H=5120, V=151936, chunk_size=1024`。
比较改动前 eager chunk loss 与当前有效行版本；使用合成 hidden 和 target，随机散布监督位置，
每种路径预热一次、测量三次，
取设备同步后的前后向墙钟时间中位数。只测 LM Head + loss，不含 decoder 或通信。

| 有效监督行 | 原实现 | 有效行版本 | 局部加速 |
| --- | --- | --- | --- |
| 8192 / 100% | 258.83 ms | 259.07 ms | 1.00× |
| 2048 / 25% | 259.24 ms | 72.52 ms | 3.57× |
| 819 / 约 10% | 259.44 ms | 37.12 ms | 6.99× |
| 0 | 259.16 ms | 9.47 ms | 27.36× |

全忽略仍需初始化并交还梯度，因此耗时不为零。已有 chunk loss 限制了 logits 峰值，筛行主要减少
投影及反向 GEMM 的计算量；不应把上述局部倍数当作整步训练加速。端到端收益还取决于 loss 占比、
CP 各 rank 的有效目标分布和 FSDP 通信。后续优先验证真实 SFT recipe，再扩展模型的 MoE 接线、
CP packed 去 padding，以及投影前的重排复用。
