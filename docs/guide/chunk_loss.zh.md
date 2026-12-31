# Chunk Loss 使用与 Qwen3-MoE 接入指南

[English](chunk_loss.md) | **简体中文**

Chunk Loss 用于降低大词表语言模型在输出投影和交叉熵阶段的峰值显存。它沿当前 rank 的
本地序列维分块执行 LM Head、FP32 交叉熵和一阶梯度计算，任何时刻都不会生成完整的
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
| `chunk_size` | positive `int` | 每个样本的分块上限 `C`，每次最多投影 `B * C` 行 |
| `ignore_index` | `int` | 不参与交叉熵的目标值 |
| `skip_ignored_tokens` | `bool`，默认 `True` | 在兼容的 eager 路径中，投影前跳过被忽略的行 |
| `fp32_accum` | `bool`，默认 `False` | 用 FP32 跨块累加 BF16/FP16 输出头权重梯度 |

接口返回图连接的 FP32 标量 `loss_sum`，不在内部做 DP、CP、micro-batch 或 token 数归一化。

普通路径的主要输出临时量随 `B * S_local * V` 增长。Chunk Loss 把这一项限制为
`B * C * V`，但仍保留训练必须交还上游的 `dHidden [B, S_local, H]` 和累计的
`dWeight [V, H]`：

| 项目 | 普通完整 logits | Chunk Loss |
| --- | --- | --- |
| 单次 logits 范围 | `[B, S_local, V]` | 最多 `B * C * V` 个元素 |
| 交叉熵主要临时量 | `O(B * S_local * V)` | `O(B * C * V)` |
| outer backward 前保留 | 完整 logits 图及必要激活 | `dHidden`、累计 `dWeight` |
| 参数/FSDP 梯度 | 必须存在 | 仍必须存在 |

因此它解决的是大词表输出阶段随序列长度增长的临时峰值，不会把模型参数、优化器状态、
FSDP all-gather 权重或最终参数梯度变成零。

## 3. 完整前反向流程

默认情况下，eager 模式的 Chunk Loss 每次调用只检查一次对齐后的目标。全部目标都参与监督时，
保持原有的序列分块。存在 `ignore_index` 时，按原顺序收集有监督的行，每块最多投影
`B * chunk_size` 行。提示词仍参与解码器计算，也能通过后续 token 的注意力获得梯度。

1. 计算当前块的 LM Head 投影，将 logits 转为 FP32 并求交叉熵之和。
2. 对兼容的单样本输入，先对 logits 求导，再按需计算 `dHidden = dZ @ weight` 和
   `dWeight = dZ.T @ hidden`。首块的连续权重梯度可以直接用作累加缓冲区。
   多样本输入、有自定义分发的张量子类以及 autocast 改变投影类型的场景沿用原生线性层反向，
   以保留原有的算子分发和梯度类型。若首块原生权重梯度按列连续且与累加缓冲区兼容，
   则按存储顺序累加，最后一次性恢复权重布局。
3. 将 `dHidden` 写回原位置，忽略行在输出头处的直接梯度为零。
   同一张权重的梯度按块累加，默认累加类型跟随权重。冻结的输入无需分配梯度缓冲区。
4. 外层反向先用上游标量缩放已保存的梯度，再转回权重类型。大型连续 FP32 累加结果和
   NPU 上的大型连续 BF16 权重梯度分块缩放，以限制临时显存。该实现只支持一阶梯度，无需重算 logits。

当本地目标全部被忽略且开启行压缩时，eager 模式跳过投影，同时为需要梯度的输入返回零梯度，
保证 FSDP 仍可执行梯度规约。动态选择可能触发一次设备同步。压缩行会改变分块边界，
低精度累加结果可能略有差异。对于部分目标被忽略的多样本批次，若权重不连续，则保留原始
序列分块，维持原生归约顺序。追踪或编译时也保留原始分块，由交叉熵处理 `ignore_index`。

## 4. Trainer 配置

在 `TrainerConfig` 根节点显式配置 loss：

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
  chunk_size: 1024
  ignore_index: -100
  skip_ignored_tokens: true
  fp32_accum: false
```

SFT 中被忽略的标签较多时，建议保留默认的 `skip_ignored_tokens: true`。若希望避免动态查找索引，
可设为 `false`。此时即使本地标签全部被忽略，也按原始序列分块执行投影，交叉熵仍然排除被忽略的标签。
该选项只影响输出头，可与 `fp32_accum` 独立配置。

若分块较多，小梯度在逐块相加时可能被舍入掉。可设置 `fp32_accum: true`，让可训练的
BF16/FP16 输出头在有多个分块时使用 FP32 私有累加缓冲区，占用从 `2 * V * H` 字节增加到
`4 * V * H` 字节。实际投影不超过一个分块或输出头被冻结时，无需升精度。投影输入、FP32 交叉熵、
隐状态梯度、有效 token 归一化和 FSDP 规约类型不受此选项影响。

对兼容的 NPU 单样本 BF16 输入，eager 模式用 `addmm_` 按词表分片，直接累加到连续的 FP32
缓冲区。其他路径把每块投影算出的权重梯度加入 FP32 缓冲区。后者的单块结果可能已经按权重类型
舍入，因此两条路径的数值不保证逐位一致。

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

普通 `ModelOutputLoss` 以及只实现 `forward(model_output=..., labels=...)` 的自定义 loss 不受影响。
`bind_model` 和 `prepare_model_inputs` 是 model-integrated loss 才使用的可选生命周期接口。

通用 `chunked_cross_entropy` primitive 允许自定义 `ignore_index`。Trainer 的全局 token 计数目前
遵循数据层统一值 `-100`，所以 `ChunkedCausalLMLoss` 会在 bind 阶段拒绝其他值，防止局部 loss
和 DP/CP token 权重统计不同步。

## 5. 预先 shifted 的 labels 契约

默认配置使用 `shift_labels`，每个位置对应当前 hidden 要预测的下一个 token。

```text
hidden[:, 0:S, :] <-> shift_labels[:, 0:S]
```

模型适配器先用 `loss_mask` 把无监督目标设为 `ignore_index`，再调用分块损失。
使用 CP 时，在序列切分前完成标签移位，确保跨 rank 边界的预测目标正确。
CP=1 时，可设置 `labels_are_shifted=False`，由损失模块在缺少 `shift_labels` 时对齐原始标签与掩码。

## 6. Qwen3-MoE 专用行为

Qwen adapter 只在输入包含 `chunk_loss_targets` 时启用。普通推理或未配置 Chunk Loss 的训练仍调用
原始 Qwen forward。

Chunk Loss 路径按以下顺序执行：

1. 调用 `model.model(...)` 得到 `last_hidden_state`；
2. 校验 final hidden 与预先 shifted targets 对齐，并应用 loss mask；
3. 直接以 `model.lm_head.weight` 调用 `chunked_cross_entropy`；
4. 若 `output_router_logits=true`，复用 Transformers 的 load-balancing loss，并保留原
   `router_aux_loss_coef`；
5. 返回 `ChunkedCausalLMOutput`，明确令 `logits=None`。

训练路径要求 `use_cache=false`、`return_dict=true` 和 `logits_to_keep=0`。LM Head 当前必须是无
bias 的 `torch.nn.Linear`。adapter 的绑定是幂等的，未收到 Chunk Loss 参数时会回退原 forward。

## 7. FSDP、CP、EP 与当前限制

第一版支持 TP=1、PP=1、loss parallel 关闭时的普通 DP/FSDP、CP 和 EP 组合。以下边界会在首个
forward 之前 fail fast：

- TP>1：词表或 hidden 维分片需要分布式 softmax/交叉熵，不能直接把本地 shard 当完整权重；
- PP>1：最后 stage 的 loss 输入、token 归一化与 stage 输出协议尚未接入；
- loss parallel：会和当前完整词表 Chunk Loss 重复定义 logits/softmax 布局。

FSDP root forward 覆盖 Qwen decoder 和 LM Head；Chunk Loss 在该 forward 返回前使用 unshard 后
的 `lm_head.weight`。它产生的 `dWeight` 仍作为该 Parameter 的梯度交给既有 FSDP
reduce-scatter/reshard，不复制参数，也不绕开 FSDP 的梯度管理。

当前还不支持带 bias、LoRA/DoRA/QLoRA 或自定义投影语义的 LM Head，也不承诺
`torch.compile(fullgraph=true)` 下的图捕获。

## 8. 调优

较小的 `chunk_size` 降低块级 logits 峰值，但增加 LM Head、交叉熵和 Python 调度次数；较大的值
通常更快但峰值更高。建议从 1024 开始，再按词表大小、本地序列长度和设备实测选择。
