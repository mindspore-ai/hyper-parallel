# Gated GQA

`GatedGroupedQueryAttention` 实现 Qwen3.5 风格的逐 query 通道 sigmoid 输出 gate，保留 Q/K Norm 和 RoPE。
gate 与 QKV 使用融合投影，CP 复用 [GQA](../grouped_query_attention/README.md) 的通信流程。
支持 `config` 原生构造和兼容来源转换，仅替换 full-attention 层，Gated DeltaNet 继续使用原实现。

## YAML 配置

以下片段为 Qwen3.5 full attention 选择 TP1、CP4、KV AllGather；保留模型原配方的其他 replacement：

```yaml
accelerator:
  tp_size: 1
  cp_size: 4
  sequence_parallel: false

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      source_type: transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Attention
      exact_type: true
      implementation:
        _target_: hyper_parallel.components.modules.GatedGroupedQueryAttention
        kv_cp_size: 4
        cp_comm_overlap: true
```

Gated GQA 在 module replacement 中配置与 [GQA 配置](../grouped_query_attention/README.md)相同的 CP 因子，
再将参数写入 attention config 供 CP member 使用：
`ulysses_cp_size`、`kv_cp_size` 和 `ring_cp_size` 的乘积须等于 `accelerator.cp_size`。
`cp_comm_overlap` 默认关闭。支持纯 Ulysses、KV AllGather、两者混合、纯 Ring 和 Ulysses+Ring；
KV AllGather 与 Ring 不能同时使用多 rank 域。CP1 选择 local 成员。gate 始终存在，不需要额外开关。
对已启用因果滑窗的层，还可使用 [GQA 邻卡配置](../grouped_query_attention/README.md#neighbor-sliding-windows)。
`window_a2av` 和 `window_p2p` 保留本地 gate，在恢复各行有效位置后应用门控。
Qwen3.5 MoE 应使用其对应的 source_type；完整示例见
[稠密模型配方](../../../../models/qwen3_8/recipes/train_online_p2p_kv_allgather.yaml) 和
[MoE 配方](../../../../models/qwen3_6_moe/recipes/train_online_p2p_kv_allgather.yaml)。

## 文件职责

| 文件 | 作用 |
| --- | --- |
| [gated_grouped_query_attention.py](gated_grouped_query_attention.py) | 带 gate 的参数布局、checkpoint 转换与输出数学 |
| [gated_grouped_query_attention_family.py](gated_grouped_query_attention_family.py) | local/CP 选型，复用 GQA 布局和能力校验 |
| [cp_gated_grouped_query_attention.py](cp_gated_grouped_query_attention.py) | 组合 GQA 的 CP 流程与 gated 数学实现 |

## 执行流程

```text
QKV/gate 投影、QK Norm/RoPE → 输入交换 → FA → 恢复本地 O → 乘 sigmoid(gate) → 输出投影
```

gate 保持本地 token 顺序，在 O 恢复后逐通道相乘。`cp_comm_overlap` 沿用 GQA 的 Ulysses/KV 调度和 Ring 通信；
gate 来自融合投影，不使用 gated MLA 的独立 gate 投影调度。

## 支持范围

- 当前要求 Q/K 与 V 的 head width 相等；Q/KV 头数均须能被 TP 整除，TP-local Q 头数须能被 U 整除。
- KV 头数不足以均分给 Ulysses 时，复用 GQA 的最小均匀复制；gate 不复制，参数和 checkpoint 布局不变。
- packed、padding mask、位置表和 CP cache 限制沿用 [GQA 支持范围](../grouped_query_attention/README.md#supported-layouts)。
- Ring 路径限制沿用 GQA：不支持显式 attention mask、训练 dropout、sliding window、KV cache、自定义 scaling 和 attention weights。
- 此模块处理 Qwen3.5 full attention；完整混合模型中的 GDN 和其他层需要各自的配方支持。
