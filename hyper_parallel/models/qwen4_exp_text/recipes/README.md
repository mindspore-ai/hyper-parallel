# QSA 文本训练配置

本目录的 `train_sparse_offline.yaml` 使用公共 TextTrainer 和默认 `ModelOutputLoss`。默认配置按连续、无 padding 的文本样本运行，
不在样本内部重置 recurrent/PLE 状态。
将模型配置、tokenizer 和 indexed 数据路径换成实际资源后，通过 `scripts/train_lm.py` 启动。
数据需是此仓库支持的 indexed token 格式；模型与词表必须匹配。

```yaml
model:
  config:
    indexer_loss_coeff: 0.01
    architectures: [Qwen4ExpForCausalLM]
accelerator:
  tp_size: 1
  cp_size: 1
```

官方配置中的 `architectures` 用于选择原生模型类；从零创建配置时也应设置示例中的值。
`indexer_loss_coeff` 控制 indexer KL，0 表示关闭。CP 由模块族按 mesh 自动选择；
FSDP 继续使用公共 `fsdp_config`。
算子后端配置见[attention 模块](../../../components/modules/attention/qwen_sparse_attention/README.md)。

模型入口由 `qwen4_exp_text_spec.py` 声明默认模块替换、参数布局和派生状态；
`modeling_qwen4_exp_text.py` 保留 HF 模型组合，只让文本 decoder 直接传递 packed 边界，
避免先创建稠密 attention mask。LM head、HF loss 和 checkpoint 参数名沿用原模型。

indexed-attention 文本训练可组合 TP、AG CP 与 FSDP；`sequence_parallel` 控制 TP 的序列并行。
TP 复用公共 embedding/普通 MLP/LM-head 布局；GR/mHC 与原生融合 MoE 参数保持复制。EP/PP 尚未接入。
混合 GDN/KDA、PLE 的文档状态重置以及多模态 CP 未在此配置中接入。
词表维度需满足所选 TP 与 FSDP 参数切分的整除要求；监督 loss 沿用公共 Trainer 契约。

本 Exp 示例默认保留 HF recurrent 执行；没有配置融合后端时，不宣称线性 attention 使用了融合核。
正式 Qwen4 的融合 FSDP2×CP2 配置见 [dense](../../qwen4_text/README.md) 和
[MoE](../../qwen4_moe_text/README.md)：通过 `linear_attention_backend: ascendc`
替换为公共 GDN，`gated_residual_backend: ascendc` 选择公共 GR 融合后端。
正式 MoE 的 PLE 接入有限左历史交换。混合模型当前仍要求 TP=EP=PP=1、连续无 padding 文本，
packed 状态重置、多模态、MTP、官方全尺寸权重和长稳训练仍需验证。

仅包含 indexed attention、没有 recurrent/PLE 状态的模型，可以恢复 packed 配置：
数据与 `get_batch` 的 `reset_position_ids: true`、数据的 `reset_attention_mask: true`，
并为 `get_batch.runtime_input_adapter` 设置 `hyper_parallel.data.batching.runtime_input.PackedAttentionRuntime`。
不要把 attention 的 packed 能力直接套到混合模型。

Teacher 保存/offload 复用 `activation_checkpoint.full.exclude_region.save/swap`，
目标为 `self_attn.indexer.teacher`；只选择实际 full indexer 层，编号按全局 checkpoint 顺序填写。
最后一个 swap 组留在设备，不设置此选项则重算 teacher。

正式 Qwen4 dense/MoE 文本入口分别见 [Qwen4](../../qwen4_text/README.md) 和 [Qwen4 MoE](../../qwen4_moe_text/README.md)，要求 Transformers 5.26.0。
