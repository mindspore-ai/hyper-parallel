# Qwen3.8-Flash-Next 文本训练

本目录对应官方 [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)。
HF 的内部名称仍为 `qwen4_exp`，文本配置是 `Qwen4ExpTextConfig`，
`model_type` 为 `qwen4_exp_text`，文本模型类为 `Qwen4ExpForCausalLM`。
这些配置字段与 checkpoint 参数名称保持不变；目录按正式发布名称命名。

| 文件 | 作用 |
| --- | --- |
| `modeling_qwen3_8_flash_next.py` | 组合 HF 文本模型，传递稀疏文档边界，接入 PLE 的 CP 左侧历史 |
| `qwen3_8_flash_next_spec.py` | 注册模型，声明 QSA/GDN/GR 替换、布局、初始化与 checkpoint 区域 |
| `recipes/train_sparse_offline.yaml` | 四卡 FSDP2×CP2 的公共 Trainer 配置 |

模型保留 embedding、GDN＋QSA、GR、MoE、PLE、LM head 和 HF CE loss。
QSA、indexer、KL 由公共 attention 模块实现，算法不放入模型目录。

```yaml
model:
  config:
    _target_: transformers.Qwen4ExpTextConfig.from_pretrained
    pretrained_model_name_or_path: /path/to/model-config
    architectures: [Qwen4ExpForCausalLM]
    indexer_loss_coeff: 0.01
    use_linear_attention_module: true
    gated_residual_backend: ascendc
accelerator:
  tp_size: 1
  cp_size: 2
fsdp_config:
  dp_shard_size: 2
ops:
  gdn: ascendc
  causal_conv1d: ascendc
  pooled_indexer: cann
  block_sparse_attention: cann
  pooled_indexer_kl: cann
```

完整配置见 [train_sparse_offline.yaml](recipes/train_sparse_offline.yaml)。
填入模型配置、tokenizer 和 indexed token 数据路径后，通过 `scripts/train_lm.py` 启动。
从官方组合配置中只加载文本配置；此入口没有接入多模态训练。

GDN 使用公共 Ascend C core/短卷积与 Ulysses CP；QSA 保留 local Q，AllGather 主 KV 与池化 bank。
GR 为逐 token 运算；PLE 只交换 n-gram 和短卷积所需的左侧历史。
模型复用公共 Trainer、FSDP、checkpoint 和梯度累计。混合模型当前要求 TP=EP=PP=1、连续无 padding 文本，
recurrent/PLE 的 packed 状态重置、MTP、正式全尺寸权重及长稳训练仍需验证。
独立 QSA 的 packed/TP 能力不表示混合模型已经支持这些组合。

融合配置需要匹配设备的 `fla_npu` 及官方 ops-transformer 算子与 Python 接口，不会静默回退。
GR 后端沿用模型配置；若残差流为 FP32，只转换需要 BF16/FP16 的 mixer 分支，原残差旁路保持 FP32。
输出为 FP32 不表示融合计算与全 FP32 eager 逐位等价。

Teacher 保存或换出复用 `activation_checkpoint.full.exclude_region.save/swap`，
目标为 `self_attn.indexer.teacher`，只选择实际 full indexer 层并使用全局 checkpoint 层编号。
最后一个 swap 组留在设备；未设置时重算 teacher。
算子选择及 attention 边界见 [QSA README](../../components/modules/attention/qwen_sparse_attention/README.md)。
