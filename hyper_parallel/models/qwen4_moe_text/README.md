# Qwen4Moe 文本训练

使用 Transformers **5.26.0** 的正式 `Qwen4MoeTextConfig` 和原生文本 decoder，
保留 GDN＋QSA＋GR＋MoE＋配置指定的 PLE、embedding、LM head 与 HF loss。QSA 接入公共模块族和 indexer KL，
GR 复用上游 `common/gated_residual.py`，不重新定义权重名称或复制参数。

使用 [四卡 FSDP2×CP2 配置](recipes/train_sparse_offline.yaml)，填入模型配置和数据路径：

```yaml
model:
  _target_: hyper_parallel.models._transformers.HyperAutoModelForCausalLM.from_config
  config:
    _target_: transformers.Qwen4MoeTextConfig.from_pretrained
    pretrained_model_name_or_path: /path/to/model-config
    local_files_only: true
    architectures: [Qwen4MoeForCausalLM]
    indexer_loss_coeff: 0.01
    linear_attention_backend: ascendc
    gated_residual_backend: ascendc
  torch_dtype: float32
  attn_implementation: eager
```

- `modeling_qwen4_moe_text.py`：组合原生文本模型，并提供 PLE 有限历史的 CP 成员。
- `qwen4_moe_text_spec.py`：声明 QSA/GDN/GR 替换、布局和 meta 状态重建，复用 Exp 入口的共同契约。
- 模型计算仍是 HF decoder 的顺序；没有单独的 Trainer、LM loss 或 checkpoint 权重格式。

当前整模型范围是连续、无 padding 的文本训练，支持 FSDP＋CP、full checkpoint 和梯度累计；
TP=EP=PP=1。GDN 复用公共模块的 Ulysses CP，QSA 使用 local-Q/global-KV 的 AG CP，GR 逐 token 执行。
PLE 只交换 n-gram 与短卷积所需的左侧历史；每片长度不得小于两者合计的历史宽度。

GDN 的门控递归与短卷积使用 `fla_npu` Ascend C 后端；GR 使用官方 ops-transformer 的
`text_gated_residual`；QSA、indexer 与 KL 使用 `ops` 中显式选择的 CANN 后端。
需要安装匹配设备的算子包及 Python 包；缺失时直接报错。GR 的低秩维度应满足融合算子的 16 对齐要求。
`attn_implementation: eager` 是 HF 模型构造设置，不覆盖这里显式选择的模块后端。

混合模型的 packed 状态重置、TP、多模态、MTP、完整官方权重加载及长稳训练未验收。
稀疏模块已有的 TP/packed 能力不等于整个混合模型已支持这些组合。
Teacher 保存/offload 继续使用公共 checkpoint 配置，参见 [训练说明](../qwen4_exp_text/recipes/README.md)。
