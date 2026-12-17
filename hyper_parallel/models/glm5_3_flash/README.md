# GLM 5.3 Flash 文本训练

本目录对应官方 [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)。
HF 配置的 `model_type: glm5_next`、`Glm5NextForConditionalGeneration` 和权重名称保持不变。

本目录的 [recipes/train_sparse_offline.yaml](recipes/train_sparse_offline.yaml) 使用公共 TextTrainer 和默认 `ModelOutputLoss`。默认配置按连续、无 padding 的文本样本运行，
不在样本内部重置 recurrent/PLE 状态。
将模型配置、tokenizer 和 indexed 数据路径换成实际资源后，通过 `scripts/train_lm.py` 启动。
数据需是此仓库支持的 indexed token 格式；模型与词表必须匹配。

```yaml
model:
  config:
    indexer_loss_coeff: 0.01
    architectures: [Glm5NextForConditionalGeneration]
accelerator:
  tp_size: 1
  cp_size: 1
```

官方配置中的 `architectures` 用于选择原生模型类；从零创建配置时也应设置示例中的值。
`indexer_loss_coeff` 控制 indexer KL，0 表示关闭。CP 由模块族按 mesh 自动选择；
FSDP 继续使用公共 `fsdp_config`。
算子后端配置见[attention 模块](../../components/modules/attention/kpool_sparse_attention/README.md)。

模型入口由 `glm5_3_flash_spec.py` 声明默认模块替换、参数布局和派生状态；
`modeling_glm5_3_flash.py` 保留 HF 模型组合，只让文本 decoder 直接传递 packed 边界，
避免先创建稠密 attention mask。LM head、HF loss 和 checkpoint 参数名沿用原模型。

indexed-attention 文本训练可组合 TP、AG CP 与 FSDP；`sequence_parallel` 控制 TP 的序列并行。
TP 复用公共 embedding/普通 MLP/LM-head 布局；GR/mHC 与原生融合 MoE 参数保持复制。EP/PP 尚未接入。
混合 GDN/KDA、PLE 的文档状态重置以及多模态 CP 未在此配置中接入。
词表维度需满足所选 TP 与 FSDP 参数切分的整除要求；监督 loss 沿用公共 Trainer 契约。

正式混合模型保持 HF 的 KDA＋KPool＋mHC＋MLP/MoE 计算顺序和参数名称。
本配置使用四卡 FSDP2×CP2：`model.config.use_linear_attention_module: true`
启用公共 KDA，顶层 `ops.kda` 和 `ops.causal_conv1d` 选择 `ascendc`，`model.config.mhc_backend: cann` 启用公共 mHC pre/Sinkhorn
及解码器适配；post 及其反向算子由 `ops.mhc_post: cann` 选择，稀疏 attention/indexer/KL 同样由 `ops` 配置选择。
KDA 使用 Ulysses CP，KPool 使用 local-Q/global-KV AG，mHC 逐 token 执行。
GLM 的合并卷积与嵌套 forget gate 参数映射位于 `modeling_glm5_3_flash.py`，
模块族选型与注册位于 `glm5_3_flash_spec.py`。它复用公共 KDA 算法与 Ulysses 调度，
不在公共 KDA 中加入 GLM 来源判断，也不重命名 checkpoint 参数。
需安装 `fla_npu` 和官方 ops-transformer master 中支持 mHC V2 的算子包与 Python 包；
仅有较旧 CANN 的 mHC 接口不足以运行此配置，不会静默切回 eager。

混合模型支持 FSDP、CP、full checkpoint 和梯度累计，当前要求 TP=EP=PP=1、连续无 padding 文本。
混合模型的 packed 状态重置、多模态、MTP、官方全尺寸权重加载和长稳训练仍需验证。

仅包含 indexed attention、没有 recurrent/PLE 状态的模型，可以恢复 packed 配置：
数据与 `get_batch` 的 `reset_position_ids: true`、数据的 `reset_attention_mask: true`，
并为 `get_batch.runtime_input_adapter` 设置 `hyper_parallel.data.batching.runtime_input.PackedAttentionRuntime`。
不要把 attention 的 packed 能力直接套到混合模型。

Teacher 保存/offload 复用 `activation_checkpoint.full.exclude_region.save/swap`，
目标为 `self_attn.indexer.teacher`；只选择实际 full indexer 层，编号按全局 checkpoint 顺序填写。
最后一个 swap 组留在设备，不设置此选项则重算 teacher。

GLM 5.3 Flash 的 `deepseek_sparse_attention` 层名与 `indexed_attention` 一样接入 KPool；其余 KDA 层不被稀疏 attention 替换。
