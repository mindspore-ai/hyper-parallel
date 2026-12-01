# Qwen3-Omni 模型族适配

[English](README.md) | **简体中文**

Qwen3-Omni 是阿里的任意到任意多模态 MoE 模型（文本 / 图像 / 音频 / 视频输入，带可选的语音生成
talker）。其 thinker 内嵌视觉塔、音频塔与稀疏 MoE 解码器；训练时关闭音频输出
（`enable_audio_output=false`），仅 thinker 参与训练。本目录是 HyperParallel 对该族的适配层：
stock modeling 修复、派生缓冲物化、视觉 FSDP2 单元声明、音视频数据变换与训练 recipe 都收敛在这里。

## 注册身份

| 项目 | 值 |
|---|---|
| HyperParallel 族名（`models/<family>/` 目录名） | `qwen3_omni` |
| HF `config.model_type`（checkpoint 实际值） | `qwen3_omni_moe` |
| HF `architectures` | `Qwen3OmniMoeForConditionalGeneration` |
| 实现来源 | 家族 modeling 源（`modeling_qwen3_omni.py`，stock Transformers 4.57.1 + 4 个 NPU 修复内联），以 codegen `generated/` bundle 形态分发；stock Transformers 类仅服务 `force_hf: true` 路径 |

HF checkpoint 的 `model_type` 带 MoE 后缀而族目录不带；`hyper_parallel/models/registry.py` 通过
`_FAMILY_DIR_ALIASES`（`qwen3omnimoe → qwen3_omni`）完成映射，`get_model_adapter()` 对
`qwen3_omni` / `qwen3_omni_moe` / `Qwen3OmniMoeForConditionalGeneration` 三种拼写都能解析。

## 目录结构

```text
models/qwen3_omni/
├── __init__.py                      # get_adapter_spec() 入口
├── modeling_qwen3_omni.py           # 家族 modeling 源：stock 4.57.1 qwen3_omni_moe + 4 个破坏 NPU
│                                    #   训练的缺陷内联修复（训练前向、packed audio、patch-embed
│                                    #   Conv3d→Linear、deepstack 2-D mask）；generated/ bundle 的
│                                    #   codegen 事实源
├── generated/                       # 从 modeling 源构建的 codegen bundle：
│   ├── modeling_Qwen3_Omni_Moe_gen_npu.py   # banner + modeling 正文逐字（默认构建路径）
│   └── modeling_Qwen3_Omni_Moe_gen_npu.py.diff
├── adapter/
│   ├── __init__.py                  # QWEN3_OMNI_MODEL_TYPES：运行时守卫接受的 model_type 拼写
│   ├── model_patches.py             # force_hf 路径的 stock Transformers 修复（训练前向、packed
│   │                                #   audio、patch-embed Linear 路由、deepstack 2-D mask）
│   ├── materialization.py           # 派生位置缓冲（rotary inv_freq、音频 sinusoids）的重建
│   │                                #   recipe——stock CPU fp32 值，切分前声明
│   ├── omni_randinit.py             # 随机初始化构建（HyperAutoModelForMultimodalLM.from_config）
│   ├── policies/
│   │   └── sharding.py              # 家族 planner 规则：talker shared_expert_gate REPLICATED、
│   │                                #   隔离的模态子树根
│   ├── encoder_parallel.py          # EncoderParallelAdapterSpec：面向 planner 的 isolated_subtrees
│   │                                #   （encoder-parallel 运行时快速失败——未实现）
│   ├── conversion/
│   │   ├── __init__.py              # 导出家族替换工厂
│   │   └── module_replacement.py    # 稀疏 MoE 块替换到共享 GroupedExperts
│   ├── data/
│   │   └── transform_fn.py          # Qwen3OmniTransform：音频/视频/图像 SFT 记录变换
│   └── registration.py              # ModelAdapterSpec + register_custom_model：replacements +
│                                    #   materialization + stock_model_patches + fsdp_wrap_modules
│                                    #   + sharding_rules + encoder_parallel
└── recipes/
    └── train.yaml                   # 单机 8 卡 SFT recipe（注释掉的 plan_overrides MoE 替换段）
```

## 适配内容

- **家族 modeling 源 + codegen bundle**（`modeling_qwen3_omni.py` → `generated/`）：stock
  Transformers 4.57.1 `qwen3_omni_moe` modeling 内联修复 4 个破坏 NPU 训练的缺陷——只有生成用
  包装而无训练 `forward`、packed audio 死分支、NPU 反向段错误的 patch-embed Conv3d（路由为等价
  Linear——前向逐位一致、权重存储梯度相同）以及 deepstack 3-D mask 联合分支崩溃。codegen 管线把
  该源编译为 `generated/` bundle（banner + 正文逐字，`.diff` 仅 banner）；非 `force_hf`
  默认经 custom-model 注册解析到家族 modeling 源。`adapter/model_patches.py`
  仅在 `force_hf: true` stock 路径承载同样修复；每个补丁守卫在缺陷 stock 形态上，已修复的 modeling
  不受影响，且整套补丁幂等。
- **严格 plan 覆盖**（`adapter/policies/sharding.py` + `adapter/encoder_parallel.py`，经
  `sharding_rules` / `encoder_parallel` provider 声明）：omni 模态外围（音频塔、视觉塔、talker
  codec 栈、波形解码器）没有 boundary-template 语义，planner 会留下 843 个 uncovered 可训练参数。
  家族规则把 20 个 talker `shared_expert_gate` 参数标为 REPLICATED，并把 8 个模态子树根声明为
  `isolated_subtrees`——每个根获得整树 all-Replicate 显式 spec（共 440 个模块 spec，严格覆盖
  通过）。
- **派生缓冲物化**（`adapter/materialization.py`，经 `materialization` provider 声明）：
  `to_empty()` 会抹掉 checkpoint 未持久化的非持久缓冲（thinker/视觉 rotary `inv_freq`、音频
  sinusoid `positional_embedding`）。provider 注册捕获 stock `__init__` CPU fp32 精确值的重建
  recipe；通用 dtype 路径在 `model_init_dtype` 转换后恢复 fp32 来源的可重建缓冲，保持与直接
  `from_pretrained` 模型的逐字节一致（stock Transformers 用显式 `.float()` 计算它们）。
- **视觉 FSDP2 单元**（`fsdp_wrap_modules` provider）：omni 的 `visual` 分支不在 HF decoder 容器
  约定之内；`patch_embed` 与 `merger` 被声明为显式 FSDP2 子单元，使它们的 all-gather hook 在
  自己的 `__call__` 上触发。
- **数据变换**（`adapter/data/transform_fn.py`，`Qwen3OmniTransform` +
  `build_qwen3_omni_transform`）：音频/视频/图像 SFT 记录走共享 Omni 数据管线
  （`hyper_parallel.data.omni.build_online_omni_mapping_dataset` + `data.batching` 的
  collation/batching）；家族内只保留 Qwen3-Omni 特有的渲染/编码
  （`adapter/data/chat_transform.py`）与批量字段适配（`adapter/data/collate_fn.py`）。recipe
  通过 `dataset.data_transform._target_` 直接引用，无需改注册。
- **稀疏 MoE 替换**（`adapter/conversion/module_replacement.py`，经 `replacements` provider 声明，
  取消注释 `recipes/train.yaml` 的 `plan_overrides` 段即生效）：stock 块用逐专家 Python 循环路由
  专家。声明式 override 把整块换成家族块——router 数学逐字保留（`gate` Linear 复用同一实例），
  专家计算路由到共享 `components.modules.GroupedExperts` grouped-GEMM 模块（打包
  `gate_up_proj` / `down_proj` 3-D 参数，内核来自 `components.functional`）。块的 checkpoint
  converter 在加载时打包逐专家 Linear 权重，原 HF checkpoint 原样加载。家族不自造内核；不声明
  override 则跑 stock eager 循环。
- **Compile 容器**：族在模型类上声明 `get_compile_layers()`（`thinker.model.layers` /
  `talker.model.layers`），满足 `distributed.compile` 的模型侧契约。

## 已知硬件验证边界（单机 910B2 实测，2026-11）

- **stock patch-embed `Conv3d` 在 NPU 反向段错误，已路由为等价 `Linear`**：家族补丁把视觉
  patch embedding 改写为数学等价的线性形式（前向逐位一致、权重存储梯度相同）。Ascend 上
  不得恢复 stock 路径；补丁守卫在缺陷 stock 形态上，已修复的 modeling 不受影响。
- **30B 规模在 64G 卡上必须开 CPU offload**：FSDP2 全分片 8 卡但关掉 offload 时，bf16 参数 +
  梯度 + fp32 AdamW 状态连同激活超出 64G 预算。recipe 默认 `fsdp_config.enable_offload: true`；
  8 × 910B2（64G）实测开 offload 后单卡峰值约 9G，不开则 OOM。
- **`max_seq_len` 受显存而非正确性约束**：已验证 SFT 为 `max_seq_len: 1024`、
  `micro_batch_size: 1` / `global_batch_size: 8`。更长序列在该规模下预期可放但未验证；
  调大前先扩批。
- **稀疏 MoE grouped-GEMM 替换默认关闭**：取消注释 `recipes/train.yaml` 的 `plan_overrides`
  段即生效，专家计算路由到共享 `GroupedExperts` 模块。默认 eager 逐专家路径是数值验证过的
  配置；替换路径验证的是 step 0 loss parity（与 eager 路径逐位一致），未做端到端收敛验证。

## 依赖与资产前置

- **本族携带派生自 Transformers 原生实现的 modeling 源**。bundle 内的
  `modeling_qwen3_omni.py` 是 stock Transformers 4.57.1 `qwen3_omni_moe` modeling
  （`trust_remote_code: false` 语义，checkpoint `auto_map` remote code 刻意不用）加 4 个 NPU
  修复；由其构建的 codegen `generated/` bundle 是默认构建路径。stock Transformers 类仅在
  `force_hf: true` 下直接使用。编辑 modeling 源后重新生成 bundle 需要与源基线匹配的
  transformers 版本的 stock 类。
- **权重必须为 BF16**：集成对官方 `Qwen/Qwen3-Omni-30B-A3B-Instruct` BF16 版验证。加载为
  严格模式——key 或 shape 不匹配直接报错，这同时在线上验证原生实现与官方权重结构一致。
- **训练关闭音频输出**（`enable_audio_output: false`）：仅 thinker（视觉塔 + 音频塔 +
  稀疏 MoE 解码器）可训练。talker / code2wav 语音生成栈在本集成中仅用于推理。
- recipe 默认指向公开 Hugging Face 资源（`Qwen/Qwen3-Omni-30B-A3B-Instruct`）；本地或离线
  checkpoint 与数据集经命令行 dotted override 传入，launcher 即如此使用。

## 使用 Recipe

`recipes/train.yaml` 面向**单机 8 卡昇腾 NPU**：FSDP2 `dp_shard_size: 8`
（`tp = cp = ep = pp = 1`）、`GBS 8 = 8 × MBS 1`、`max_seq_len: 1024`、bf16、AdamW 1e-5 cosine。
端到端 ScienceQA SFT 示例把同一 recipe 与 launcher 打包在一起：

```bash
# 单机 8 卡。本地 / 离线资源经环境变量设置。
MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
DATA_PATH=/path/to/scienceqa/train.json \
CKPT_DIR=/path/to/checkpoints \
    bash hyper_parallel/models/qwen3_omni/recipes/run_train.sh
```

前置与注意事项：

- 需要 Qwen3-Omni-30B-A3B BF16 checkpoint（配置、processor 与权重同目录）及 ScienceQA 格式
  标注文件。`MODEL_PATH` / `DATA_PATH` / `CKPT_DIR` 不改 yaml 即可覆盖 recipe 默认值；
  `N_EPOCHS` 缩放 `training.train_iters`（launcher 注释按 2048 条子集算 `256 × N_EPOCHS`）。
- `trust_remote_code` 保持 `false`——本族面向 Transformers 原生实现。
- VLM 数据管线要求 `tp = cp = pp = 1`；该规模下并行计划仅 FSDP2 分片可变。

## 测试

| 测试 | 覆盖 |
|---|---|
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_adapter_contracts.py` | 适配器契约：三种拼写身份解析、provider 声明、视觉 FSDP2 单元命名、补丁幂等、fp32 缓冲跨 dtype cast 恢复 |
| 8 卡 step-0 / 16-iter NPU parity 训练 | codegen-bundle 路径 vs 运行时补丁路径：同 seed/优化器/数据，step-1 loss 偏差在 bf16 噪声内（-0.58%）、0 NaN、步时无回退 |
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_moe_replacement_contracts.py` | 稀疏 MoE 替换契约：stock 布局校验、GroupedExperts 打包构造、checkpoint 打包 converter、注册标记 |
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_full_network.py` | 全量网络：tiny 真实 thinker 双路径——默认 eager forward/backward/梯度触达、替换路径打包拓扑 + logits 对账 + 打包参数梯度、checkpoint converter 往返（CPU 参考内核；NPU 逐位对账由 8 卡 step-0 承担） |

## Recipes

单机 8 卡 SFT recipe 见 [recipes/train.yaml](recipes/train.yaml)。
端到端 ScienceQA SFT 训练启动脚本见
[recipes/run_train.sh](recipes/run_train.sh)。
