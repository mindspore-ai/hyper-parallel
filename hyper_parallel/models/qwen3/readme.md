# Qwen3 Dense

本目录包含 Hyper-Parallel 的 Qwen3 Dense 模型实现、模型族适配规格、单机训练配方和 Codegen 产物。训练入口使用
HP 注册的本地 `Qwen3ForCausalLM` 实现，再由 `qwen3_spec.py` 将指定模块边界替换为 HP 通用模块族。

## 目录结构

```text
hyper_parallel/models/qwen3/
├── __init__.py                         # 从模型注册表获取 Qwen3 adapter spec
├── qwen3_modeling.py                   # HP 维护的 Qwen3 模型实现
├── qwen3_spec.py                       # 模型注册、模型身份和默认模块族替换规则
├── adapter/
│   ├── __init__.py                     # adapter 包说明
│   ├── codegen.py                      # 为 Codegen 渲染替换模块源码
│   └── conversion/
│       ├── __init__.py                 # conversion 包说明
│       └── module_replacement.py       # RL Unified Attention 使用的函数式替换入口
├── recipe/
│   └── qwen3_single_node.yaml           # 单机 8 卡功能 bring-up 配置
└── generated/                          # 已提交的 Codegen 产物，不要手工编辑
    ├── __init__.py
    ├── modeling_Qwen3_gen_npu.py
    └── modeling_Qwen3_gen_npu.py.diff
```

当前目录没有单独的 `adapter/registration.py`、`adapter/policies/sharding.py` 或 `adapter/runtime/attention.py`：模型身份、
替换规则和自定义模型注册集中在 `qwen3_spec.py`；并行布局和参数变换由被选中的 HP 通用模块族负责。

## 模型实现与注册

`qwen3_modeling.py` 在 HP 内定义 Qwen3 RMSNorm、MLP、RoPE、attention、decoder layer、base model 和任务模型类。它不是从
Transformers 转发 `Qwen3ForCausalLM`；模型实现由本目录维护。代码仍使用 Transformers 提供的 `Qwen3Config`、模型基类、缓存、
mask、generation 和输出类型等通用设施。

源文件保留 Apache-2.0 许可证声明和 Qwen/Hugging Face 上游版权信息，并记录参考模块、Transformers 基线版本及上游修订号；
HP 修改以独立版权行标明。生成的模型文件保留相同来源和许可证信息。

`qwen3_spec.py` 负责声明 `Qwen3ForCausalLM` / `qwen3` 的模型身份，注册本地模型类，并提供默认替换规则。`__init__.py` 中的
`get_adapter_spec()` 从共享模型注册表读取对应 spec。

## 模块族替换

当前默认 spec 只对以下四类模块边界声明替换：

| Qwen3 模块路径 | HP 模块族 | 配置目的 |
| --- | --- | --- |
| `model.rotary_emb` | `RotaryEmbedding` | 使用 HP 通用 RoPE 模块 |
| `model.layers.*.self_attn` | `GroupedQueryAttention` | `fuse_qkv: false`，保留 Q/K/V 独立权重布局 |
| `model.layers.*.mlp` | `SwiGLUMLP` | `state_layout: separate`，保留 gate/up/down 参数布局 |
| `model.layers.*.input_layernorm`、`model.layers.*.post_attention_layernorm`、`model.norm` | `RMSNorm` | 使用 `cast_order: before_weight` 对齐计算顺序 |

Embedding、decoder layer、模型主体和 LM head 等边界仍由本地 Qwen3 模型实现提供；没有在 spec 中声明为独立替换规则。TP 参数布局、
权重转换等由目标模块族实现，不再通过 Qwen3 专用的分片命名策略配置。

`adapter/codegen.py` 由 Qwen3 spec 的 Codegen provider 按需加载，用来渲染替换组件源码。`adapter/conversion/module_replacement.py`
保留函数式替换 API，仓库 RL Unified Attention 路径仍通过它调用 Qwen3 attention 替换；普通模型适配的默认替换规则则集中在
`qwen3_spec.py`。

## 单机训练

准备本地 HF checkpoint（模型配置、tokenizer 和权重）以及 JSONL 文本数据，每行至少含有 `text` 字段。该 recipe 使用本地资源，
不隐式下载模型或数据；先将配置中的 checkpoint 和数据路径替换为本机绝对路径，再从仓库根目录运行：

```bash
source /home/wyd/env_use/env.sh 9.2.0 2.13.0
torchrun --standalone --nproc_per_node=8 \
  scripts/train_lm.py hyper_parallel/models/qwen3/recipe/qwen3_single_node.yaml
```

配置为单机 `TP2 × DP4`，使用 BF16 FSDP 参数计算、FP32 梯度规约和 FP32 optimizer main params。`train_iters: 3` 用于功能
bring-up，覆盖模型/权重加载、模块替换、前后向和数据通路；它不是正式精度或性能验收结果。数据路径、模型路径和 tokenizer 路径均在
`recipe/qwen3_single_node.yaml` 中配置。

## Codegen

在仓库根目录使用该 recipe 生成代码：

```bash
source /home/wyd/env_use/env.sh 9.2.0 2.13.0
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/qwen3/recipe/qwen3_single_node.yaml
```

生成结果写入 `generated/`：`modeling_Qwen3_gen_npu.py` 是生成 bundle，`.diff` 用于查看 Codegen 相对本地模型源码所做的改写。
当前 bundle 中展开了两层 decoder 的结构；这只是当前提交的生成样例，不表示 Qwen3 支持的层数上限，也不是发布 checkpoint 的
权重或 shape/layout 验收结果。更改模型实现、替换规则或并行配置后，应重新生成；不要直接修改生成文件。

## 验证范围

`tests/ut/models/qwen3/test_qwen3_spec.py` 定义了本地模型与 Transformers Qwen3 在相同初始化权重下的 CPU logits/loss 对齐检查，
以及模型身份和四类替换规则检查。当前 recipe 是短步数功能配置。文档不据此声明训练精度通过或性能提升；正式对比仍需在相同权重、
输入、dtype、拓扑和 workload 下记录模块输出/梯度、训练数值、吞吐与峰值显存。
