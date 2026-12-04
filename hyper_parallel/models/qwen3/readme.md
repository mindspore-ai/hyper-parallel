# Qwen3 Dense

本目录包含 Hyper-Parallel 的 Qwen3 Dense 本地模型实现、模块族替换规格、训练 recipe 和 Codegen 产物。训练入口使用 HP 注册的
`Qwen3ForCausalLM`，并根据 `qwen3_spec.py` 将指定模块替换为 HP 通用模块族。

## 目录结构

```text
hyper_parallel/models/qwen3/
├── __init__.py                         # 从共享模型注册表获取 Qwen3 spec
├── qwen3_modeling.py                   # HP 维护的 Qwen3 模型实现
├── qwen3_spec.py                       # 模型注册及默认模块族替换规则
├── recipe/
│   ├── qwen3_single_node.yaml           # 单机 8 卡训练配置
│   └── run.sh                           # 单机训练启动脚本
└── generated/                          # Codegen 产物，不要手工编辑
    ├── __init__.py
    ├── modeling_Qwen3_gen_npu.py
    ├── modeling_Qwen3_gen_npu.py.diff
    └── modeling_Qwen3_gen_npu_standalone.py # 上游生成的 standalone 版本
```

## 模型与模块替换

`qwen3_modeling.py` 在 HP 内定义 Qwen3 RMSNorm、MLP、RoPE、attention、decoder layer、base model 和任务模型类，不是直接转发
Transformers 的 `Qwen3ForCausalLM`。模型实现使用 Transformers 提供的 `Qwen3Config`、模型基类、缓存、mask、generation 和输出类型。
源文件保留 Apache-2.0 声明、Qwen/Hugging Face 上游版权信息和上游版本信息，并以独立版权行标记 HP 修改。

`qwen3_spec.py` 注册模型身份与本地模型类，并声明四类默认替换：

| Qwen3 模块路径 | HP 模块族 | 配置 |
| --- | --- | --- |
| `model.rotary_emb` | `RotaryEmbedding` | 默认配置 |
| `model.layers.*.self_attn` | `GroupedQueryAttention` | `fuse_qkv: false`，保留 Q/K/V 独立投影 |
| `model.layers.*.mlp` | `SwiGLUMLP` | `state_layout: separate`，保留 gate/up/down 参数布局 |
| `model.layers.*.input_layernorm`、`model.layers.*.post_attention_layernorm`、`model.norm` | `RMSNorm` | `cast_order: before_weight` |

Embedding、decoder layer、模型主体和 LM head 没有声明独立替换规则，仍由本地 Qwen3 模型实现提供。参数转换与并行布局由 HP 通用
模块族处理。Codegen 的共享源码渲染入口位于 `hyper_parallel/codegen/inline/component_source.py`；RL Unified Attention 的 Qwen3
函数式替换入口位于 `hyper_parallel/rl/rl/unified_execution/models/qwen3.py`。

## 单机训练

先准备本地 HF checkpoint（模型配置、tokenizer 和权重）以及 JSONL 文本数据，每行至少含有 `text` 字段。将 recipe 中的
`/path/to/...` 替换为本机绝对路径，并把 `ENV_USE_ROOT` 设置为 `env_use` 安装目录，然后从任意工作目录启动：

```bash
export ENV_USE_ROOT=/path/to/env_use
source "$ENV_USE_ROOT/env.sh" 9.2.0 2.13.0
bash hyper_parallel/models/qwen3/recipe/run.sh
```

`NPROC_PER_NODE` 可覆盖默认的 8 个进程；额外的 Trainer dotted override 会由 `run.sh` 原样传给训练入口。recipe 使用单机
`TP2 × DP4`、BF16 FSDP 参数计算、FP32 梯度规约和 FP32 optimizer main params。`epochs: 1` 与 `max_steps: 3` 表示一个 epoch、
最多 3 个 optimizer step；该配置用于短流程 bring-up。数据使用 Online 路径并显式设置 `repeat: true`。

## Codegen

在仓库根目录使用同一环境和 recipe 生成 bundle：

```bash
source "$ENV_USE_ROOT/env.sh" 9.2.0 2.13.0
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/qwen3/recipe/qwen3_single_node.yaml
```

生成文件包括完整 bundle 和对应 `.diff`。重新生成会覆盖 `generated/`；模型实现和替换规则的修改应落在源文件或 spec 中。
