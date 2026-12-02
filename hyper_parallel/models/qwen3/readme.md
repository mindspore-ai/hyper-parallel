# Qwen3 Dense 接入

此目录在 HP 中实现并注册 Qwen3 Dense 网络，网络结构以 Transformers Qwen3 为参考。`qwen3_modeling.py` 中定义
Qwen3 网络类，依赖 Transformers 的通用模型基类、attention/cache/mask 工具和 Qwen3Config；不会把 HF 的 Qwen3
模型类直接转发或当作训练模型。adapter 将注意力、SwiGLU 和 RMSNorm 替换为 HP 通用模块，并声明 TP 参数角色。

## 文件布局

```text
hyper_parallel/models/qwen3/
├── qwen3_modeling.py             # HP 本地实现的 Qwen3 网络
├── qwen_spce.py                  # 替换后 SwiGLU 参数的 TP 切分角色
├── adapter/
│   ├── registration.py           # Qwen3 ModelAdapterSpec
│   ├── conversion/module_replacement.py
│   ├── policies/sharding.py      # 并行规格兼容入口
│   ├── runtime/attention.py      # Qwen3 attention runtime contract
│   └── codegen.py                # Codegen 组件源码渲染器
├── recipe/qwen3_single_node.yaml # 单机 8 卡功能 bring-up recipe
└── generated/                    # 由 HP Codegen 生成；不要手工编辑
```

`qwen3_modeling.py` 中的 RMSNorm、MLP、RoPE、attention、decoder layer、base model 和 causal-LM 类由 HP 本地维护，
按 Apache-2.0 条款保留 Qwen/Hugging Face 上游署名。Qwen3Config 和通用 Transformers 工具仍从 Transformers 导入。
适配代码面向仓库要求的 env_use CANN 9.2 / PyTorch 2.13 环境中的 Transformers API，并用同权重 CPU 前向与该环境的
HF Qwen3 实现进行 parity 测试。

## 启动单机训练

先准备本地 HF checkpoint（包含模型配置、tokenizer 和权重）及 JSONL 文本数据。每行至少包含 `text` 字段；
配方不隐式下载模型或数据。将 YAML 中两个 `/path/to/...` 分别改为本地绝对路径，然后在 HP 仓库根目录运行：

```bash
source /home/wyd/env_use/env.sh 9.2.0 2.13.0
torchrun --standalone --nproc_per_node=8 \
  scripts/train_lm.py hyper_parallel/models/qwen3/recipe/qwen3_single_node.yaml
```

配置对应单机 `TP2 × DP4`、BF16 FSDP 参数计算、FP32 梯度规约和 FP32 optimizer main params；3 个 optimizer step
只用于检查加载、模块替换、前后向和数据通路。用户可在启动命令末尾追加 Trainer dotted override。

## YAML 说明

- `plan_overrides` 覆盖 HP 本地 Qwen3 的 `self_attn`、`mlp` 和 RMSNorm 模块。`source_type` 检查本地模型类，
  `adapter/registration.py` 注册自定义模型类，避免 HyperAutoModel 回退到 HF AutoModel。
- Attention 复用 `GroupedQueryAttention` 及其 QKV 转换和 TP/CP 语义；SwiGLU 复用 `SwiGLUMLP`；Norm 复用融合
  `RMSNorm`。源模块的权重/配置由 replacement executor 注入，不在 `model` 顶层复制每层参数。
- `qwen_spce.py` 为新建的 `linear_fc1.weight` 声明 fused gate/up TP 角色，为 `linear_fc2.weight` 声明 row-wise
  角色。原始 Q/K/V 的分片与权重变换由 GQA family 提供。
- `TP2` 要求 Q/KV heads 和 MLP projection 切分满足整除约束；改动 TP/CP/DP 时同步检查模型配置、mesh 与
  `global_batch_size`。不要仅凭 TP1 结果推断 TP2 正确。
- `local_files_only: true` 使训练从已经存在的本地模型/tokenizer 读取资源。`data_path` 必须指向准备好的本地 JSONL。

## Codegen 产物

使用与训练相同的 recipe，在 HP 仓库根目录生成代码：

```bash
source /home/wyd/env_use/env.sh 9.2.0 2.13.0
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/qwen3/recipe/qwen3_single_node.yaml
```

Codegen 通过 Qwen3 配置和 HP 本地模型类在 CPU/meta 上构建结构，不读取 checkpoint 权重、数据集或 NPU。生成文件
位于 `generated/`，包含 `modeling_Qwen3_gen_npu.py`、对应 `.diff` 和 `__init__.py`。完整生成文件包含模型类、模块替换
与并行 forward patch；diff 用于审阅对 HP 模型源的变更。当前 bundle 使用 2 层 tiny `Qwen3Config` 验证结构改写，
不是发布权重上的 shape/layout 验收。重新生成会替换整个 bundle，因此改动应落在建模文件、adapter 或 YAML，而不是生成文件。

## 精度与性能对比

精度和性能是独立验收项。当前交付包含实现与可执行 recipe，尚未取得同一权重、输入、dtype、拓扑下的运行记录；
以下结果不作 PASS 或性能收益声明。

| 对比项 | 参考 | 候选 | 当前状态 / 记录项 |
| --- | --- | --- | --- |
| 模块输出/梯度 | 同版本 Transformers Qwen3 | GQA、RMSNorm、SwiGLU 替换 | 待用相同权重和输入测最大绝对误差、relative L2、输入梯度及参数梯度 |
| 训练数值 | 未替换 HF 模型 | 本 recipe 的模块替换 | 待记录连续 step loss、FP32 global pre-clip grad norm、样本 hash 与配置 |
| 性能 | 相同模型、TP2 × DP4、dtype、batch、sequence length 的未替换实现 | 本 recipe 的替换实现 | 待在空闲 NPU 上成对测 step time、tokens/s、峰值显存；目前无可报告数值 |

本地 Qwen3 网络以 Transformers 源码快照 `9231b42` 为结构参考，并按当前 env_use Transformers API 做了适配；HP
adapter 与 recipe 对应 upstream master 快照 `6ad287d8`。训练精度和性能记录仍为空，版本变化时应重新生成并重新验收。

正式精度验收需从同一 checkpoint 出发，对齐输入和 optimizer state；比较损失与全局梯度范数，并覆盖目标并行拓扑。
性能对比保持拓扑和 workload 不变，先通过模块 parity，再报告多次运行的稳定吞吐和峰值显存。未保存这些证据前，
不可把 codegen 成功或 recipe 可解析表述为精度通过或性能提升。
