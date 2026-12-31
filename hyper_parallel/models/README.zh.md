# HyperParallel 模型训练

[English](README.md) | **简体中文**

HyperParallel 模型训练提供由 YAML 配置驱动的文本与多模态 Trainer。`parse_training_args()` 将 YAML 和 CLI dotted overrides 解析为 `TrainerConfig`，`TextTrainer` 或 `VLMTrainer` 再根据配置构建训练组件并执行训练。分布式张量、模型分片和集合通信等底层能力由 HyperParallel Core 提供。

## 使用入口

- 安装要求、源码构建参数、CANN 与通信环境配置见 [安装指南](../../docs/installation.zh.md)。
- 训练启动方式见 [项目快速开始](../../README.zh.md#-快速开始)。
- 接入新的 HF 或自定义模型时，按 [模型接入验证指南](../../docs/guide/trainer/model_integration_validation.zh.md)完成精度与恢复验收。

## TrainerConfig 配置

[`TrainerConfig`](../trainer/config/trainer.py#L47-L114) 中由当前 Trainer 主路径使用的配置区域如下：

| 配置字段 | 作用 | 相关文档 |
|---|---|---|
| `model` / `peft` | 配置模型构建入口、预训练权重、数据类型、注意力实现和 PEFT | — |
| `training` | 配置训练步数、batch、随机种子、梯度裁剪及日志和评估周期 | — |
| `accelerator` / `fsdp_config` | 配置并行拓扑和 FSDP/HSDP 参数分片 | — |
| `mixed_precision` | 配置 Trainer 混合精度开关 | — |
| `plan_overrides` | 按模块匹配规则替换模型组件或覆盖并行计划 | — |
| `activation_checkpoint` | 配置激活重计算与换入换出 | [Activation Checkpoint](../../docs/guide/activation_checkpoint.zh.md) |
| `compile` | 配置模型编译 | — |
| `dataset` / `dataloader` | 配置模型资产、样本转换、数据集读取、batch 组装和模型输入 | [Dataset / DataLoader](../data/README.zh.md) |
| `loss_fn` / `optimizer` / `lr_scheduler` | 配置损失计算、参数分组、优化器和学习率策略 | — |
| `checkpoint` | 配置模型、优化器和训练进度的保存与恢复 | [Distributed Checkpoint](../../docs/guide/high_availability/distributed_checkpoint.zh.md) |
| `debug` / `profiler` / `wandb` | 配置数据与数值检查、性能采集和训练指标上报 | — |

字段解析、`Target` 和 CLI dotted override 规则见 [YAML Trainer 配置结构](../../docs/guide/trainer/yaml_config.zh.md)；外部组件的接入方式见 [二次开发指南](../../docs/guide/trainer/custom_component.zh.md)。

## 声明初始化规则

在 `ModelAdapterSpec.initialization` 注册返回 [InitializationPolicy](initialization.py) 的函数。
函数在替换前读取源模型配置，按替换后的逻辑参数名声明规则。返回 `None` 可保留原有初始化流程。
实际接入见 [Kimi K3](kimi_k3/kimi_k3_spec.py) 和 [Qwen3.5 文本模型](qwen3_5/components/initialization.py)。

组件通过 `initialization_rules()` 或 `ModuleFamily.initialization` 声明相对于自身的参数名。
下面的组件为投影权重指定正态分布的均值和标准差，将偏置置零，对衰减参数先均匀采样再取自然对数。

```python
from hyper_parallel.components.modules import initialization as init_rules

def initialization_rules(self):
    return {
        "proj.weight": init_rules.normal(mean=0.0, std=self.config.initializer_range),
        "proj.bias": init_rules.zeros(),
        "A_log": init_rules.uniform(a=0.01, b=16.0, take_log=True),
    }
```

[声明接口](../components/modules/initialization.py)还提供 `ones()` 和 `constant(value=...)`。
规则优先级从高到低依次是模型 `overrides`、源模型 `source_rules`、组件默认值、叶子模块默认值。
物化后，框架对共享参数只执行一次初始化，并在持有词表 padding 行的分片上将该行清零。
已经加载的权重和外部管理的参数保留原值。

如果公式依赖维度或层数，可以先计算分布参数，再返回内置声明。
其他操作可用 `init_rules.custom(nn.init.orthogonal_)` 传入 PyTorch 初始化函数或自定义函数。
函数在 `no_grad` 下只原地写入传入的张量，保持存储和布局，返回原张量或 `None`。
请避免捕获模型或参数引用，同一优先级的共享参数应复用同一个声明对象。
自定义函数默认只接收普通张量。只有函数能直接处理 DTensor 的分片和随机数语义时，
才使用 `init_rules.custom(fn, supports_dtensor=True)`。框架不会自动聚合完整权重，回调失败时也不会回滚已写数据。

## 模块结构

```text
hyper_parallel/
├── models/          # 模型族适配层（adapter + recipes/train.yaml）、对外入口与 _transformers 模型构建
├── trainer/         # YAML 解析、TrainerConfig、组件构建、训练循环与生命周期
├── components/      # 优化器、损失函数、checkpoint、高性能 modules/functional 与量化
├── data/            # 数据集读取、样本转换与 dataloader
└── distributed/     # 分布式模型构建、并行计划应用与激活管理
```

模型族的替换工厂、CP/EP 规则和训练入口收敛在 `models/<family>/` 下；当前交付
`models/qwen3_moe/recipes/train.yaml`、`models/deepseek_v32/recipes/train.yaml`、
`models/kimi_k26/recipes/train.yaml`（Kimi-K2.6 多模态，4 超节点 / 512 卡主线配方，
家族说明见 [`models/kimi_k26/README.md`](kimi_k26/README.zh.md)）与
`models/qwen3_omni/recipe/qwen3_omni_single.yaml`（Qwen3-Omni 多模态 MoE，单机 8 卡 ScienceQA SFT 配方，
家族说明见 [`models/qwen3_omni/readme.md`](qwen3_omni/readme.md)）。
