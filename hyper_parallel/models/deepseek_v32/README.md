# DeepSeek-V3.2 训练指南

本目录提供基于 HyperParallel（HP）组件的 DeepSeek-V3.2 实现，支持单卡和单机八卡训练。
可使用 [Hugging Face（HF）Transformers 原生模型](#原生-transformers) 进行对照。

默认示例随机初始化一个四层模型，在 WikiText-103 上训练 3 步。

## 1. 目录结构

```text
hyper_parallel/models/deepseek_v32/
├── README.md                      # 训练指南
├── __init__.py                    # 查询模型注册信息
├── deepseek_v32_spec.py           # 注册 DeepSeek-V3.2
├── modeling_deepseek_v32.py       # 网络结构、前向计算和权重转换
└── recipe/
    ├── deepseek_v32_crop.yaml     # 默认四层模型
    ├── deepseek_v32.yaml          # 完整尺寸或本地模型
    └── run.sh                     # 单卡和八卡训练入口
```

## 2. 原始模型与高性能实现

[modeling_deepseek_v32.py](modeling_deepseek_v32.py) 沿用 Transformers 的模型配置、分组路由和损失接口。
单卡和八卡使用同一个模型类，Trainer 根据 `accelerator` 和 `fsdp_config` 配置并行策略。

| 模块 | 实现 | 作用 |
| --- | --- | --- |
| 位置编码 | `RotaryEmbedding` | 支持默认、线性缩放和 YaRN 三种 RoPE 配置 |
| 稀疏注意力 | [DeepseekSparseAttention](../../components/modules/attention/deepseek_sparse_attention/README.md) | 索引器为每个 query 选出至多 `index_topk` 个 key，MLA 在选中的 key 上计算注意力 |
| 稠密前馈网络 | `MLP` | 在 `mlp_layer_types` 标为 `dense` 的层使用 SwiGLU |
| 专家网络 | `DeepseekV32MoE` | 在 `sparse` 层将路由专家 `GroupedExperts` 与共享专家 `SharedExpert` 的输出相加 |
| 归一化 | `RMSNorm` | 对注意力和前馈网络的输入以及最后一层输出进行归一化 |

八卡默认通过 AllGather 交换 KV，稀疏注意力（DSA）的 KV 并行度跟随 `accelerator.cp_size`。
TP 和 EP 同时开启时，同一 TP 组内各卡在 MoE 层处理不同的 token。
`SharedExpert` 在 TP 维度复制权重，各卡独立计算本地 token 的完整输出。

加载 HF 权重时，HP 将 Q 和 KV 的低秩输入投影合并为 `linear_qkv`，堆叠路由专家权重，
保留共享专家的原始投影。导出 HF 模型时恢复原始布局。

## 3. 准备环境和数据

按 [uv 安装指南](../../../docs/installation.zh.md#5-用-uv-管理开发依赖) 或
[Docker 指南](../../../docker/OVERVIEW.zh.md#快速开始) 准备环境，激活 CANN 并用 `npu-smi info` 检查设备。
使用 CANN 后端时，请按 [DSA 算子依赖](../../components/functional/README.md#deepseek-v32-dsa) 安装配套的 `cann_ops_transformer`。
以下命令均从仓库根目录运行。

- 默认从 [deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) 获取配置和分词器。
  [四层模型](recipe/deepseek_v32_crop.yaml) 包含 1 层稠密网络和 3 层 MoE，隐藏维度为 512，`index_topk=512`。
- 默认数据集为 [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) 的 WikiText-103 训练集。
  Trainer 读取 `text` 字段，在线分词并打包。四层模型和完整尺寸模型的最大序列长度分别为 512 和 4096。

## 4. 快速开始

### 单卡

```bash
bash hyper_parallel/models/deepseek_v32/recipe/run.sh --single
```

单卡默认全局批大小为 1。可在命令末尾追加 `--training.max_steps=100` 调整步数。

### 单机 8 卡

```bash
bash hyper_parallel/models/deepseek_v32/recipe/run.sh --distributed
```

八卡默认使用 TP=2、CP=2、DP=2，专家并行设置为 EP=4、EDP=2。全局批大小为 4，微批大小为 1。
四层模型的单卡和八卡训练日志分别保存在 `outputs/deepseek_v32_crop/1p/` 和 `outputs/deepseek_v32_crop/8p/`。

在 `--single` 或 `--distributed` 后追加 `--full` 可按[完整尺寸配置](recipe/deepseek_v32.yaml)随机初始化模型。
启动前请确认设备容量。

### 使用本地模型和数据

将 `DEEPSEEK_SOURCE` 指向包含 `config.json` 和分词器的目录，`DEEPSEEK_DATA` 指向带有
`text` 字段的 JSONL 或 Parquet 文件。以下命令使用四层配置并随机初始化。

```bash
DEEPSEEK_SOURCE=/path/to/DeepSeek-V3.2 DEEPSEEK_DATA=/path/to/train.parquet \
  bash hyper_parallel/models/deepseek_v32/recipe/run.sh --single
```

将模型目录和数据文件作为位置参数传入时，脚本按本地 `config.json` 构建模型并加载匹配的浮点权重。

```bash
bash hyper_parallel/models/deepseek_v32/recipe/run.sh --distributed \
  /path/to/model /path/to/train.parquet --training.max_steps=3
```

### 原生 Transformers

设置 `force_hf=true` 时，HF 原生模型仅用于单卡或纯 FSDP 精度基线。使用 TP、CP、EP 或 VP 时，请保留默认的 HP 实现。

```bash
bash hyper_parallel/models/deepseek_v32/recipe/run.sh --single \
  --model.force_hf=true --model.attn_implementation=eager
```

### Codegen

以下命令按四层单卡配置生成模型源码和差异文件。详见 [Codegen 指南](../../../docs/guide/codegen.zh.md)。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/deepseek_v32/recipe/deepseek_v32_crop.yaml \
  --output ./outputs/deepseek_v32/codegen
```

## 5. 验证

### 单卡与八卡精度

三组实验加载同一份四层 FP32 初始权重，在 WikiText-103 上各训练 250 步。
使用 BF16 参数计算、FP32 主权重和 FP32 梯度归约，全局批大小为 4，微批大小为 1。
为使在线打包的数据流与单卡一致，八卡实验使用 TP=4、CP=2、DP=1、EP=4、EDP=2。
三组每步的全局输入哈希、有效 token 数和学习率均一致，每组累计处理 428,774 个有效 token。

以 HF 单卡为基准，逐步计算绝对误差和相对误差，再分别取平均值。
每项指标满足平均绝对误差（MAE）≤ 0.01 或平均相对误差（MRE）≤ 1% 即通过。

| 对比组 | 指标 | MAE | MRE | 最大相对误差 |
| --- | --- | ---: | ---: | ---: |
| HP 单卡 | Loss | 0.000162489 | 0.00153% | 0.00685% |
| HP 单卡 | 裁剪前全局梯度范数 | 0.000619171 | 0.01886% | 0.17823% |
| HP 八卡 | Loss | 0.000169679 | 0.00159% | 0.00631% |
| HP 八卡 | 裁剪前全局梯度范数 | 0.000633061 | 0.01966% | 0.18204% |

### 融合替换的性能与显存

以下四卡数据来自移除 HF 注意力分片规则之前的实验。当前版本无法用 HF 原生模型复现该 TP 配置。

在四层模型上，HP 的有效吞吐比 HF 提高了 **23.30%（单卡）** 和 **16.05%（四卡）**。

单卡和四卡分别在固定的昇腾 NPU 上对比 HF 与 HP，使用相同的初始权重、WikiText-103 训练分片、精度和批大小。
四卡采用 TP=2、FSDP=2、CP=1、EP=1，两组均在 TP 维度复制路由专家和共享专家的权重。
HF 使用 `eager` 注意力。HP 使用 CANN 执行 DSA 和索引器，使用 `torch_npu` 执行 RMSNorm、RoPE、SwiGLU 和分组矩阵乘法。

单卡和四卡均通过 10 步精度预检。关闭模型集成诊断后，按 HF、HP、HP、HF 的顺序运行，每轮训练 40 步。
统计第 11–40 步，每步耗时取各卡最大值。有效吞吐为该区间的有效 token 数（单卡 50,793，四卡 50,471）除以累计步耗时。
峰值显存取整轮训练中各卡的最大值。下表为两次测量的平均值，变化率以相同卡数的 HF 为基准。

| 指标 | 单卡 HF | 单卡 HP | 变化 | 四卡 HF | 四卡 HP | 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 步耗时 p50（秒） | 0.43580 | 0.34345 | -21.19% | 0.31320 | 0.27064 | -13.59% |
| 步耗时 p90（秒） | 0.44691 | 0.37534 | -16.01% | 0.32948 | 0.28424 | -13.73% |
| 有效吞吐（token/s） | 3,882.27 | 4,786.83 | +23.30% | 5,364.07 | 6,224.84 | +16.05% |
| 峰值已分配显存（GiB） | 3.35381 | 3.32839 | -0.76% | 1.55293 | 1.54240 | -0.68% |
| 峰值保留显存（GiB） | 3.70898 | 3.40625 | -8.16% | 1.88965 | 1.91699 | +1.45% |

## 6. 限制与后续计划

HP 实现要求 `q_lora_rank` 为正整数。DSA 支持因果序列和显式打包边界，暂不支持自定义掩码、padding、
dropout、KV cache 和输出注意力权重。模型暂不支持 MTP 训练和流水线并行。

以上实验仅覆盖四层模型，最大序列长度与 `index_topk` 均为 512。
长序列稀疏筛选、完整尺寸模型的精度与性能、多卡续训和确定性仍待验证。

遇到启动问题时，请检查可见卡数、模型目录和数据文件。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
