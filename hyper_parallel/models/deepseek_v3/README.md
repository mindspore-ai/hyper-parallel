# DeepSeek-V3 训练指南

本目录提供基于 HyperParallel（HP）组件的 DeepSeek-V3 实现，支持单卡和单机八卡训练。
也可以使用 [Transformers 原生模型](#原生-transformers) 进行对比。

默认示例随机初始化一个四层模型，在 WikiText-103 上训练 3 步，无需下载完整模型权重。

## 1. 目录结构

```text
hyper_parallel/models/deepseek_v3/
├── README.md                    # 训练指南
├── __init__.py                  # 查询模型注册信息
├── deepseek_v3_spec.py          # 注册 DeepSeek-V3
├── modeling_deepseek_v3.py      # 网络结构、前向计算和权重转换
└── recipe/
    ├── deepseek_v3_crop.yaml    # 默认四层模型
    ├── deepseek_v3.yaml         # 完整尺寸模型
    └── run.sh                   # 单卡和八卡训练入口
```

## 2. 原始模型与高性能实现

[modeling_deepseek_v3.py](modeling_deepseek_v3.py) 沿用 Transformers 的模型配置、分组路由和损失接口。
单卡和八卡使用同一个模型类，Trainer 根据 `accelerator` 和 `fsdp_config` 配置并行策略。

| 模块 | 实现 | 作用 |
| --- | --- | --- |
| 位置编码 | `RotaryEmbedding` | 支持默认、线性缩放和 YaRN 三种 RoPE 配置 |
| 注意力 | `MultiLatentAttention` | 将 Q 和 KV 的低秩输入投影合并为 `linear_qkv`，八卡默认使用 expanded Ulysses |
| 稠密前馈网络 | `MLP` | 前 `first_k_dense_replace` 层使用 SwiGLU |
| 专家网络 | `DeepseekV3MoE` | 后续各层将路由专家 `GroupedExperts` 与共享专家 `SharedExpert` 的输出相加 |
| 归一化 | `RMSNorm` | 对注意力和前馈网络的输入以及最后一层输出进行归一化 |

在八卡配置中，TP 和 EP 同时开启，同一 TP 组内的各张卡在 MoE 层处理不同的 token。
`SharedExpert` 在 TP 维度复制权重，各卡独立计算本地 token 的完整输出，避免跨卡归约时混合不同 token 的结果。
当前实现关闭了共享专家计算与 EP 通信的重叠。

加载 Hugging Face（HF）权重时，HP 合并注意力投影权重、堆叠路由专家权重，
保留共享专家的 `gate_proj`、`up_proj` 和 `down_proj`。导出 HF 模型时恢复原始布局。

## 3. 准备环境和数据

按 [uv 安装指南](../../../docs/installation.zh.md#5-用-uv-管理开发依赖) 或
[Docker 指南](../../../docker/OVERVIEW.zh.md#快速开始) 准备环境，用 `npu-smi info` 检查设备。
以下命令均从仓库根目录运行。

- 模型默认从 [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) 获取配置和分词器。
  [四层配置](recipe/deepseek_v3_crop.yaml) 使用 1 层稠密网络和 3 层 MoE，隐藏维度为 512。
- 数据默认使用 [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) 的
  `wikitext-103-raw-v1` 训练集。Trainer 读取 `text` 字段，在线分词并打包成最长 512 个 token 的序列。

## 4. 快速开始

### 单卡

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

单卡默认全局批大小为 1。可在命令末尾追加 `--training.max_steps=100` 调整训练步数。

### 单机 8 卡

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed
```

八卡默认使用 TP=2、CP=2、DP=2，专家并行设置为 EP=4、EDP=2。全局批大小为 4，微批大小为 1。
单卡和八卡的训练日志分别保存在 `outputs/deepseek_v3_crop/1p/` 和 `outputs/deepseek_v3_crop/8p/`。

### 使用本地模型和数据

将 `DEEPSEEK_SOURCE` 指向包含 `config.json` 和分词器的目录，`DEEPSEEK_DATA` 指向带有
`text` 字段的 JSONL 或 Parquet 文件。以下命令仍使用四层配置并随机初始化。

```bash
DEEPSEEK_SOURCE=/path/to/DeepSeek-V3 DEEPSEEK_DATA=/path/to/train.parquet \
  bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

如需加载已有权重，将模型目录和数据文件作为位置参数传入。脚本会切换到[完整尺寸配置](recipe/deepseek_v3.yaml)，
按本地 `config.json` 构建模型。请先确认设备容量，并提供与模型匹配的浮点权重。

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed \
  /path/to/model /path/to/train.parquet --training.max_steps=3
```

### 原生 Transformers

设置 `force_hf=true` 时，HF 原生模型仅用于单卡或纯 FSDP 精度基线。使用 TP、CP、EP 或 VP 时，请保留默认的 HP 实现。

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single \
  --model.force_hf=true --model.attn_implementation=eager
```

### Codegen

以下命令按四层单卡配置生成模型源码和差异文件。详见 [Codegen 指南](../../../docs/guide/codegen.zh.md)。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/deepseek_v3/recipe/deepseek_v3_crop.yaml \
  --output ./outputs/deepseek_v3/codegen
```

## 5. 验证

### 单卡与八卡精度

三组实验加载同一份四层 FP32 初始权重，在 WikiText-103 上各训练 250 步。
使用 BF16 参数计算、FP32 主权重和 FP32 梯度归约，全局批大小为 4，微批大小为 1。
为使在线打包的数据流与单卡一致，八卡实验将默认的 TP=2 调整为 TP=4，
使用 CP=2、DP=1、EP=4、EDP=2。三组每步的全局输入哈希、有效 token 数和学习率均一致，
每组累计处理 428,774 个有效 token。

以 Transformers 单卡为基准，逐步计算绝对误差和相对误差，再分别取平均值。
每项指标满足平均绝对误差（MAE）≤ 0.01 或平均相对误差（MRE）≤ 1% 即通过。

| 对比组 | 指标 | MAE | MRE | 最大相对误差 |
| --- | --- | ---: | ---: | ---: |
| HP 单卡 | Loss | 0.000211122 | 0.00199% | 0.00964% |
| HP 单卡 | 裁剪前全局梯度范数 | 0.000740580 | 0.02363% | 0.21723% |
| HP 八卡 | Loss | 0.000187355 | 0.00176% | 0.00671% |
| HP 八卡 | 裁剪前全局梯度范数 | 0.000841405 | 0.02591% | 0.30199% |

四项指标均达标。250 步内，HP 八卡的裁剪前全局梯度范数相对误差均低于 1%，最大值出现在第 15 步。

### 融合替换的性能与显存

以下四卡数据来自移除 HF 注意力分片规则之前的实验。当前版本无法用 HF 原生模型复现该 TP 配置。

两组固定使用同一组 4 张昇腾 NPU，采用 TP=2、FSDP=2、CP=1、EP=1，加载相同的四层初始权重和 WikiText-103 训练分片。
训练精度、批大小和优化器配置相同。为对齐两组的 MoE 布局，原始组通过 `plan_overrides` 在 TP 维度复制路由专家和共享专家的权重。

原始组使用 Transformers DeepSeek-V3 和 `eager` 注意力。HyperParallel 模型族使用 `torch_npu` 后端执行
MLA、RMSNorm、RoPE、SwiGLU、分组矩阵乘法以及 MoE 的 token 重排与还原。

两组通过 10 步精度预检后关闭模型集成诊断，各测量两次，每次训练 40 步，统计第 11–40 步。
每步耗时取四个 rank 的最大值，有效吞吐为该区间的 50,471 个有效 token 除以累计步耗时。
峰值显存取四张卡在整次训练中的最大值。下表为两次测量的平均值，变化率以原始组为基准。

| 指标 | 原始模块 | HyperParallel 模型族 | 变化 |
| --- | ---: | ---: | ---: |
| 步耗时 p50（秒） | 0.2450 | 0.1916 | -21.80% |
| 步耗时 p90（秒） | 0.2663 | 0.2048 | -23.12% |
| 有效吞吐（token/s） | 6,828 | 8,814 | +29.08% |
| 峰值已分配显存（GiB） | 1.670 | 1.643 | -1.60% |
| 峰值保留显存（GiB） | 1.801 | 1.793 | -0.43% |

## 6. 限制与后续计划

HP 实现要求 `q_lora_rank` 为正整数，暂不支持 KV cache、输出注意力权重、MTP 训练和流水线并行。
以上结果仅覆盖四层模型。完整尺寸模型的精度与性能、多卡续训和确定性仍待验证。

遇到启动问题时，请检查可见卡数、模型目录和数据文件。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
