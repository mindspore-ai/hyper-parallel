# Qwen3 Dense 训练指南

本目录提供用 HyperParallel 模型族组件构建的 Qwen3 高性能实现，支持单卡和多卡训练。
HyperParallel 也支持直接用 Hugging Face 的配置和权重训练原生 Qwen3。 [原生 Transformers 单卡教程](#原生-transformers)

下面以完整的 Qwen3-0.6B 官方权重和 WikiText-103 为例。训练命令默认跑 3 步。

## 1. 目录结构

```text
hyper_parallel/models/qwen3/
├── README.md                          # 训练指南
├── __init__.py                        # 查询 Qwen3 的模型注册信息
├── qwen3_spec.py                      # 注册 Qwen3 Dense 模型标识
├── modeling_qwen3.py                  # 用 HyperParallel 模型族实现的 Qwen3 网络，供单卡和多卡训练
├── images/
│   ├── single_vs_multi.png            # 单卡原生模型与八卡高性能模型的精度对比
│   ├── resume_step250.png             # 连续训练与从第 250 步恢复的对比
│   └── deterministic_repeat.png       # 八卡同配置复跑的对比
└── recipe/
    ├── qwen3.yaml                     # Qwen3-0.6B 完整模型、数据和训练配置
    └── run.sh                         # 用 torchrun 启动单卡或多卡训练
```

## 2. 原始模型与高性能实现

`modeling_qwen3.py` 定义了网络结构和前向。`Qwen3Model` 准备位置编码，逐层调用 `Qwen3DecoderLayer`。
每层根据 `Qwen3Config` 构建注意力、MLP 和归一化组件，并保留官方权重的参数名。 [本地模型源码](modeling_qwen3.py)

| 模块 | 模型族 | 作用 |
| --- | --- | --- |
| 位置编码 | `RotaryEmbedding` | 为注意力提供 token 的位置信息 |
| 注意力 | `GroupedQueryAttention` | 保留独立的 Q、K、V 投影和 Q/K RMSNorm，八卡示例使用 Ulysses |
| 前馈网络 | `MLP` | 根据 Qwen3 配置选择 SwiGLU |
| 归一化 | `RMSNorm` | 使用融合算子，并沿用模型配置中的 epsilon |

单卡和多卡运行同一个模型类。Trainer 根据 `accelerator` 和 `fsdp_config` 建立设备拓扑、切分参数和训练状态，
再加载官方权重。原生入口使用 Transformers Qwen3 自带的模型实现。 [Transformers Qwen3 源码](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3/modeling_qwen3.py)

## 3. 准备环境和数据

### 环境

先确认宿主机能用 `npu-smi info` 查到要使用的卡。使用本机 Python 环境时，按 uv 指南安装依赖并激活 CANN。
使用容器时，按 Docker 指南获取镜像并启动容器。下面的训练命令都从仓库根目录运行。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)

### 模型和数据

默认从 Hugging Face 获取资源。首次下载需要访问 Hugging Face Hub。

- 模型目录包含预训练权重、`config.json` 和分词器文件。[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- 数据使用 `wikitext-103-raw-v1` 的训练集。Trainer 读取 `text` 字段，分词后打包成最长 2048 token 的训练序列。[Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)

## 4. 快速开始

### 单卡

```bash
bash hyper_parallel/models/qwen3/recipe/run.sh --single
```

`--single` 使用 [qwen3.yaml](recipe/qwen3.yaml)，启动 1 个训练进程，每步训练 1 个样本。

### 单机 8 卡

```bash
bash hyper_parallel/models/qwen3/recipe/run.sh --distributed
```

`--distributed` 使用同一份 YAML，默认启动 8 个训练进程，并设置 TP=2、FSDP=4、CP=2。
用 `--accelerator.tp_size` 和 `--fsdp_config.dp_shard_size` 调整 TP 与 FSDP。
此命令使用 Ulysses 实现 CP。调整 CP 时，请同时设置 `--accelerator.cp_size` 和
`'--model.config_overrides={ulysses_cp_size: 2}'`，把示例中的 `2` 改为对应的 CP 大小。

### 使用本地权重和数据

用下载好的模型目录和训练数据替换示例路径。数据可用 Parquet 或 JSONL，每条记录需要一个 `text` 字段。
下面是一条 JSONL 记录。

```json
{"text": "A short document for language model training."}
```

```bash
HYPERPARALLEL_MODEL_DIR=/path/to/Qwen3-0.6B
HYPERPARALLEL_DATA_PATH=/path/to/train.parquet

bash hyper_parallel/models/qwen3/recipe/run.sh --single \
  --model.pretrained_model_name_or_path="$HYPERPARALLEL_MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$HYPERPARALLEL_MODEL_DIR" \
  --dataset.data_path="$HYPERPARALLEL_DATA_PATH" \
  --dataset.data_config.config_name=null
```

多卡使用本地文件时，将 `--single` 换成 `--distributed`。`config_name=null` 清除默认的 Hugging Face 数据集子集名。

### 原生 Transformers

准备好环境后，从仓库根目录运行下面的命令。Trainer 会加载原生 Transformers Qwen3、Qwen3-0.6B 官方权重和 WikiText-103，默认训练 3 步。

```bash
bash hyper_parallel/models/qwen3/recipe/run.sh --single \
  --model.force_hf=true --model.attn_implementation=sdpa
```

`force_hf=true` 选择 Transformers 的模型实现，`sdpa` 指定注意力后端。
使用已下载的模型权重和数据时，在上面的命令后加上本地路径参数。 [使用本地权重和数据](#使用本地权重和数据)

也可以在 Trainer YAML 的 `model` 下设置 `force_hf: true` 和 `attn_implementation: sdpa`。 [Trainer 模型配置示例](../../../docs/guide/trainer/yaml_config.zh.md#2-target-节点)

### Codegen

下面的命令使用 recipe 的默认单卡配置，生成 Python 源码和 `.diff` 文件。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen3/recipe/qwen3.yaml \
  --output ./outputs/qwen3/codegen
```

生成文件保存在 `outputs/qwen3/codegen`，可用来查看导出的模型源码和差异。`run.sh` 默认从仓库中的
`modeling_qwen3.py` 加载 HyperParallel 模型，设置 `force_hf=true` 时加载 Transformers 原生模型。 [Codegen 指南](../../../docs/guide/codegen.zh.md)

## 5. 验证

实验加载官方 Qwen3-0.6B 权重，按固定顺序读取离线 WikiText-103 数据。
序列长度为 2048，全局 batch 为 4，micro batch 为 1。精度实验逐步核对输入、有效 token 数和学习率。
精度图左列为 loss，右列为裁剪前的全局梯度 L2 范数。上排为两组训练曲线，下排为逐步差值。

### 单卡原生模型与多卡替换模型

单卡使用 Transformers 原生 Qwen3，八卡使用 HyperParallel 模型族实现，启用 TP=2、FSDP=4、CP=2。
以单卡结果为基准，逐步计算第 1–500 步的绝对误差和相对误差，再分别取平均值。
每项指标满足平均绝对误差（MAE）≤ 0.01 或平均相对误差（MRE）≤ 1% 即通过。

| 指标 | MAE | MRE |
| --- | ---: | ---: |
| Loss | 0.000569874 | 0.02178% |
| 裁剪前全局梯度范数 | 0.022353515 | 0.58207% |

![单卡原生模型与八卡替换模型的 loss、裁剪前全局梯度范数和差值](images/single_vs_multi.png)

### 多卡续训

八卡连续训练 750 步，并在第 250 步保存完整检查点。用相同并行设置从该检查点恢复，比较第 251–750 步。
loss 和裁剪前全局梯度范数逐步完全一致。图中的序号 0 对应第 251 步。

![从第 250 步恢复后，与连续训练的 500 步对比](images/resume_step250.png)

### 多卡确定性

两次八卡训练从同一份初始权重独立启动，使用相同的随机种子、设备顺序、确定性设置和学习率计划。
比较前 500 步，loss 和裁剪前全局梯度范数逐步完全一致。

![两次同配置八卡训练的 loss 和裁剪前全局梯度范数](images/deterministic_repeat.png)

### 融合替换的性能与显存

两组固定使用同一组 4 张卡，采用 TP=2、FSDP=2、CP=1，训练数据、精度、批大小和优化器配置相同。
原始组使用 Transformers Qwen3，高性能组使用 HyperParallel 模型族组件。两组各测量两次，每次训练 40 步，统计第 11–40 步。
原生 SDPA 调用了 `npu_fusion_attention_v3`。HyperParallel 路径使用融合 Attention、RMSNorm、RoPE 和 SwiGLU。
每步耗时取所有 rank 的最大值，峰值显存取四张卡中的最大值。下表为两次测量的平均值。

| 指标 | 原始模块 | HyperParallel 模型族 | 变化 |
| --- | ---: | ---: | ---: |
| 步耗时 p50（秒） | 1.2699 | 1.1549 | -9.05% |
| 步耗时 p90（秒） | 1.2983 | 1.2119 | -6.66% |
| 有效吞吐（token/s） | 6,444 | 7,057 | +9.51% |
| 峰值已分配显存（GiB） | 8.784 | 8.357 | -4.85% |
| 峰值保留显存（GiB） | 9.920 | 9.418 | -5.06% |

## 6. 限制与后续计划

高性能实现以单机昇腾 NPU 训练为主。GPU、多机和流水线并行（PP）还有待验证。

遇到启动问题时，先检查可见卡数、模型目录和数据文件。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
