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
├── modeling_qwen3.py                  # 用 HP 模型族实现的 Qwen3 网络，供单卡和多卡训练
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
HP_MODEL_DIR=/path/to/Qwen3-0.6B
HP_DATA_PATH=/path/to/train.parquet

bash hyper_parallel/models/qwen3/recipe/run.sh --single \
  --model.pretrained_model_name_or_path="$HP_MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$HP_MODEL_DIR" \
  --dataset.data_path="$HP_DATA_PATH" \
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

生成文件保存在 `outputs/qwen3/codegen`。上面的训练命令使用仓库中的 `modeling_qwen3.py`。 [Codegen 指南](../../../docs/guide/codegen.zh.md)

## 5. 验证

本节数据与曲线来自此前在 `32f4825a` 上完成的实验。 [实验记录](https://github.com/mindspore-ai/hyper-parallel/pull/1813#issuecomment-7522830904)

### 单卡原生模型与多卡替换模型

单卡参考组使用 Transformers 原生 Qwen3。八卡组启用融合替换，使用 TP=2、FSDP=4、CP=2。
两组加载同一版 Qwen3-0.6B 官方权重，按固定顺序读取 WikiText-103。

实验固定批大小、序列长度、训练精度、优化器、学习率和梯度裁剪，逐步核对输入顺序、有效 token 数和学习率。
第 1–1000 步的 loss 和裁剪前全局梯度范数均达到精度验收标准。两项指标分别按平均绝对误差不超过 0.01 或平均相对误差不超过 2% 验收。

### 多卡续训

八卡替换模型连续训练 500 步，并在第 250 步保存完整检查点。以相同并行配置从该检查点恢复训练。
对比第 251–500 步，续训与连续训练的 loss 和裁剪前全局梯度范数逐步相同。

### 多卡确定性

八卡替换模型从相同权重启动两次，每次训练 500 步。两次使用相同的种子、设备顺序和确定性设置。
第 1–500 步的 loss 和裁剪前全局梯度范数逐步相同。

### 融合替换的性能与显存

两组使用同一模型和同一组 4 张卡，固定 TP=2、FSDP=2、CP=1，以及训练数据、精度和批大小。
原始组清空 `plan_overrides`，替换组启用 recipe 中的模块替换。每组运行两次，每次 40 步，取第 11–40 步统计。
算子记录确认替换组使用融合 Attention、RMSNorm 和 RoPE，两组 MLP 均执行 SiLU。

下表取两次正式测量的平均值。每步耗时取所有 rank 的最大值，单次运行的峰值显存取四张卡中的最大值。

| 指标 | 原始模块 | 融合替换 | 变化 |
| --- | ---: | ---: | ---: |
| 步耗时 p50（秒） | 1.3539 | 1.1701 | −13.57% |
| 步耗时 p90（秒） | 1.4073 | 1.2178 | −13.47% |
| 有效吞吐（token/s） | 6,088 | 6,952 | +14.19% |
| 峰值已分配显存（GiB） | 13.744 | 8.009 | −41.73% |
| 峰值保留显存（GiB） | 15.002 | 9.025 | −39.84% |

### Loss 和梯度范数曲线

图片采用 TrainingLogParser 网站的默认布局。左列为 loss，右列为裁剪前梯度范数，上排是两组曲线，下排是逐步差值。
横轴为从 0 开始的日志记录序号。续训图的序号 0 对应第 251 步。

<!-- markdownlint-disable MD033 -->

<details>
<summary>单卡原生模型与八卡替换模型，1000 步</summary>

![单卡原生模型与八卡替换模型的 loss、裁剪前梯度范数和差值](images/single_vs_multi.png)

</details>

<details>
<summary>八卡续训与确定性复跑</summary>

![从第 250 步恢复后，与连续训练逐步对齐](images/resume_step250.png)

![两次同配置训练的 loss 和裁剪前梯度范数](images/deterministic_repeat.png)

</details>

<!-- markdownlint-enable MD033 -->

## 6. 限制与后续计划

高性能实现以单机昇腾 NPU 训练为主。GPU、多机和流水线并行（PP）还有待验证。

遇到启动问题时，先检查可见卡数、模型目录和数据文件。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
