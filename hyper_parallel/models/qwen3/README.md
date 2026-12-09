# Qwen3 Dense 训练指南

HyperParallel 原生支持 Transformers 的 Qwen3，可以直接加载 Hugging Face 的模型配置和权重。
本目录也提供用 HyperParallel 模型族搭建的 Qwen3 高性能实现，支持单卡和多卡训练。

下面以完整的 Qwen3-0.6B 官方权重和 WikiText-103 为例。训练命令默认跑 3 步。

| 运行方式 | 配置 | 启动入口 |
| --- | --- | --- |
| 单卡 | TP、FSDP 分片度和 CP 均为 1 | [单卡](#单卡) |
| 单机 8 卡 | TP=2、FSDP=4、CP=2 | [单机 8 卡](#单机-8-卡) |
| 原生 Transformers 模型 | 单卡，使用 Transformers 的模块 | [原生 Transformers](#原生-transformers) |

## 1. 目录结构

```text
hyper_parallel/models/qwen3/
├── README.md                          # 训练指南
├── __init__.py                        # 查询 Qwen3 的模型注册信息
├── qwen3_spec.py                      # 注册模型族和 Codegen 渲染器
├── qwen3_modeling.py                  # Qwen3 网络结构和前向，供单卡和多卡使用
├── images/
│   ├── single_vs_multi.png            # 单卡原生模型与八卡高性能模型的精度对比
│   ├── resume_step250.png             # 连续训练与从第 250 步恢复的对比
│   └── deterministic_repeat.png       # 八卡同配置复跑的对比
└── recipe/
    ├── qwen3_single.yaml              # Qwen3-0.6B 完整模型、数据和训练配置
    └── run.sh                         # 用 torchrun 启动单卡或多卡训练
```

## 2. 原始模型与高性能实现

在 `qwen3_modeling.py` 中，`Qwen3ForCausalLM.forward()` 从 token 算出 logits 和 loss。
`Qwen3Model` 负责 Embedding、位置编码和 decoder 层循环，`Qwen3DecoderLayer` 写明注意力、MLP 和残差连接的执行顺序。
模型沿用官方权重的参数名。 [本地模型源码](qwen3_modeling.py)

| 模块 | 模型族 | 作用 |
| --- | --- | --- |
| 位置编码 | `RotaryEmbedding` | 为注意力提供 token 的位置信息 |
| 注意力 | `GroupedQueryAttention` | 保留独立的 Q、K、V 投影和 Q/K RMSNorm，启用 CP 时选择 Ulysses |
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

`--single` 使用 [qwen3_single.yaml](recipe/qwen3_single.yaml)，启动 1 个训练进程，每步训练 1 个样本。

### 单机 8 卡

```bash
bash hyper_parallel/models/qwen3/recipe/run.sh --distributed
```

`--distributed` 使用同一份 YAML，默认启动 8 个训练进程，并设置 TP=2、FSDP=4、CP=2。
用 `--accelerator.tp_size` 和 `--fsdp_config.dp_shard_size` 调整 TP 与 FSDP。
本配置使用 Ulysses，调整 CP 时同时设置 `--accelerator.cp_size` 和
`--model.config_overrides.ulysses_cp_size`，两者的值相同。Trainer 将后者合入模型配置，GQA 从注意力模块的配置读取该值。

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

在单卡命令中加上 `--model.force_hf=true`，由 Trainer 加载原生 Transformers 模型。
示例使用 SDPA 处理数据加载器传入的布尔注意力掩码。

```bash
bash hyper_parallel/models/qwen3/recipe/run.sh --single \
  --model.force_hf=true --model.attn_implementation=sdpa
```

### Codegen

如需查看模型源码和并行改动，可用训练配置生成源码和 `.diff`。

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen3/recipe/qwen3_single.yaml \
  --accelerator.tp_size=2 --accelerator.cp_size=2 --fsdp_config.dp_shard_size=4 \
  --model.config_overrides.ulysses_cp_size=2 \
  --output ./outputs/qwen3/codegen
```

生成文件保存在指定输出目录。训练入口使用仓库中的 `qwen3_modeling.py`。 [Codegen 指南](../../../docs/guide/codegen.zh.md)

## 5. 验证

使用完整的 Qwen3-0.6B 官方权重和 WikiText-103，单卡与八卡高性能训练各跑完 3 步。
两种配置均通过官方 checkpoint 的逐张量校验。与原先在 Transformers 模型中替换模块的对应运行相比，
逐步输入和学习率一致，loss 平均绝对误差和裁剪前全局梯度范数平均相对误差均达到验收标准。

### PR #1813 多卡实验

各组加载同一版 Qwen3-0.6B 官方权重，使用固定顺序的 WikiText-103 训练序列。
以下曲线和性能数据来自 PR #1813 的早期实现。 [当时的实验记录](https://github.com/1372298/hyper-parallel/blob/ff8ec0a70485388d9949337b695e9f09208ccea7/hyper_parallel/models/qwen3/README.md)
单卡参考组选用 Transformers 原生 Qwen3。多卡精度组使用当时的本地模型和融合替换配置，
启用 TP=2、FSDP 分片度 4 和 CP=2。

| 实验 | 怎么对比 | 对齐步数 | 结果 |
| --- | --- | --- | --- |
| 单卡原生模型与多卡替换模型 | 单卡 Transformers 原生 Qwen3 对比 TP + FSDP + CP 的替换模型 | 第 1–1000 步 | Loss 和裁剪前梯度范数均达到精度验收标准 |
| 多卡续训 | 替换模型按 500 步计划连续训练，在第 250 步保存完整检查点。用相同拓扑重新启动并恢复 | 第 251–500 步，共 250 步 | Loss 和裁剪前梯度范数逐步相同 |
| 多卡确定性 | 替换模型用相同种子、设备顺序和确定性设置从初始权重跑两次 | 第 1–500 步 | Loss 和裁剪前梯度范数逐步相同 |

主对照固定批大小、序列长度、训练精度、优化器、学习率和梯度裁剪，逐步核对全局输入顺序、有效 token 数和学习率。
Loss 和裁剪前梯度范数分别按平均绝对误差不超过 0.02 或平均相对误差不超过 2% 验收。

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

高性能实现面向单机昇腾 NPU 的全注意力训练和标准 RoPE，训练状态使用分布式 checkpoint 保存。
原生 Transformers 入口提供 KV cache、Hugging Face 生成 API 和 Transformers 格式权重导出。
GPU、多机和流水线并行（PP）还有待验证。

遇到启动问题时，先检查可见卡数、模型目录和数据文件。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
