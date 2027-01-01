# Qwen3.5-MoE 训练指南（HyperParallel）

本目录提供 Qwen3.5-MoE 的 HP 原生文本解码器和基于 HF 模型的图文混合训练适配。
纯文本从 [文本 recipe](recipe/qwen3_5_moe.yaml) 开始，混合训练使用 [VLM recipe](recipe/qwen3_5_moe_vlm.yaml)。
A2 和 A5 的精度、耗时及显存数据见 [§5.2](#52-a2-与-a5-测试结果)。

## 1. 目录结构

```text
hyper_parallel/models/qwen3_5_moe/
├── __init__.py                包标记
├── modeling_qwen3_5_moe.py    HP 原生文本解码器、路由辅助损失掩码处理和权重逆转换声明
├── qwen3_5_moe_spec.py        spec 注册：adapter / 损失 / 分片 / FSDP 顺序
├── README.md                  训练指南与精度测试结果
└── recipe/
    ├── qwen3_5_moe.yaml       文本训练配置
    ├── qwen3_5_moe_vlm.yaml   VLM 训练配置
    └── run.sh                 启动入口（--single / --distributed / --vlm）
```

MoE 文本解码器独立处理专家权重、路由辅助损失和 Q/K 归一化偏移。

MoE 与 Dense 共用的 [Qwen3.5 组件](../qwen3_5/)（仅列出训练相关入口）：

```text
hyper_parallel/models/qwen3_5/
├── data/batch.py                   图文批次的文档边界、CP 尾部对齐与 GDN 批次
├── data/packed_runtime.py          文本批次的文档边界和有效 token 掩码
├── components/chunk_loss.py        文本与图文分块交叉熵（可选）
└── components/vision_parallel.py   HF 图文模型构建与混合训练前向
```

文本训练默认使用普通交叉熵。配置 `ChunkedCausalLMLoss` 后，模型通过 [chunk_loss.py](../qwen3_5/components/chunk_loss.py) 分块计算。
文本 recipe 使用 [packed_runtime.py](../qwen3_5/data/packed_runtime.py) 中的 `Qwen35PackedRuntime`，
在 `dense` 模式下透传批次中的 `cu_seq_lens` 和可选的 `token_valid_mask`。

[vision_parallel.py](../qwen3_5/components/vision_parallel.py) 中的 `build_hf_qwen_vlm` 构建 HF 模型，复用公共 CP 前向并处理纯文本分卡的视觉占位。
[batch.py](../qwen3_5/data/batch.py) 中的 `QwenHFVLMParallelBatch` 负责单条对话的 EOD 边界和 CP 尾部对齐。
VLM 还复用视觉编码器并行、旋转位置编码重建、FSDP 执行顺序、输入校验和 checkpoint 导出组件。

## 2. 原始模型与高性能实现

### 2.1 原始模型

Qwen3.5-MoE 的文本塔是本目录对齐的对象：

| 项 | 取值 |
| --- | --- |
| 层结构 | 40 层，`linear_attention`（GDN）与 `full_attention` 按 3:1 交替 |
| 隐藏维 / 头 | hidden 2048，16 个 query 头、2 个 KV 头，`head_dim` 256 |
| MoE | 256 路由专家、top-8，1 个共享专家 |
| 门控 | 全注意力层带 output gate（Q 与 gate 融合在同一投影） |
| 线性注意力 | `linear_key_head_dim = linear_value_head_dim = 128`，短卷积核 4 |
| 词表 | 248320；文本塔参数约 34.66B |

### 2.2 高性能实现

HP 侧的做法是「模型族拼装 + 可逆权重转换」，不重新定义数学：

- **原生解码器**：`modeling_qwen3_5_moe.py` 用 HP 的 GDN / GQA / GroupedExperts / RMSNorm
  家族拼装，参数名与 HF checkpoint 一致。
- **融合 GDN**：NPU 上由 OpSelect 选择 GDN / 短卷积后端；具备 `fla_npu` 时走
  `chunk_gated_delta_rule_fwd/bwd` 与 `causal_conv1d_fwd/bwd` 四个整算子；
  GDN 的 CP 状态交换默认 `gdn_state_backend=ascendc`。
- **GroupedExperts**：分组 GEMM（`npu_grouped_matmul`），支持 EP 切分。
- **权重转换**：experts 逐专家 → `gate_up_proj`/`down_proj`，GDN QKV 交织，
  全注意力 `q/k/v_proj` → `linear_qkv`（含 bias），全部可逆，导出时还原。
- **packed 边界**：dataloader 的 `cu_seq_lens` 通过公共 `Qwen35PackedRuntime` 送进 GDN，
  在文档边界重置卷积与递归状态；full attention 仍走 4D 文档隔离掩码。
- **并行**：FSDP / TP / EP 由 HP 分布式层提供，`world = dp × cp × tp × pp`。

| 能力 | 实现说明 |
| --- | --- |
| 并行 | 支持 FSDP、TP、CP、EP，组合参数见 §5.3 |
| 混合精度 | FSDP 参数 BF16、归约 FP32 |
| 路由辅助损失 | 文本默认关闭，启用时对二维 `attention_mask` 与 `token_valid_mask` 取交集，排除 padding |
| VLM 图文训练 | HF 视觉塔和解码器配合 HP GatedDeltaNet、GroupedExperts |
| 权重导出 | 共用 Qwen3.5 导出入口，MoE 文本模型额外还原融合权重布局 |

## 3. 环境配置

A2 环境示例见下表。A5 报告使用 PyTorch 2.14.0、torch_npu 2.14.0 和 Transformers 5.19.0。

| 组件 | 已验证版本 |
| --- | --- |
| 设备 | Ascend 910B3，每设备 64GB HBM |
| CANN | 9.2.1 |
| Python | 3.10.12 |
| PyTorch / torch_npu | 2.13.0+cpu / 2.13.0 |
| Transformers | 5.19.0（仓库要求 `>=5.11,<5.20`） |
| 额外依赖 | `pybind11>=2.12.0`、Python 开发头文件、C++ 工具链 |

三种拉起方式：

1. **uv（推荐用于开发）**

   ```bash
   uv sync --locked --python 3.12 --extra torch-npu-2.10 --dev
   ```

   依赖分组与 `uv.lock` 的用法见
   [安装指南 §5](../../../docs/installation.md#5-manage-development-dependencies-with-uv)。

2. **Docker**

   ```bash
   bash docker/build.sh -t 910b
   ```

   镜像目标、CANN/PTA 组合与上游镜像链接见 [docker/OVERVIEW.md](../../../docker/OVERVIEW.md)。

3. **pip**

   见 [安装指南 §1](../../../docs/installation.md#1-install-with-pip)。

首次运行前：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HP_MODEL_DIR=/path/to/qwen3_5_moe_text_checkpoint
export HP_DATA_PATH=/path/to/corpus.jsonl
```

- Trainer 首次 import 数据集模块时会**就地编译** Indexed Dataset 的 C++ helper；
  缺 `pybind11` 或 `Python.h` 会表现为
  `ModuleNotFoundError: hyper_parallel.data.offline._indexed_helpers_cpp`。
- HF 侧的 `causal_conv1d` / `flash-linear-attention` 缺失时回退参考实现：结果正确但更慢。
- 融合 GDN 需要与 SoC 匹配的 FLA-NPU 包（A2 用 `flash-linear-attention-npu-a2`）。

## 4. 快速开始

### 4.1 单卡

完成 §3 的环境准备并导出 `HP_MODEL_DIR`、`HP_DATA_PATH` 后，在仓库根目录执行以下命令。
`run.sh --single` 默认使用 `tp=1 cp=1 ep=1 fsdp=1`、`global_batch_size=1`，运行 100 步。

```bash
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --single
```

如需按 §4.4 的 HF 对照配置运行 500 步，使用下面的命令将 `global_batch_size` 设为 8，
并将日志实时输出到终端，同时保存到带时间戳的 `hp_<时间>.log`。

```bash
HP_LOG=hp_$(date +%Y%m%d_%H%M%S).log; ( set -o pipefail; ASCEND_RT_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node=1 --master_port=29511 examples/training_demo/train_text.py hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" --dataset.data_path="${HP_DATA_PATH}" --training.max_steps=500 --training.global_batch_size=8 2>&1 | tee "$HP_LOG" )
```

- `tee` 一边回显一边写文件；`$(date +%Y%m%d_%H%M%S)` 在启动时取当前时间作为文件名，每次运行生成新文件。
- 日志路径保存在变量 `HP_LOG` 里，同一终端内可以直接引用。
- 进度条在文件里靠回车符刷新，提取每步数据时先转换：`tr '\r' '\n' < "$HP_LOG"`。

### 4.2 单机多卡

`run.sh --distributed` 默认 `tp=1 cp=1 ep=1 fsdp=8`、`global_batch_size=8`：

```bash
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --distributed
```

以下 8 卡 TP 组合需要显式改并行度：

```bash
torchrun --standalone --nproc_per_node=8 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=500 --training.global_batch_size=8 \
  --accelerator.tp_size=2 --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=4
```

文本 CP 不需要额外配置（全注意力默认纯 Ulysses，GDN 默认状态 CP）：

```bash
torchrun --standalone --nproc_per_node=4 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=50 --training.global_batch_size=1 \
  --accelerator.cp_size=4 --fsdp_config.dp_shard_size=1
```

多机需自行用 `torchrun --nnodes --node_rank --master_addr --master_port` 调用同一入口，
并保证各节点资产一致；本目录不提供多机封装，多机路径未验证。

### 4.3 codegen

codegen 在 CPU/meta 上单进程运行，不要用 `torchrun`：

```bash
python -m hyper_parallel.codegen.cli generate \
  --config hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --output /path/to/artifact
```

### 4.4 HF 对照

与 §4.1 只差 `--model.force_hf=true`、端口和日志名。两条可以先后执行；同时执行时把其中一条的
`ASCEND_RT_VISIBLE_DEVICES` 改成 `1`：

```bash
HF_LOG=hf_$(date +%Y%m%d_%H%M%S).log; ( set -o pipefail; ASCEND_RT_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node=1 --master_port=29512 examples/training_demo/train_text.py hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" --dataset.data_path="${HP_DATA_PATH}" --training.max_steps=500 --training.global_batch_size=8 --model.force_hf=true 2>&1 | tee "$HF_LOG" )
```

### 4.5 VLM

```bash
export HP_MODEL_DIR=/path/to/qwen3_5_vlm_checkpoint   # 需含 processor 资产
export HP_DATA_PATH=/path/to/vlm_messages.jsonl
NPROC_PER_NODE=8 bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --vlm --training.max_steps=500
```

使用 Qwen3.5-35B-A3B VL40 在 Ascend 八卡上训练时，可直接使用下方的[单开关启动命令](#ascend-vl40)。

JSONL 每行一条纯文本或图文对话。图文样例如下：

```json
{"messages": [{"role": "user", "content": [
  {"type": "image", "image": "images/00000.png"},
  {"type": "text", "text": "what is drawn here?"}]},
  {"role": "assistant", "content": [{"type": "text", "text": "a pink rectangle"}]}]}
```

recipe 默认替换 `linear_attn` → HP `GatedDeltaNet`（`ascendc`）、`mlp.experts` → HP
`GroupedExperts`；批量按「每条对话占一行」，不使用打包。

## 5. 真实配置与验证

### 5.1 recipe 关键配置

下表列出文本配方的默认值。VLM 配方默认运行 20 步，使用 HF 宿主及 HP 组件替换计划。

| 设置 | 当前值 | 修改方式 |
| --- | --- | --- |
| 模型 / tokenizer | 占位路径 | `--model.pretrained_model_name_or_path`（tokenizer 跟随模型目录） |
| 数据 | `Salesforce/wikitext`（online mapping） | `--dataset.data_path`（本地 jsonl，`{"text": ...}`） |
| 步数 | `max_steps: 100` | `--training.max_steps`（与 `epochs`/`train_iters` 三选一） |
| 序列长度 | `max_seq_len: 2048` | `--dataset.data_config.max_seq_len` |
| 批大小 | `global_batch_size: 1`、`micro_batch_size: 1` | 需被 `mbs × dp` 整除 |
| 并行 | `tp=cp=ep=pp=1`；`dp_shard_size: 1` | `--accelerator.*`、`--fsdp_config.dp_shard_size` |
| 精度 / 重算 | 参数 bf16、归约 fp32；`activation_checkpoint: off` | `--fsdp_config.mix_precision.*`、`--activation_checkpoint.mode` |
| 存盘 | `save_ckpt: false` | `--checkpoint.save_ckpt`、`--checkpoint.checkpoint_dir` |

通用字段定义见 [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)。

### 5.2 A2 与 A5 测试结果

**A2 纯文本和混合训练各 7/7 组通过，A5 纯文本和混合训练单卡均通过。** A2 混合训练使用 T025 语料，500 步内所有配置的 loss 和 global norm 均达标。A5 多卡待测。

每组 HP 与同设备、同任务的 HF 单卡逐步比较。表中 loss 为绝对误差，norm 为裁剪前 global norm 相对偏差绝对值最大的一步，保留方向。耗时取首次运行第 2 步至末步的中位数，显存取各次运行中最高的单卡 allocated 值。

| 设备 | 任务 | 步数 | 配置 | 首步 loss 误差 | 最大 loss 误差 | norm 最大偏差 | 秒/步 | 峰值 GB | 精度 |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| A5 | 文本 | 500 | HF 单卡 | — | — | — | 9.628 | 34.3765 | 标杆 |
| A5 | 文本 | 500 | HP 单卡 | 0.00010 | 0.00210 | -1.7909% | 0.8117 | 32.9960 | 通过 |
| A5 | 混合 | 500 | HF 单卡 | — | — | — | 4.659 | 40.35 | 标杆 |
| A5 | 混合 | 500 | HP 单卡 | 0.000300 | 0.00356 | +3.5000% | 0.824 | 40.23 | 通过 |
| A2 | 文本 | 500 | HF 单卡 | — | — | — | 13.6659 | 34.4566 | 标杆 |
| A2 | 文本 | 500 | HP 单卡 | 0.00020 | 0.00202 | -1.732675% | 1.57823 | 32.9825 | 通过 |
| A2 | 文本 | 500 | FSDP8 | 0.00020 | 0.00260 | -2.630847% | 0.26066 | 11.9046 | 通过 |
| A2 | 文本 | 500 | EP8 + FSDP8 | 0.00040 | 0.00190 | -2.617791% | 0.31727 | 12.3963 | 通过 |
| A2 | 文本 | 500 | TP2 + FSDP4 | 0.00070 | 0.00189 | -3.044635% | 0.65820 | 12.0789 | 通过 |
| A2 | 文本 | 500 | CP2 + FSDP8 | 0.00030 | 0.00202 | +2.314875% | 0.50317 | 8.8347 | 通过 |
| A2 | 文本 | 500 | TP2 + EP4 + FSDP4 | 0.00070 | 0.00229 | -2.903335% | 0.70030 | 11.7388 | 通过 |
| A2 | 文本 | 500 | CP4 + EP2 + FSDP8 | 0.00020 | 0.00208 | -1.985822% | 1.18266 | 10.8919 | 通过 |
| A2 | 混合 | 500 | HF 单卡 | — | — | — | 8.02014 | 43.0879 | 标杆 |
| A2 | 混合 | 500 | HP 单卡 | 0.00100 | 0.00856 | -1.675978% | 1.64228 | 41.8908 | 通过 |
| A2 | 混合 | 500 | FSDP8 | 0.00100 | 0.00685 | -1.428571% | 0.51961 | 16.3884 | 通过 |
| A2 | 混合 | 500 | EP8 + FSDP8 | 0.00100 | 0.00926 | +4.790419% | 0.44362 | 12.3043 | 通过 |
| A2 | 混合 | 500 | TP2 + FSDP4 | 0.00080 | 0.00641 | -2.395210% | 1.70193 | 19.4512 | 通过 |
| A2 | 混合 | 500 | CP2 + FSDP8 | 0.00100 | 0.00732 | -1.357466% | 0.99341 | 16.6708 | 通过 |
| A2 | 混合 | 500 | TP2 + EP4 + FSDP4 | 0.00080 | 0.00776 | +1.630435% | 1.04039 | 15.3185 | 通过 |
| A2 | 混合 | 500 | CP4 + EP2 + FSDP8 | 0.00100 | 0.00747 | -1.470588% | 2.02751 | 25.0923 | 通过 |

- **精度标准**：首步 loss 绝对误差 < 0.005 或相对绝对误差 < 0.5%。全部步骤（含首步）绝对误差 < 0.01 或相对绝对误差 < 1%。每步 norm 偏差 `(HP − HF) / HF` 在 [−5%, +5%] 内。
- **复跑**：每个 HP 配置独立运行两次，loss 和 norm 在日志的 6 位有效数字下逐步一致。严格零误差仍需全精度原值验证。
- **版本**：A2 混合（T025）使用 `a647e2c0`，A2 文本使用 `6f5cf073`，A5 两项使用 `1da04fa9`。表中为四份报告的正式结果，早期筛查和诊断实验另计。
- **范围**：单机单卡或 8 卡，GBS=8、MBS=1、PP=1、seed=42，最大序列长度 2048。各报告使用裁剪权重和各自的语料快照，耗时和显存仅供对应配置参考。

### 5.3 并行配置与复现

- 文本标杆在 §4.1 的 HP 命令上增加 `--model.force_hf=true`。A2 和 A5 的文本对照均设 `--training.max_steps=500`、`--training.global_batch_size=8`。
- 混合训练两侧均设 `--model.force_hf=true`。单卡标杆在下方命令末尾增加 `'--plan_overrides=[]'`，HP 使用默认替换计划。
- 表中 TP、CP、EP 分别对应 `--accelerator.tp_size`、`--accelerator.cp_size`、`--accelerator.ep_size`，省略的并行度为 1。FSDP 数字对应 `--fsdp_config.dp_shard_size`，所有配置使用 `--fsdp_config.edp_shard_size=1`。
- 单机 8 卡下，TP2 或 CP2 对应 DP4，CP4 对应 DP2。GBS 固定为 8，按 DP 调整梯度累积次数。

```bash
# 使用 §4.5 的权重与语料环境变量
NPROC_PER_NODE=1 bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --vlm \
  --training.max_steps=500 --training.global_batch_size=8
```

## 6. 限制与后续

### 6.1 限制

- 文本 recipe 只接受**文本 checkpoint**（`model_type: qwen3_5_moe_text`）；完整多模态权重
  走 VLM recipe，传错会得到明确报错。
- HF 与 HP 对比时，每行只放一条文档，避免打包文档的边界处理差异。§5.2 使用每条 1984 个 token 的 WikiText-103 样本。
- 文本 CP 的约束：纯 Ulysses 要整除 16 个 query 头，所以 CP 度只能是 1 / 2 / 4 / 8 / 16；
  每个 rank 的序列长度必须是 GDN chunk（64）的整数倍；packed 多文档与 CP 的组合未验证。
- packed 批次约束：开启路由辅助损失时必须提供 `token_valid_mask`；含 full attention 时必须给
  4D 文档隔离掩码 —— 违反任一条会直接报错。
- 一行里打包了多个文档时，`micro_batch_size` 必须为 1。`micro_batch_size > 1` 要求每行最多只有一个
  文档边界（尾部填充产生的那个边界可以）。模型无法区分填充和真实的第二个文档，所以这种用法下
  语料的每一行必须超过序列预算的一半，例如每行 1984 个 token 的 WikiText-103 语料。
- 单个 rank 每步处理多行时，全词表的 logits 会放不进显存，需要改用分块交叉熵
  （`loss_fn: ChunkedCausalLMLoss`，文本 recipe 默认没有配置，需要自行加上）。框架的分块损失
  不支持 TP 大于 1，所以 TP 配置只能用默认损失，并保持每个 rank 的行数较少。
- VLM：不支持打包；路由辅助损失未实现；视觉塔只做 FSDP。
- VLM 的视觉塔在 TP 下保持复制。TP2 后每个 rank 只剩 1 个 KV 头，无法再按 CP2 做纯 Ulysses 切分。
- VLM CP 要求每个分片包含完整的 64-token GDN 块。默认尾部对齐 128，CP4 时自动提高至 256。
- 文本与图文混合 + 数据并行：某个 rank 的批次没有图片时，会在输入嵌入之后用一张占位图跑一次视觉塔，
  输出乘 0 接入 loss。视觉塔的 FSDP 集合通信因此在整个并行组内顺序一致；否则带图的 rank 与纯文本的
  rank 会死锁在视觉塔的 all-gather 上。
- VLM 批维度固定为 1：`QwenHFVLMParallelBatch` 要求 `input_ids.shape[0] == 1`，因此 `micro_batch_size > 1`
  会直接报错（`Qwen VLM CP requires one nonempty conversation`）；把多条问答拼成多轮
  对话也不增加监督 token —— 标签只从最后一个回复起点开始监督。§5.2 对所有训练步逐步判定。
- VLM 单样本超过 `max_seq_len` 会被整条拒绝，而不是截断媒体 span
  （`Omni sample exceeds max_seq_len; refusing to truncate a possible media span`）。
- 融合 GDN 依赖与 SoC 匹配的 FLA-NPU 包；否则回落 eager（只降性能）。
- 本轮报告未覆盖收敛评估、HSDP、PP、多机或完整 35B 权重。

### 6.2 后续发展

- 文本 CP：验证 packed 多文档与 CP 的组合，并实测长序列（≥ 8k）下的显存收益。
- VLM 路由辅助损失：在 chunk loss 与 CP 前向里补辅助损失聚合。
- VLM 打包：支持多条对话 packed 行，同时保持文档隔离。
- VLM 批维度：支持 `micro_batch_size > 1`（逐行 pad、按行处理 mask 与图像 span），
  让短答案真实数据也能做逐步对比。
- 多轮监督：把 loss 覆盖到每个 assistant 回复，而不是只监督最后一个。
- 全模型验收：官方 35B 权重与真实语料上的精度、吞吐与显存。
- 英文 README（#1518 要求默认英文版并同步 `README.zh.md`）。

## 复现资产

### 权重

两套权重均从 Qwen3.5-35B-A3B 裁剪，保留 4 层语言模型、hidden 2048 和 top-8 路由。将 `HP_MODEL_DIR` 指向对应目录。

- 文本单卡和多卡使用 `Qwen3.5-35B-A3B-text4-e32`（1.561B），含 3 层 GDN、1 层全注意力、32 个路由专家。
- 混合训练使用 `Qwen3.5-35B-A3B-vl4`（4.447B），含 2 层视觉模块、256 个路由专家，目录中需包含 Processor 资产。

### 数据

- 文本使用 `wikitext103_train_1984.jsonl`，每行一个 `{"text": "..."}` 样本，补齐到 2048。A2 使用 62,318 行，A5 使用 16,000 行，两个平台分别与各自的 HF 标杆对比。
- 混合训练的纯文本与图文样本比例均为 3∶1。A2 使用 `mixed_vlm_text_3to1_rich_2048.jsonl`（24,000 条纯文本、8,000 条图文），A5 使用 `mixed_vlm_text_3to1_long.jsonl`（12,336 条纯文本、4,112 条图文）。按最后一轮助手回复的有效 token 加权计算损失。

### 训练日志

每组保存一份 HF 标杆日志和两份独立 HP 日志。逐步核对样本数、有效 token 数、学习率，再按 §5.2 比较
`training/total_loss` 与 `training/grad_norm`。记录完整的超标步号，耗时使用 `performance/step_time`。

## 进一步阅读

- [主 recipe](recipe/qwen3_5_moe.yaml) 与 [启动脚本](recipe/run.sh)
- [VLM recipe](recipe/qwen3_5_moe_vlm.yaml)（`run.sh --vlm` 启动）
- [安装指南](../../../docs/installation.md)
- [Docker 镜像](../../../docker/OVERVIEW.md)
- [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)
- 实现入口：`modeling_qwen3_5_moe.py`、`qwen3_5_moe_spec.py`；回归测试在
  `tests/ut/models/qwen3_5_moe/`。

## Ascend VL40

在仓库根目录运行下面的命令。将两个路径替换为本机的模型目录和 JSONL 文件。
启动脚本沿用 `scripts.train_vl` 和 [qwen3_5_moe_vlm.yaml](recipe/qwen3_5_moe_vlm.yaml)，
自动设置全局批量 8、每卡批量 1 和 DP 分片 8。示例使用随机初始化，动态序列长度上限为 4096。

```bash
export HP_MODEL_DIR=/path/to/Qwen3.5-35B-A3B-vl40
export HP_DATA_PATH=/path/to/vlm_messages.jsonl
NPROC_PER_NODE=8 bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --vlm \
  --accelerator.ep_size=8 --fsdp_config.edp_shard_size=1 \
  --model.load_base_model=false --dataset.data_config.max_seq_len=4096 \
  --training.max_steps=100 --training.enable_vl40_optimization=true
```

`training.enable_vl40_optimization` 默认关闭。开启后，配置解析器在处理完全部命令行参数后
统一设置以下选项。无需手工生成 `plan_overrides`，也无需追加下方的分项命令。

| 优化 | 自动设置 |
| --- | --- |
| 整层 FSDP 和零拷贝通信 | `hp_layer_fsdp=true`、`comm_fusion_modules=[root]`、`comm_fusion_zero_copy=true` |
| 专家计数交换 | 给原有 `GroupedExperts` 设置 `exchange_expert_counts=true`，保留 GDN 和 CP 规则 |
| 优化器与梯度 | `coalesce_adamw=true`、`scale_local_gradients_in_bf16=true`、`coalesce_grad_scaling=true` |
| 手动 GC | `manual_gc=true`、`gc_steps=100` |
| 模型与算子 | `hp_vl40_fast_path=true`、`ops.rms_norm=torch_npu`，按模型适配规则替换 RMSNorm 和视觉注意力 |

统一开关优先于表中的分项设置。如需单独调整这些选项，请省略统一开关，按下文分项配置。
开关不调整并行度、批量、初始化方式、训练步数、数据或随机种子。

仅适用于 40 层语言模型、30 层 GatedDeltaNet、256 个专家且每个 token 选择 8 个专家、
27 层视觉塔的 Qwen3.5-35B-A3B HF VLM。每个样本支持纯文本或单图。要求 8 张 Ascend NPU，
TP、CP、PP 均为 1，EP 和 DP 分片均为 8，EDP 分片为 1。保留配方的 BF16、FP32 归约、
SDPA、自动 FSDP 包装，关闭外层激活重计算和编译。需要支持 NPU 图捕获、分组矩阵乘、
MoE 重排及匹配的 FLA NPU 算子包。

[模型适配器](qwen3_5_moe_spec.py) 在构建时选择融合 RMSNorm 和单图视觉注意力，并开启
EP 专家反向通信重叠与 GatedDeltaNet 前反向图。视觉塔在同一张图片的各层间复用旋转位置表。
FSDP 在首次聚合时按优化器确定的参数顺序建立通信布局，后续复用聚合缓冲区和分片梯度视图。
GDN 在构建时为 128 至 1024 的 128 倍数长度准备图，反向时重算中间激活，其他长度沿用原算子。
图捕获会增加模型构建时间。
融合算子的舍入顺序可能改变，需按相同输入对照损失和梯度范数。

## 可选的 VLM 整层通信分组

在 8 卡 VLM 命令中追加以下参数。每个解码层的稠密参数集中通信，路由专家仍单独分片。
该组合面向 TP、CP、PP 均为 1，EP 和 DP 分片均为 8，EDP 分片为 1 的 HF 模型。
已有模型配置覆盖项时，请合并到同一个字典中。手动指定 FSDP 包装类时请勿同时启用。

```bash
  --model.config_overrides='{hp_layer_fsdp: true}' \
  --fsdp_config.comm_fusion_modules='[root]' --fsdp_config.comm_fusion_zero_copy=true
```

如需同时启用专家计数交换、AdamW 合并更新和分组梯度处理，请先按 4.5 节配置
`HP_MODEL_DIR` 和 `HP_DATA_PATH`。以下命令从原配方读取完整的模块替换规则，
仅为 GroupedExperts 添加计数交换选项，保留 GatedDeltaNet 和 CP 规则。

```bash
recipe=hyper_parallel/models/qwen3_5_moe/recipe
rules=$(python - "$recipe/qwen3_5_moe_vlm.yaml" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as stream:
    rules = yaml.safe_load(stream)["plan_overrides"]
for rule in rules:
    impl = rule["replace"]["implementation"]
    if isinstance(impl, dict) and impl.get("_target_") == "hyper_parallel.components.modules.GroupedExperts":
        impl["exchange_expert_counts"] = True
print(yaml.safe_dump(rules, sort_keys=False))
PY
)
NPROC_PER_NODE=8 bash "$recipe/run.sh" --vlm \
  --accelerator.ep_size=8 --fsdp_config.edp_shard_size=1 \
  --model.config_overrides='{hp_layer_fsdp: true}' \
  --fsdp_config.comm_fusion_modules='[root]' --fsdp_config.comm_fusion_zero_copy=true \
  --plan_overrides="$rules" --optimizer.coalesce_adamw=true \
  --optimizer.scale_local_gradients_in_bf16=true --training.coalesce_grad_scaling=true \
  --training.manual_gc=true --training.gc_steps=100
```

合并更新限于满足连续布局要求的参数。仅对无需跨卡归约且缩放因子为 1/8 的适用
BF16 梯度进行本地缩放。分组梯度处理保留先归一化、再裁剪的舍入顺序。

### 手动 Python GC 回收

Python 自动分代 GC 的 gen2 全量回收会在任意训练步触发，单次停顿在 8 卡
Ascend 910B3 的 VLM 训练中可达 0.3–0.55 s/rank；各 rank 错峰回收会形成明显的
step 长尾并放大集合通信等待。开启手动 GC 后，训练入口会暂停自动循环 GC 并执行
一次回收，之后每 `gc_steps` 个优化器 step 在 step 结束时执行一次完整回收：

```bash
  --training.manual_gc=true --training.gc_steps=100
```

`gc_steps=100` 是建议起点：30 步短窗内不触发周期回收，长跑中周期回收成本约每
100 步 0.6–0.9 s/rank 并计入墙钟（在 `performance/step_time` 取值之后执行）；
`training.minor_gc_steps` 与 `training.empty_cache_steps` 保持 0。长跑建议监控
主机 RSS。该开关不改变张量计算、优化器或数值，loss 与 grad_norm 与默认行为一致。
