# Qwen3.5-MoE 训练指南（HyperParallel）

Qwen3.5-MoE 是文本 MoE 模型。本目录是它在 HyperParallel 下的原生实现，
支持用 HF 配置与 checkpoint 参数名直接加载，并用模型族拼装解码器。
推荐起点是 [`recipe/qwen3_5_moe.yaml`](recipe/qwen3_5_moe.yaml)。

> **Recipe 范围**：完整模型（未裁剪）；支持预训练权重加载，但本文已验证的是随机初始化；
> 支持真实语料，但本文已验证的是合成数据；常规训练，不含 benchmark-only 设置。
> `--model.force_hf=true` 可切回原生 Transformers 实现做对照。

## 1. 支持范围与已验证 recipe

| Recipe | 用途 | 硬件与规模 | 并行配置 | 验证状态 |
| --- | --- | --- | --- | --- |
| [`qwen3_5_moe.yaml`](recipe/qwen3_5_moe.yaml)（启动脚本 [`run.sh`](recipe/run.sh)） | 文本预训练 / 微调 | 910B3，每卡 64GB HBM；单机 1 卡或 8 卡 | 单卡 `tp=1 cp=1 fsdp=1`；8 卡 `tp=2 cp=1 fsdp=4` | 启动 + 权重一致性 + 同拓扑精度（200 步）+ 续训 + 确定性已验证；跨 TP 拓扑、收敛、全模型性能未验证 |

验证状态只表示已有的证据等级：启动检查、短跑正确性、吞吐测量、收敛评估。
配置未经验证时会明确标注；仅实现了模型并不等于该 recipe 或并行组合已被支持。

| 能力 | 状态与已验证范围 |
| --- | --- |
| FSDP / HSDP | FSDP 已验证（8 卡，`dp_shard_size=4`）；HSDP 未验证 |
| TP / CP / EP / PP | TP=2 已验证（8 卡）；CP=2 当前不支持（见 §6）；EP、PP 未验证 |
| 混合精度 | 参数 bf16、归约 fp32（recipe 值），已验证 |
| MoE 路由辅助损失 / padding | `attention_mask` 与 `token_valid_mask` 均已验证可排除 padding（§5.6） |
| 融合 GDN | 默认启用 `ascendc` 融合后端（需匹配 SoC 的 FLA-NPU 包）；不可用时回落 eager（§5.7） |
| 激活重算 / offload | recipe 为 `activation_checkpoint.mode: off`；其它模式未验证 |
| 权重保存 / 续训 / 导出 | 续训已验证（同 horizon，逐位一致）；导出未验证；recipe 默认 `checkpoint.save_ckpt: false` |

## 2. 环境与资产准备

### 环境

按 [安装指南](../../../docs/installation.md) 准备基础环境，再对齐下表。表中是实际跑通验证的组合，
不是完整的支持版本范围。

| 组件 | 已验证版本或要求 |
| --- | --- |
| HyperParallel | 提交 `b8c2318d` 加本目录改造 |
| 设备与显存 | Ascend 910B3；每逻辑设备 64GB HBM；单机 8 卡 |
| Python | 3.10.12 |
| PyTorch / torch_npu | 2.13.0+cpu / 2.13.0 |
| CANN | 9.2.1（`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1`） |
| Transformers | 5.19.0 |
| 额外编译依赖 | `pybind11>=2.12.0`、Python 开发头文件（如 `python3.10-dev`）、C++ 工具链 |
| 额外算子 | `triton-ascend 3.2.0`（已安装，但未能解锁 CP，见 §6） |

训练启动有一个硬前置：Trainer 第一次 import 数据集模块时会**就地编译** Indexed Dataset 的
C++ helper（`hyper_parallel/data/offline/csrc`）。缺 `pybind11` 报 `pybind11/numpy.h: No such file`，
缺头文件报 `Python.h: No such file`，两者最终都表现为
`ModuleNotFoundError: hyper_parallel.data.offline._indexed_helpers_cpp`。编译产物 `*.so` 已被 `.gitignore` 覆盖。

`transformers` 的 `causal_conv1d` 与 `flash-linear-attention` 缺失时会回退到参考实现，
结果正确但更慢。

### 模型权重与 tokenizer

- 模型来源与版本：由 `model.pretrained_model_name_or_path` 指定；recipe 里是占位路径
  `/path/to/qwen3_5_moe_checkpoint`，使用前必须替换为本地目录或仓库 id。
- 必需文件：`config.json`、权重分片、tokenizer 文件（`tokenizer.json` 或 `vocab`/`merges`）。
- 权重格式：safetensors，`model.torch_dtype: bfloat16`；加载时 `model_init_dtype: float32`。
- 加载行为：支持完全离线的本地目录。本机的 `huggingface.co` 直连不可达，
  离线运行前必须把全部资产落地，否则会在加载权重或数据集时失败。
- tokenizer：本 recipe 没有为 tokenizer 单独指定路径，实际与模型路径一致。
  若 tokenizer 与模型目录不同，需要显式覆盖 `dataset.model_assets.tokenizer` 的
  `from_pretrained` 参数（实现见 `hyper_parallel/data/text/build_tokenizer.py`）。

### 训练数据

- 数据集：`Salesforce/wikitext`，`config_name: wikitext-103-raw-v1`。
- 格式与字段：在线 mapping 数据集，`data_transform.data_type: plaintext`，文本字段为 `text`。
- 预处理：按 `data_config.max_seq_len: 2048` 切窗，`labels_are_shifted: true`，
  attention mask 在 dataloader 内生成；`dataloader.min_buffered_samples: 32`。
- 示例数据：`dataset.data_path` 也可以指向本地 jsonl（每行 `{"text": "..."}`）。
  本文验证用的是合成 jsonl，只用于验证链路能跑通，不代表真实语料上的训练效果。

短跑时需要满足两个约束：样本长度要能凑出完整 batch（太短会出现“无 batch”报错）；
`training.global_batch_size` 必须能被 `micro_batch_size × dp_world_size` 整除。

## 3. 快速开始

在仓库根目录执行，并先准备好环境与资产。

### 零配置冒烟（单卡 100 步）

不给任何权重或数据路径，脚本会生成一套 tiny 资产（约 0.5MB 的 2 层模型 + 合成语料），
在单卡上跑 100 步，用于确认环境与代码链路可用：

```bash
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --single
```

- 资产默认写到 `${HP_TINY_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/hyper_parallel/qwen3_5_moe_tiny}`，
  存在时直接复用；`HP_TINY_DIR` 可改位置。
- 该路径把 `max_steps` 默认为 100；显式传 `--training.max_steps=N` 可覆盖。
- 实测：约 52 秒完成（含建资产与加载），峰值已分配 0.2GB，loss 4.32 → 4.23。

### 真实权重

单卡：

```bash
export HP_MODEL_DIR="/absolute/path/to/qwen3_5_moe_checkpoint"
export HP_DATA_PATH="/absolute/path/to/train.jsonl"   # 也可省略，改用 recipe 的 Salesforce/wikitext
torchrun --standalone --nproc_per_node=1 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=50
```

本文 §5 的 50 步观测结果，就是用「本地 tiny checkpoint + 本地合成 jsonl + 上面的命令」得到的。

也可以直接用启动脚本；它读取同一组环境变量：

```bash
HP_MODEL_DIR="/absolute/path/to/qwen3_5_moe_checkpoint" \
HP_DATA_PATH="/absolute/path/to/train.jsonl" \
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --single
```

单卡需要「权重 + 梯度 + 优化器状态」放进一张卡。本文的 4.38B fixture 单卡会在
`optimizer.step()` 处 OOM（fp32 梯度与两个 Adam 状态合计约 52 GiB），单卡只适合
~1B 以下的 checkpoint；4.38B 请用下面的 8 卡入口。

单机 8 卡（脚本默认 `tp=1 cp=1 ep=2 fsdp=4`、`global_batch_size=8`，
后者必须能被 `micro_batch_size × dp_world_size=8` 整除）：

```bash
HP_MODEL_DIR="/absolute/path/to/qwen3_5_moe_checkpoint" \
HP_DATA_PATH="/absolute/path/to/train.jsonl" \
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --distributed
```

已验证的 8 卡 TP 组合需要显式改并行度：

```bash
torchrun --standalone --nproc_per_node=8 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=50 --training.global_batch_size=4 \
  --accelerator.tp_size=2 --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=4
```

切回原生 Transformers 实现做对照，只加一个开关：

```bash
torchrun --standalone --nproc_per_node=1 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --model.force_hf=true --training.max_steps=50
```

### 多机 recipe

本目录的 `run.sh` 只封装了 `--standalone` 单机启动，**不提供多机入口**。
多机需要自行用 `torchrun --nnodes --node_rank --master_addr --master_port` 调用
`examples/training_demo/train_text.py`，并保证每个节点上的资产与配置一致。
world size 必须满足 `world = dp × cp × tp × pp`，FSDP 的 `dp_shard_size` 摊在 `dp × cp` 上
（规则见 `hyper_parallel/distributed/mesh.py`）。多机路径本文未验证。

### 一次成功运行的样子

- 完成：跑到设定步数（上例 50 步）并以 0 退出。
- 训练信号：`training/foundation_loss` 与 `training/grad_norm` 为有限值；
  4 层 tiny 配置下 loss 约 4.75，随步数缓慢下降。
- 日志：训练进度行在 stdout，字段包括 `step`、`training/foundation_loss`、
  `training/grad_norm`、`performance/step_time`。
- checkpoint：recipe 默认 `checkpoint.save_ckpt: false`，本次短跑不落盘。

短跑只说明上述链路可用；数值正确性、收敛与吞吐需要单独评估（见 §5）。

## 4. 完整训练与常见配置修改

完整训练只需把步数换成真实预算，并使用真实语料与目标初始化方式：

```bash
torchrun --standalone --nproc_per_node=8 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path=/absolute/path/to/train.jsonl \
  --training.epochs=1
```

| 设置 | recipe 当前值 | 修改方式 | 约束 |
| --- | --- | --- | --- |
| 模型与 tokenizer 路径 | 占位路径 | `--model.pretrained_model_name_or_path` | tokenizer 默认跟随模型路径 |
| 数据集与预处理 | `Salesforce/wikitext`，`wikitext-103-raw-v1` | `--dataset.data_path`、`--dataset.data_config.*` | 本地 jsonl 需含 `text` 字段 |
| 序列长度 | `max_seq_len: 2048` | `--dataset.data_config.max_seq_len` | CP>1 时需能被 `cp × 2` 整除 |
| 全局 / 微批大小 | `global_batch_size: 1`、`micro_batch_size: 1` | `--training.global_batch_size`、`--training.micro_batch_size` | 需能被 `mbs × dp` 整除 |
| 并行配置 | `tp=1 cp=1 ep=1 pp=1`；`dp_shard_size: 1` | `--accelerator.*`、`--fsdp_config.dp_shard_size` | 满足 `world = dp × cp × tp × pp` |
| 精度 / 重算 / offload | 参数 bf16、归约 fp32；`activation_checkpoint: off` | `--fsdp_config.mix_precision.*`、`--activation_checkpoint.mode` | 组合未验证的部分见 §6 |
| 权重保存 / 续训 | `save_ckpt: false`，目录 `./outputs/qwen3_5_moe/checkpoints` | `--checkpoint.save_ckpt`、`--checkpoint.checkpoint_dir` | 续训未验证 |

通用字段定义见 [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)。
把 recipe 迁移到其它规模时，只调整到已验证或明确支持的组合，不要默认“能启动就等于支持”。

## 5. 验证结果

测试资产：

- **裁剪 fixture**：从官方 VLM checkpoint 取前 4 层文本塔（3 层 `linear_attention` + 1 层 `full_attention`），
  保留完整宽度（hidden 2048、head_dim 256、256 专家 top-8、词表 248320、bf16），约 4.38B / 8.2GB。
  它覆盖模块级与裁剪端到端结论，**不代表全模型验收**。
- **全量文本塔**：官方权重中的 34.66B 文本部分（673 个参数）。

| 验证 | 配置与方法 | 结果 | 证据 |
| --- | --- | --- | --- |
| 权重一致性（fixture） | 4 层全宽 fixture 逐张量对比 | 63 个共享张量逐字节一致，7 个融合转换，0 未赋值 | §5.1 |
| 权重一致性（全量文本塔） | 34.66B，按键/形状映射核对 | 0 形状不匹配；10 缺/30 多均由 QKV 融合解释 | §5.1 |
| 启动冒烟 | 单卡 HP、8 卡 HP、8 卡 HF | 全部完成；单卡 HF 因显存改用 8 卡 | §5.2 |
| 精度对齐（同拓扑，200 步） | HF FSDP=8 vs HP FSDP=8 | loss MAE 2.36e-04；梯度范数 MAE 9.71e-03 | §5.3 |
| 精度对齐（跨拓扑） | HP TP=2/FSDP=4 | 本轮未纳入，见 §5.3 与 §6 | — |
| 权重续训（50→100） | 同一 horizon，全状态恢复 | loss 与梯度范数逐位一致 | §5.4 |
| 多卡确定性 | 两次独立 8 卡运行，10 步 | 逐位一致 | §5.4 |
| 模块级数值等价 | fp32 / bf16，100 步 | fp32 loss MAE 7.82e-07；bf16 1.17e-03 | §5.5 |
| 路由辅助损失与 padding | 尾部 4 个 padding token | 掩码后与无 padding 一致，梯度全有限 | §5.6 |
| 性能与显存（4 卡） | HF vs HP，统计第 6-20 步 | p50 −63.9%，吞吐 +176%，显存 +7.7% | §5.7 |
| 收敛 | — | 未评估 | — |

### 5.1 权重一致性

| 对象 | 方法 | 结果 |
| --- | --- | --- |
| 4 层 fixture | HP 加载后与 checkpoint 逐张量对比 | 63 个共享张量**逐字节相同**；7 个张量经 `_weight_conversions` 转换；0 未赋值；HF 可加载 72/72 |
| 全量文本塔 | 映射后与 HP 参数按键/形状核对 | **0 形状不匹配**；HP 缺 10 个 `self_attn.linear_qkv`，checkpoint 多 30 个 `q/k/v_proj`，正好由 `InterleaveGateQKV` 解释（8192+512+512=9216） |

全量权重采用了文本塔前缀重映射（`model.language_model.*` → `model.*`）并丢弃 `model.visual.*` 与 `mtp.*`，
但只做到键/形状级，未做 34.66B 的全张量数值加载。

### 5.2 启动冒烟

| 场景 | 并行度 | 结果 |
| --- | --- | --- |
| HP 单卡 | `tp=1 cp=1 dp=1` | 完成 |
| HP 8 卡 | `tp=2 cp=1 fsdp=4` | 完成 |
| HF 8 卡 | `tp=1 fsdp=8` | 完成 |
| HF 单卡 | `tp=1 dp=1` | 4 层 fixture 在 `global_batch_size>=4` 时仍会超出单卡 64GB（fp32 主参数 + 优化器态，实测分配 55.5GB 后 OOM），因此 HF 参考基线改用 8 卡 FSDP=8 |

### 5.3 精度对齐（200 步，同拓扑）

- 配置：4 层 fixture、bf16 参数（6 个 fp32 张量保留）、`seq_len=2048`、`global_batch_size=8`、910B3 × 8。
- 基线：HF FSDP=8；候选：HP FSDP=8（`tp=1 cp=1`）。
- 口径：逐步比较 loss 与裁剪前全局梯度 L2 范数，按 `MAE ≤ 0.01` 或 `MRE ≤ 1%` 验收。

| 指标 | MAE | MRE | 判定 |
| --- | --- | --- | --- |
| Loss | 2.36e-04 | 1.35% | 通过（按 MAE） |
| 裁剪前梯度范数 | 9.71e-03 | 3.14% | 通过（按 MAE，接近 0.01） |

抽样：step 50 `0.00211 vs 0.00208`、step 200 `0.00165 vs 0.00166`；梯度范数 step 1 `204.896 vs 204.897`。

两点说明：

- 语料是 48 行小样本的无限重复，约 50 步后 loss 降到 0.0016，`MRE` 会因分母过小而失真，此时**绝对 MAE 更有参考价值**。
- **跨拓扑未纳入本轮**：HP `TP=2/FSDP=4` 的 dp 是 4，与 HF `FSDP=8` 的 dp 不同，逐步全局样本并不一致，
  直接对比会得到误导性结论；需要先固定全局输入顺序。本轮结论明确**不覆盖 TP 拓扑**。

### 5.4 续训与确定性

续训（8 卡 FSDP=8，第 50 步存全状态，恢复后比较第 51-100 步）：

| 项 | 结果 |
| --- | --- |
| loss | **逐位一致**（max diff 0） |
| 裁剪前梯度范数 | **逐位一致**（max diff 0） |
| 抽样 | step 51 `4.65378 vs 4.65378`，gn `3.84675 vs 3.84675`；step 100 `3.94635 vs 3.94635` |

关键约束：**存盘与恢复必须使用相同的总 horizon**。余弦 LR 调度按总步数衰减，
若存盘段用 50 步、参考段用 100 步，第 50 步的权重本身就不同。做法是在同一条 100 步的 run 里
于第 50 步存盘，再用 100 步的 horizon 恢复。该结论在离线 Indexed Dataset 与在线 jsonl 上均复现。

确定性（两次独立 8 卡运行，`HCCL_DETERMINISTIC=true`，10 步）：loss 与梯度范数**逐位一致**。

### 5.5 模块级数值等价性

口径：同一份初始权重、同一份数据、同一优化器，逐步记录 loss 与裁剪前全局梯度范数；
`MAE = mean(|hp - hf|)`，`MRE = mean(|hp - hf| / |hf|)`。

- 配置：2 层 tiny（`linear_attention` + `full_attention`），4 专家 top-2，`batch=2`，`seq=24`，dropout 全 0。
- 优化器：AdamW，`lr=1e-3`；100 步；`seed=1234`。

| 精度 | 指标 | MAE | MRE | 最大绝对差 |
| --- | --- | --- | --- | --- |
| float32 | Loss | 7.82e-07 | 1.61e-05% | 3.34e-06 |
| float32 | 裁剪前梯度范数 | 2.08e-06 | 1.19e-04% | 2.91e-05 |
| bfloat16 | Loss | 1.17e-03 | 2.39e-02% | 4.04e-03 |
| bfloat16 | 裁剪前梯度范数 | 2.17e-03 | 1.24e-01% | 1.21e-02 |

子模块定位结论（4 层 fixture，fp32）：投影 5e-07、短卷积 9e-06、`decay`/`beta` 为 0、
两套 chunked delta-rule 在相同输入上 1.1e-07、gated RMSNorm 逐位相同；
全模型 fp32 等价到 loss 9.5e-07、逐层激活 4.7e-06-1.5e-05、梯度 <=1.1e-04。

注意：checkpoint 里 `linear_attn.norm.weight` 与 `A_log` 是 **float32**，对比时不能统一降成 bf16，
否则会引入约 1e-3 的伪差异。

### 5.6 路由辅助损失与 padding

`output_router_logits=True` 时，总损失为 `CE + router_aux_loss_coef × aux_loss`。
辅助损失只应统计有效 token，否则 padding 会污染专家负载均衡目标。

tiny 配置（2 层、4 专家 top-2），同一批 16 个 token，尾部补 4 个 padding token：

| 输入 | aux loss |
| --- | --- |
| 无 padding | 2.02417183 |
| padding + `attention_mask` | 2.02417183 |
| padding + `token_valid_mask` | 2.02417183 |
| padding + 两个掩码 | 2.02417183 |
| padding + 无掩码 | 2.01526809 |

- `attention_mask` 已能正确排除 padding。
- `token_valid_mask` 现在会被 `forward` 接收，并与 `attention_mask` 相乘后传给辅助损失；
  修复前它被 `**kwargs` 静默吞掉，padding 会进入路由目标。
- 带 padding 且带掩码时反向传播，34 个张量的梯度全部有限。
- 单测见 `tests/ut/models/qwen3_5_moe/test_router_aux_and_padding.py`。

### 5.7 性能与显存（4 卡）

- 配置：4 层 fixture、`tp=1/fsdp=4`、`seq_len=2048`、`global_batch_size=4`、20 步，统计第 6-20 步。
- HP 组默认使用 **融合 GDN（`ascendc` 后端）**；另列 eager 组作对照。
- 注意：HF 侧未安装 `causal_conv1d` / `flash-linear-attention`，走参考回退实现，耗时偏慢；
  且这是 4 层裁剪模型，数字不能外推为全模型结论。

| 指标 | 原始(HF) | HP 融合 GDN | HP eager |
| --- | ---: | ---: | ---: |
| step p50 | 2.3445 s | **0.6923 s** | 0.8604 s |
| step p90 | 2.3792 s | **0.7107 s** | 0.8984 s |
| 吞吐 | 3,486 tok/s | **11,770 tok/s** | 9,506 tok/s |
| 峰值已分配 | 27.15 GiB | **26.84 GiB** | 29.24 GiB |
| 峰值保留 | 31.23 GiB | **30.39 GiB** | 33.35 GiB |

- 融合组相对 HF：p50 **−70.5%**、吞吐 **+237.6%**、峰值已分配 **−1.2%**。
- 融合组相对 eager：p50 **−19.5%**、吞吐 **+23.8%**，显存同时下降。
- 融合与 eager 的模块级数值差：前向 rel L2 5.93e-03、输入梯度 7.84e-03、权重梯度约 8e-03；
  fused vs HF 端到端 20 步 loss MAE 2.33e-03。

融合 GDN 需要与当前 SoC 匹配的 FLA-NPU 构建（A2 用 `flash-linear-attention-npu-a2`）；
芯片不匹配或未安装时自动回落到 eager 并打印一次告警，显式设置 `config.gdn_backend` 可强制指定。

## 6. 限制与故障排查

| 症状 | 原因 / 检查 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: hyper_parallel.data.offline._indexed_helpers_cpp` | 缺 `pybind11` 或 Python 开发头文件 | 安装 `pybind11>=2.12.0` 与 `python3.10-dev` 后重跑 |
| `Online repeat=true source produced no batches on this rank` | 样本太短凑不出序列，或 tokenizer 编码为空 | 加长样本；确认 tokenizer 的 `encode` 返回非空 |
| `global_batch_size ... must be divisible by micro_batch_size * dp_world_size` | 全局批大小与数据并行度不匹配 | 按 `dp` 调整 `global_batch_size` |
| `HFValidationError: Repo id must be in the form ... '/path/to/qwen3_5_moe_checkpoint'` | recipe 里的 checkpoint 仍是占位符 | 设 `HP_MODEL_DIR`，或传 `--model.pretrained_model_name_or_path=<dir>`（新版 `run.sh` 会提前报错） |
| `EI0015 ... No rank ... can connect` / `EI0020 ... port ... already been bound` | 上一次运行被中断，残留的 `train_text.py` 仍占着 NPU 与 HCCL 端口 | `pkill -f train_text.py`，等 5 秒后重跑 |
| `NotImplementedError: GDN state CP requires Triton or Ascend C` | 原生模型构造线性注意力层时用默认 `eager` backend | 当前不支持 CP>1；需给原生模型补 `backend` 与 `plan_overrides` |
| `ValueError: GQA CP factors must multiply to accelerator.cp_size` | 全注意力层的 CP 子因子未配置 | 需在 recipe 里补 CP wrapper 的 `plan_overrides` |
| `Detected ... fused MoE expert weight(s) ... declared with TP sharding` | HF 实现 + TP>1 | TP 场景改用 HP 原生实现；HF 只用 FSDP |
| CPU 前向报 `npu::npu_moe_token_permute` 不在 CPU 后端 | MoE 前向依赖 `torch_npu` 算子 | 在 Ascend 设备上运行 |
| 预填充数据集上 router 辅助损失偏高 | 只提供 `token_valid_mask`、没有 `attention_mask` | 模型已接收 `token_valid_mask` 并与 `attention_mask` 相乘；确认 batch 里字段名正确 |

其它限制：

- 官方权重与官方语料的对齐未验证；§5 的精度数值来自 tiny 配置或 4 层裁剪 fixture。
- 精度对齐只覆盖同拓扑（HF FSDP=8 vs HP FSDP=8）；HP `TP=2/FSDP=4` 未纳入，因 dp 不同会导致全局样本不一致。
- 续训要求存盘与恢复的总步数一致（LR 调度 horizon）；换 horizon 的恢复不属于续训证据。
- 融合 GDN 依赖与 SoC 匹配的 FLA-NPU 包；装错 SoC 的包会被检测并回落 eager，而不是崩溃。
- `recipe/` 用单数，与仓库内其它家族的 `recipes/` 不同；这是与上游模型族模板
  （`models/qwen3/recipe/`）保持一致的有意选择，其它家族是否迁移另行安排。
- 当前只有中文版。按 #1518 的要求应提供英文默认版与同步的 `README.zh.md`，英文版待补。

## 进一步阅读

- [主 recipe](recipe/qwen3_5_moe.yaml) 与 [启动脚本](recipe/run.sh)
- [安装指南](../../../docs/installation.md)
- [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)
- [常见问题](../../../docs/faq.md)
- 实现入口（开发者参考）：`modeling_qwen3_5_moe.py`、`qwen3_5_moe_spec.py`；
  回归测试在 `tests/ut/models/qwen3_5_moe/`。
