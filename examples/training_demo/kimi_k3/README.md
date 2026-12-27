# Kimi K3 双卡训练 YAML

按数据类型选入口，再按序列长度选 YAML。四份示例使用同一个裁剪模型，含 4 层解码器，隐藏宽度 2048，每个 token 从 16 个专家中选择 4 个。默认用双卡 FSDP2、GBS 2、MBS 1 和逐头 Muon + AdamW，从随机权重训练两步，关闭 MTP 和断点保存。

| 输入 | 4K | 8K | 入口 | 视觉模块 |
| --- | --- | --- | --- | --- |
| 离线索引文本 | [llm_4k.yaml](llm_4k.yaml) | [llm_8k.yaml](llm_8k.yaml) | [train_lm.py](../../../scripts/train_lm.py) | 构建并冻结 |
| 在线图文预训练 | [vlm_4k.yaml](vlm_4k.yaml) | [vlm_8k.yaml](vlm_8k.yaml) | [train_vl.py](../../../scripts/train_vl.py) | 参与训练 |

单卡、八卡及全量多机配置见[模型训练指南](../../../hyper_parallel/models/kimi_k3/README.md)。需要查找并行、重算或续训用例时，可下载 [202 份历史 YAML 的参数表](catalog.csv)。

## 准备模型和数据

从仓库根目录运行，先按[环境要求](../../../hyper_parallel/models/kimi_k3/README.md)安装 HyperParallel、分词器和 Ascend 算子依赖。示例启用 `trust_remote_code`，请将可信的 K3 配置、源码、分词器及处理器放在 `./models/Kimi-K3`。使用其他目录时同步修改 YAML 中两处 `pretrained_model_name_or_path`。随机初始化无需下载预训练权重。

- **离线文本**　按[离线数据制作指南](../../../docs/guide/data/offline_preparation_guide.zh.md)准备与 K3 词表匹配的 `./data/kimi_k3/k3_text.bin` 和 `k3_text.idx`。将文件公共前缀填入 `dataset.data_path`。首次编译索引扩展需要 C++ 编译器、Make 和 `pybind11`。
- **在线图文**　准备 `./data/kimi_k3/train.jsonl`，每行一段 [messages 对话](../../../hyper_parallel/models/kimi_k3/README.md#训练数据)，末轮为助手回答。图片相对路径从 JSONL 所在目录解析。单条对话展开图片和模板后不能超过 `max_seq_len`。

```bash
export HCCL_DETERMINISTIC=true
demo=examples/training_demo/kimi_k3

# 选择一条命令，按需将 4k 换成 8k。
torchrun --standalone --nproc-per-node=2 scripts/train_lm.py "$demo/llm_4k.yaml"
torchrun --standalone --nproc-per-node=2 scripts/train_vl.py "$demo/vlm_4k.yaml"
```

## 从文本切换到图文

| YAML 字段 | 离线文本 | 在线图文 |
| --- | --- | --- |
| `dataset._target_` | `build_indexed_text_dataset` | `build_online_omni_mapping_dataset` |
| `dataloader._target_` | `FixedBatchDataLoader` | `OmniPackingLoader` |
| `dataloader.get_batch._target_` | `KimiK3TextBatch` | `KimiK3OmniBatch` |
| `model.freeze_config` | `[vision_tower, mm_projector]` | 移除该字段 |
| 训练步数 | `training.train_iters` | `training.max_steps` |

`freeze_config` 只冻结参数，仍会创建视觉塔和投影层。全程离线文本训练时，冻结这两个模块可避免恢复没有梯度的视觉参数的优化器状态。图文训练时保持它们可训练。切换数据类型时应一起更换入口、数据集、批处理和标签设置。

离线索引数据使用已移位标签，保留 `labels_are_shifted: true`。在线图文使用 `dataset.training_mode: pretrain`，对话文本参与监督，图像占位符被屏蔽。改成 `sft` 后仅监督末轮助手回答。短回答即使打包到 8K，参与损失计算的 token 仍可能很少。

每步监督占比按 `data/step_tokens / (global_batch_size × max_seq_len)` 计算。以双卡 4K 示例为例，若日志显示 7668 个有效 token，占比为 7668 / 8192，即 93.60%。实际值取决于数据。8K 表示打包总长度上限，独立文档之间仍有注意力边界。

## 切换并行策略

下表基于四层模型和两个进程。TP、CP、EP、PP 和 `sequence_parallel` 位于 `accelerator` 下，两种分片度位于 `fsdp_config` 下。每行从默认配置独立修改。

| 策略 | TP | CP | EP | PP | SP | dp_shard_size | edp_shard_size | 补充条件 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| FSDP2 | 1 | 1 | 1 | 1 | 关 | 2 | 2 | 每个 DP 副本一条样本 |
| EP2 | 1 | 1 | 2 | 1 | 关 | 2 | 1 | 专家数须能被 EP 整除 |
| TP2 | 2 | 1 | 1 | 1 | 开 | 1 | 2 | 同时检查 KDA 和 MLA 头数 |
| CP2 | 1 | 2 | 1 | 1 | 关 | 2 | 2 | 核对序列分段和文档边界 |
| PP2 | 1 | 1 | 1 | 2 | 关 | 1 | 1 | 顶层添加 `pipeline: {schedule: 1f1b, split_points: [2]}` |

总进程数为 DP × TP × CP × PP。EP 复用已有进程。每个 DP 副本每步处理的微批数为 `GBS / (DP × MBS)`，应为正整数。双卡 FSDP2 下若将 MBS 提至 2，GBS 至少要设为 4。流水线还需满足调度要求。

例如，从双卡 FSDP2 切换至 EP2，可直接覆盖两个字段。

```bash
torchrun --standalone --nproc-per-node=2 scripts/train_lm.py examples/training_demo/kimi_k3/llm_4k.yaml \
  --accelerator.ep_size=2 --fsdp_config.edp_shard_size=1
```

## 重算、卸载与续训

用下表中的一个值替换顶层 `activation_checkpoint`。层下标从 0 开始，`linear_attn_config` 中的 KDA 和 MLA 层号从 1 开始。

| 目的 | `activation_checkpoint` 的值 |
| --- | --- |
| 关闭 | `{mode: 'off'}` |
| 全重算 | `{mode: full, full: {recompute_layer: [0, 1, 2, 3]}}` |
| 选择性重算 | `{mode: selective, selective: {recompute: {self_attn: [0, 1, 2, 3]}}}` |
| 卸载 MoE 激活 | `{mode: selective, selective: {swap: {block_sparse_moe: [1, 2, 3]}}}` |

首次保存时在 `checkpoint` 中设置 `save_ckpt: true`、正数 `save_steps` 和独立的 `checkpoint_dir`。完整续训时，将以下字段合并到原有 `checkpoint` 中，调整真实路径和总步数上限。从第 26 步再训练 25 步，上限应设为 51。

```yaml
checkpoint:
  restore_from: ./outputs/kimi_k3/llm_4k/ckpt/global_step_26
  restore_optimizer: true
  restore_train_state: true
  restore_dataloader_state: true
```

恢复前核对模型结构、冻结范围、优化器和数据顺序。`build_per_head_muon` 同时创建 Muon 和 AdamW，即使只写了 `adamw_config`。单独使用 AdamW 的历史断点应单独核对优化器状态。

## 查询历史配置

[参数表](catalog.csv)以 `phase` 和 `case` 联合标识一份历史 YAML。可先按 `route`、`length` 和 `optimizer` 筛选，再比较并行度、批量和重算设置。例如筛选“长序列”中的 `lm4dp` 和 `lm4ep`，即可核对上面 EP2 示例改动的两项参数。

| 轮次 | 份数 | 主要变量 |
| --- | ---: | --- |
| 长序列 | 36 | 4K、8K、MBS、单卡与双卡并行 |
| 双优化器 | 28 | Muon + AdamW、PP 切换、重算与卸载 |
| 监督量及断点 | 28 | 有效 token 占比和断点恢复 |
| 首轮矩阵 | 85 | 数据布局、模型规模、扩缩卡与混合并行 |
| 视觉开关 | 8 | 额外的视觉构造开关及图文回归 |
| 历史升精度实验 | 17 | 诊断不同计算精度的影响 |

`FSDP` 和 `EDP` 分别表示两种分片度。`stop_step` 表示配置的总步数上限，`restore` 表示请求加载的状态。表内包含基线、诊断和未通过的用例，不能用于统计验收通过率。历史图文预打包数据、视觉开关和升精度实验依赖额外的读取器或实验代码。此处仅汇总其配置，四份示例均使用仓库自带的训练入口和数据管线。
