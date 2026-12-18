# Qwen4 Exp 训练精度验证

验证目标是将模型实现、参数分片和 CP/EP 组合引起的误差分开观察：先用结构/模块对照确认模型本身，
再用固定初始权重、固定数据和恒定学习率比较四条训练路径的逐步 loss。当前验证使用裁剪配置和直接训练
循环，不覆盖完整权重、完整 Trainer 或大词表模型。

## 裁剪模型与验证矩阵

[validation/config_precision.json](../validation/config_precision.json) 是 8 层裁剪配置，约
36,580,176 个参数，单卡可容纳完整权重、梯度和 AdamW 状态：

| 部分 | 裁剪值 |
| --- | --- |
| 解码器 | 8 层，宽 256，4 路残差流 |
| 层类型 | 6 层 GDN + 2 层 QSA（每 4 层一个 QSA） |
| GDN | 4 个 K 头，12 个 V 头，头宽 32 |
| QSA | 8 个查询头，2 个 KV 头，头宽 64；压缩比 4，预算 8 |
| MoE | 32 个路由专家，每 token 选 10 个，专家/共享分支中间维 128 |
| PLE | 第 2、6 层，嵌入宽度 256，三元组 |
| 视觉塔 | 2 层，宽 128，4 个头，输出宽 256，patch 16，spatial merge 2 |
| 词表 | 4096，包含媒体标记、padding 和 EOS |
| MTP | 1 层，共享词嵌入 |

配置和训练配方分别位于 [validation/config_precision.json](../validation/config_precision.json)
和 [recipe/qwen4_exp.yaml](../recipe/qwen4_exp.yaml)。模型为随机初始化；完整模型尺寸由训练时的
本地 `config.json` 决定。

| 编号 | 实现 | 卡数 | FSDP | CP | EP | 独立数据副本数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 原生 Transformers | 1 | 1 | 1 | 1 | 1 |
| B | HyperParallel | 1 | 1 | 1 | 1 | 1 |
| C | HyperParallel | 4 | 4 | 1 | 1 | 4 |
| D | HyperParallel | 4 | 4 | 2 | 2 | 2 |

三组配对为 A→B、B→C、C→D。所有路径 TP=PP=1；D 的专家数据并行分片度为 2。四条路径使用相同的
固定初始权重、相同的数据生成方式和恒定学习率：

- 计算使用 BF16，保留 FP32 主权重，FSDP 梯度归约使用 FP32；
- AdamW，学习率 `1e-5`，betas `(0.9, 0.95)`，weight decay `0.01`，裁剪范数 `1.0`；
- 关闭 MTP、路由辅助损失、KV cache 和 dropout；视觉塔参与训练；
- 原生 HF 使用 eager 专家，HyperParallel 使用 GroupedExperts 和配方中的 GDN。

## 数据与计算口径

验证提供两种数据，均不随仓库分发：

1. **合成数据（快速对齐）**：每步 4 个样本、序列长度 128，按样本编号生成图像和随机文本 token；
   每个样本预置 96 个监督目标。初始状态固定为一份 FP32 原生 HF 权重。适合快速检查并行路径和
   数值误差；loss 接近 `ln(4096)` 属预期现象，不能衡量收敛质量。
2. **真实图文数据（COCO128）**：将 COCO128 照片与 Karpathy COCO 描述按 COCO ID 配对，
   128 张图、636 条描述；按种子 `20261214` 每轮重新打乱，取前 2,000 对，共 106,165 个监督
   token。图像缩放到 64×64、像素映射到 `[-1, 1]`，静态图复制两帧，按 2×2 合并块排列 16 个
   16×16 patch；序列由 BOS、视觉起始、4 个图像占位符、视觉结束、描述、EOS 组成，右侧补零。
   词表为 4096，每个 UTF-8 字节加一作为 token，前缀和 padding 标签为 `-100`。
   训练集有重复，曲线只用于验证数值一致性，不衡量泛化。

每步记录更新前 FP32 loss、裁剪前全局梯度范数、学习率、目标 token 数、输出头主权重更新范数，
以及全局输入摘要和初始权重摘要；不同路径必须使用相同的初始文件、批次摘要、学习率和监督数。
`run_precision.py` 直接调用模型和优化器，不经过在线数据加载器或 Trainer 回调；脚本拒绝覆盖
已有初始文件或输出文件，复测时使用新目录。

## 判定规则

对每组配对，左侧为参考。第 `t` 步的绝对误差为 `abs(candidate[t] - reference[t])`，相对误差为
`abs / abs(reference[t])`。要求整个步数窗口完整、顺序一致、指标有限，且初始权重摘要、批次摘要、
学习率和监督数逐步相同。

**整组通过条件：`max(abs) < 0.01` 或 `max(rel) < 0.01`（严格小于），在整个窗口上判断，不能
按步混用两种条件。**

## 验证结果

以下结果为四张 Ascend 910B3 卡上使用 Transformers 5.24.1 参考实现测得；逐步原始数据保存在
[precision/coco_steps.csv](coco_steps.csv) 和 [precision/synthetic_steps.csv](synthetic_steps.csv)。

### 真实图文 500 步

| 对照 | 最大绝对误差 | 最大相对误差 | 越界步数 |
| --- | ---: | ---: | ---: |
| Transformers 单卡 → HP 单卡 | 0.00481319 | 0.059282% | 0 / 0 |
| HP 单卡 → FSDP4 | 0.00372410 | 0.052060% | 0 / 0 |
| FSDP4 → FSDP4+CP2+EP2 | 0.00507450 | 0.062624% | 0 / 0 |

| 训练路径 | 第 1 步 loss | 第 500 步 loss | 前 50 步均值 | 末 50 步均值 |
| --- | ---: | ---: | ---: | ---: |
| Transformers 单卡 | 8.344196 | 6.267800 | 8.162721 | 6.316001 |
| HP 单卡 | 8.344942 | 6.266782 | 8.162701 | 6.315681 |
| FSDP4 | 8.345861 | 6.267055 | 8.162972 | 6.315473 |
| FSDP4 + CP2 + EP2 | 8.346349 | 6.267304 | 8.162955 | 6.315721 |

目录调整/公共组件审查后另做 3 步回归，三组最大绝对误差分别为 `0.00084019`、`0.00156593`、
`0.00196552`，最大相对误差分别为 `0.010074%`、`0.018779%`、`0.023577%`，均通过。

### 合成数据 100 步

| 对照 | 最大绝对误差 | 最大相对误差 | 最大误差步 | 越界步数 |
| --- | ---: | ---: | ---: | ---: |
| A → B | 0.00458145 | 0.054930% | 27 | 0 / 0 |
| B → C | 0.00598240 | 0.071904% | 92 | 0 / 0 |
| C → D | 0.00480938 | 0.057764% | 92 | 0 / 0 |

### CSV 字段与用途

`steps.csv` 由 [precision/tools/compare_precision.py](tools/compare_precision.py) 生成，是逐步
对照证据，不是训练输入。每行包含：

- `step`、`initial_sha256`、`batch_sha256`、`lr`；
- 各路径（`hf_`、`hp_`、`fsdp_`、`hybrid_`）的 `loss`、`norm`，COCO 数据还包括 `tokens` 和
  `head_update`；
- 三组配对的 `abs`、`rel`、`norm_abs` 及最大误差/越界信息（汇总写入 `results.json`）。

CSV 可用于独立重算最大误差、定位首次越界步和生成曲线；删除 CSV 不影响按脚本重新复现实验。

## 复现命令

从仓库根目录在已安装 HyperParallel 的环境中执行。以下命令分别生成合成初始化和读取 COCO
压缩包，原始数据需自行下载。

### 合成数据 100 步

```bash
T=hyper_parallel/models/qwen4_exp/precision/tools
V=$(mktemp -d)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python "$T/run_precision.py" prepare "$V/init.pt" "$V"
for case in hf hp fsdp hybrid; do
  case "$case" in
    hf|hp) count=1 ;;
    fsdp|hybrid) count=4 ;;
  esac
  python -m torch.distributed.run --standalone --nproc-per-node="$count" \
    "$T/run_precision.py" "$case" "$V/init.pt" "$V/formal" --steps 100 || exit 1
done
python "$T/compare_precision.py" "$V/formal"
```

### 真实图文 500 步

```bash
T=hyper_parallel/models/qwen4_exp/precision/tools
V=$(mktemp -d)
curl -fLsS https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$V/coco128.zip"
curl -fLsS https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip \
  -o "$V/caption_datasets.zip"
python "$T/prepare_coco.py" "$V" --steps 500
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python "$T/run_precision.py" prepare "$V/init.pt" "$V"
for case in hf hp fsdp hybrid; do
  case "$case" in
    hf|hp) count=1 ;;
    fsdp|hybrid) count=4 ;;
  esac
  python -m torch.distributed.run --standalone --nproc-per-node="$count" \
    "$T/run_precision.py" "$case" "$V/init.pt" "$V/formal" --coco "$V/coco.pt" --steps 500 || exit 1
done
python "$T/compare_precision.py" "$V/formal" --coco --steps 500
```

## 适用范围与限制

- 验证使用裁剪模型（36.58M 参数）和直接训练循环，结果不能外推到完整权重、完整 Trainer 或
  大词表模型；
- 只覆盖单机四卡 FSDP4 + CP2 + EP2，未覆盖 TP、PP、多机、融合算子、MTP 训练目标和路由辅助损失；
- 未验证多卡断点续训、确定性复跑、稳态吞吐和峰值显存；
- 合成数据 loss 接近 `ln(4096)` 属于预期，COCO 数据的首尾窗口均值变化只用于观察学习趋势；
- 逐 step 最大误差口径与 qwen3 的平均 MAE/MRE 口径不同。
