# Kimi K3 4K / 8K 训练复现

[按场景查找实跑 YAML 和逐步结果](verified/b6c5efc4/README.md) · [LP、视觉并行及混合并行](verified/b6c5efc4/cases/README.md) · [训练指标](verified/b6c5efc4/measurements.csv) · [EP2 对照](verified/b6c5efc4/ep2.csv) · [Kimi K3 模型说明](../../../hyper_parallel/models/kimi_k3/README.md)

每个实验目录包含训练使用的 `config.yaml` 和对应的 `steps.csv`。先运行同组的预热和基线，再运行需要的候选。所有路径相对于同一个工作目录解析。训练过程使用仓库里的 Trainer，配置内的注释不影响参数值。

## 准备运行目录

在包含本目录的仓库根目录执行。第一步将实跑配置和结果导出到独立目录，再用对应版本的源码启动训练。请为每轮复现选择一个空目录，避免复用其他实验的断点。

```bash
suite=examples/training_demo/kimi_k3/verified/b6c5efc4
export RUN_ROOT="$(mktemp -d)"
export RUN_ROOT="$(realpath "$RUN_ROOT")"
git archive "HEAD:$suite" | tar -x -C "$RUN_ROOT"
git worktree add --detach "$RUN_ROOT/hp" b6c5efc4fba8aa8c89cd2f67ed77c88dc88d6cff
cd "$RUN_ROOT"
export HP="$RUN_ROOT/hp"
python -m pip install -e "$HP"
```

使用与[模型训练指南](../../../hyper_parallel/models/kimi_k3/README.md)一致的算子、模型和分词器依赖。实测环境为单机 Ascend 910B3 64 GiB、CANN 9.3.0、Python 3.11、PyTorch 和 torch_npu 2.13.0。首次使用索引数据还需要 Make、C++ 编译器和 pybind11。

将可信的 `moonshotai/Kimi-K3` 源码、模型配置、词表及图像处理器放在 `models/Kimi-K3`。实跑版本为 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`。YAML 启用了 `trust_remote_code`。预热从随机参数开始，不需要发布模型的权重。按下方步骤准备数据并生成训练断点。

## 按入口准备数据

| 训练入口 | 文件 | 实跑数据 |
| --- | --- | --- |
| `scripts/train_lm.py` | `data/wiki/k3_text.bin` 和 `data/wiki/k3_text.idx` | WikiText-103 离线索引，连续取 4096 或 8192 个位置 |
| `scripts/train_vl.py` | `data/vlm/warmup.jsonl` | OBELICS 图文预热，512 条 4K 对话 |
| `scripts/train_vl.py` | `data/vlm/train_4k.jsonl` | 160 条 4K 对话，每行一张图片 |
| `scripts/train_vl.py` | `data/vlm/train_8k.jsonl` | 160 条 8K 对话，每行两张图片 |

**离线文本**使用 K3 分词器处理训练集 JSONL 的 `text` 字段，跳过空行，禁用特殊词元解析，每篇末尾追加 `[EOS]`（163585）。按原顺序每篇写入一个文档，在累计达到一千万个词元后停止。实跑索引共 96,828 篇、10,000,013 个词元。制作方法见[离线数据指南](../../../docs/guide/data/offline_preparation_guide.zh.md)。`dataset.data_path` 填写公共前缀，数据集已处理标签移位。文本训练通过 `model.freeze_config` 冻结视觉塔和投影层，这两个模块仍会构建。

**在线图文**使用 `messages` JSONL，每行一段对话，末轮为助手回答。图片路径相对于 JSONL 所在目录。下例只说明格式，实际文本需足够长。

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"0.png"},{"type":"text","text":"Document"}]},{"role":"assistant","content":"与图片配套的文档正文"}]}
```

将图片按 EXIF 方向转正并转换成 RGB。使用双三次插值等比缩放，居中补灰边至 448 × 448，保存为 PNG。每张展开为 256 个视觉位置。8K 在用户消息中连续放置两个图片块，再放文本块。使用 K3 处理器按完整对话编码，调整正文长度直到展开后恰好为目标长度。使用 `pretrain` 监督文本，屏蔽图像占位符。实跑的 4K、8K 行分别有 3839 和 7679 个监督位置。

本次取自同一份按 4K 排列的 OBELICS 样本。按从 0 开始的行号，预热取第 2500–3011 行，4K 取第 0–159 行，8K 取第 512–831 行并每两行合成一条。每行取词元切片 `[264:4096]` 中 ID 小于 163584 的部分作为正文，拼接后再解码。用户文本为 `Document`。预热 JSONL 包含 512 条对话，210 步共消费 420 条。正式图文每种长度包含 160 条，GBS 2 的连续基线各消费 102 条。基线与候选须使用完全相同的输入文件、图片、处理器和样本顺序。

[输入文件清单](verified/b6c5efc4/inputs.csv)中的图片摘要按 JSONL 内的顺序，先计算每张图片的 SHA-256，再将各摘要的 32 字节原值顺序拼接，计算整体 SHA-256。新数据可用于复测流程。复核已有数字时，先检查文件摘要和每步的样本摘要。长度相同无法保证内容相同。

### 准备 GBS 4 图文输入

仅 `cases/vlm-*/` 中使用 `./longdata/` 的配置需要此步骤。连续基线要读取 51 × 4 = 204 条对话。将 160 行 JSONL 按原序拼接两次，图片仍指向原文件。基线和恢复任务使用同一份拼接结果。以下命令在 `RUN_ROOT` 执行。

```bash
mkdir -p longdata
for length in 4k 8k; do
    src="data/vlm/train_${length}.jsonl"
    cat "$src" "$src" > "longdata/train_${length}.jsonl"
done
for image in data/vlm/*.png; do
    ln -s "$(realpath "$image")" longdata/
done
```

## 从预热跑到 EP2

下列命令以导出后的工作目录为当前目录。先为任务分配足够的空闲设备。一次运行一条训练命令。每次更新包含的微批次数为 `GBS / (DP × MBS)`。总进程数为 DP × TP × CP × PP，EP 复用现有进程。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HCCL_DETERMINISTIC=true PYTHONHASHSEED=99173 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

run_kimi_training() {
    local cards="$1" entry="$2" experiment="$3"
    HYPER_PARALLEL_MODEL_INTEGRATION_OUTPUT_DIR="$RUN_ROOT/build/$experiment" \
        python -m torch.distributed.run --standalone --nproc-per-node="$cards" \
        "$HP/scripts/$entry" "$RUN_ROOT/$experiment/config.yaml"
}

run_kimi_training 1 train_lm.py four-layer/llm-4k/warmup
run_kimi_training 1 train_lm.py four-layer/llm-4k/baseline
run_kimi_training 2 train_lm.py four-layer/llm-4k/ep2
```

1. 文本预热在第 150 步、图文预热在第 210 步保存断点。4K 和 8K 共用同一形状、同一模态的 4K 预热权重。六层和加宽组各自预热。
2. 正式基线只加载预热权重，重新创建双优化器并重新开始计步。第 26 步保存完整状态，保持进程运行到第 51 步。未开启 MTP 的基线在该步 Loss 为 6–8。MTP 组含辅助损失，单独使用同结构的预热与基线。
3. 续训时保留 `restore_optimizer`、`restore_train_state` 和 `restore_dataloader_state`，从同一断点恢复并对比第 27–51 步。若更改保存步号，同时调整所有候选的 `restore_from` 和总步数上限。
4. 其他场景按[配置表](verified/b6c5efc4/README.md)的卡数和来源启动。图文切换到 `train_vl.py`。8K 复用已经完成的同模态 4K 预热。四卡扩八卡时，先运行 `four-layer/llm-gbs4-4k/fsdp4`，再运行 `expand8`。显存对照从随机权重独立启动。

例如，验证 8K 图文的 MBS 变化时，在同一工作目录中依次执行以下命令。

```bash
run_kimi_training 1 train_vl.py four-layer/vlm-4k/warmup
run_kimi_training 1 train_vl.py four-layer/vlm-8k/baseline
run_kimi_training 1 train_vl.py four-layer/vlm-8k/mbs2
```

## 复现并行组合

先按上文定义 `run_kimi_training`。从[并行组合索引](verified/b6c5efc4/cases/README.md)查找卡数、GBS、输入和基线。已生成的同组预热和基线断点可以直接复用。

以下示例比较 8K 图文的 TP4 + SP 开关 LP。先生成普通 4K 图文预热权重和 8K 图文连续基线。

```bash
run_kimi_training 1 train_vl.py four-layer/vlm-4k/warmup
run_kimi_training 1 train_vl.py four-layer/vlm-8k/baseline
run_kimi_training 4 train_vl.py cases/vlm-8k/tp4-sp
run_kimi_training 4 train_vl.py cases/vlm-8k/tp4-sp-lp
```

以下示例复用普通图文预热，切换到 GBS 4。先准备上文的 `longdata/`，再分别运行四卡全分片和两副本两分片。

```bash
run_kimi_training 1 train_vl.py cases/vlm-8k/gbs4-base
run_kimi_training 4 train_vl.py cases/vlm-8k/fsdp4
run_kimi_training 4 train_vl.py cases/vlm-8k/hsdp2x2
```

MTP 引入额外的预测层。以 4K 文本为例，预热和基线均须开启 MTP。

```bash
run_kimi_training 1 train_lm.py cases/llm-4k/mtp-warm
run_kimi_training 1 train_lm.py cases/llm-4k/mtp-base
run_kimi_training 2 train_lm.py cases/llm-4k/mtp-sp-lp
```

## 核对结果

实跑记录器在训练入口外读取输入和每个 rank 的指标，按全局更新步对齐。上述命令使用原生训练日志，不会覆盖目录中已归档的 CSV。训练时用 `data/step_tokens`、`training/total_loss` 和 `training/grad_norm` 检查监督量、损失和裁剪前梯度范数。

- `steps.csv` 逐步保存 Loss、Grad Norm、学习率、非填充和监督位置数、耗时、显存及批次摘要。对照组另列参考值、绝对 Loss 差和 Norm 相对差百分数。
- `batch_sha256` 指按全局样本顺序汇总的输入摘要，覆盖词元、标签、有效位、监督掩码及适用的图像像素。对比前核对全局步号、学习率和输入摘要。
- 每一步要求 `abs(loss - ref_loss) < 0.01`，且 `100 × abs(grad_norm - ref_grad_norm) / ref_grad_norm ≤ 5`。任一指标超差，该步的 `exceed` 为 1。25 步均达标才算该组通过。
- 计时在更新前后同步设备，取同一步各 rank 最大耗时。显存取全组最差 rank 的分配峰值。基础配置的 25 步窗口去掉开头 5 步后计算 P50 和 P95。`cases/` 的性能窗口为第 32–49 步，另用第 50、51 步采集通信，精度仍对齐全部 25 步。单独列出 125 步窗口，避免重复计算短窗。
