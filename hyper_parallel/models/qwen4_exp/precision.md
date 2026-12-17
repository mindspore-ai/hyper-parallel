# Qwen4 Exp 真实图文训练精度验证

复用[100 步方案](precision/synthetic.md)的 36,580,176 参数配置、初始状态和四条独立训练路径。
固定每步 4 个样本，长度 128，先比较原生 Transformers 与 HyperParallel 单卡，再比较后者与
FSDP4，最后比较 FSDP4 与 FSDP4 + CP2 + EP2。使用直接训练循环，检查模型和优化器的数值一致性。
只计算图像条件下描述和 EOS 的交叉熵。视觉塔参与训练，MTP 和路由辅助损失关闭。

## 数据与更新

将 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 的照片按 COCO ID 与
[Karpathy 图文数据](https://cs.stanford.edu/people/karpathy/deepimagesent/)中的 COCO 描述配对。
保留能放进序列的完整描述。128 张照片、636 条描述，按种子 20261214 每轮重新打乱，取前 2,000 对，
共 106,165 个监督 token。训练集有重复，曲线只用于观察学习和数值误差，不能衡量泛化。

RGB 双三次缩放到 64 × 64，像素映射至 [-1, 1]。静态图复制两帧，按 2 × 2 合并块排列
16 个 16 × 16 patch。序列包括 BOS、视觉起始、4 个图像占位符、视觉结束、描述和 EOS，右侧补零。
为适配 4096 词表，每个 UTF-8 字节加一作为 token ID，前缀和 padding 的标签填 -100。
四组读取同一张量文件。逐步核对全局输入摘要、数据切分和 CP 副本。

每个数据副本的本地平均 loss 乘以「独立数据副本数 × 本地有效标签数 / 全局有效标签数」再反传。
对分离出的标量跨所有 rank 求平均得到全局 token 均值，CP 重复份数在分子分母中抵消。
BF16 计算，FP32 主权重和梯度规约，AdamW 沿用原方案。学习率全程固定为 1e-5，
无预热或衰减。每步记录更新前 loss、裁剪前全局梯度范数、学习率、
目标数、输出头主权重更新的 L2 范数。原始 100 步配方保持不变。

## 判定

每组 500 步必须完整、有限、顺序一致，权重起点、输入摘要、学习率和有效标签数逐步相同。
沿用原方案的严格阈值，整组最大绝对误差小于 0.01 或整组最大相对误差小于 1%。
相对误差分母为左侧参考 loss 的绝对值。记录最大误差、步号、首次越界及越界数。
不按步切换标准，不按平滑值验收。首尾 50 步均值仅用于观察趋势。

## 复现

从仓库根目录在已安装当前仓库的环境中执行。[预处理脚本](recipes/prepare_coco.py)
只在本地读取两个压缩包，不需要在线分词器。可将生成的 `coco.pt` 复制到离线运行目录。
本次预处理使用 PyTorch 2.15.0 和 Pillow 13.0.0。原始数据不随仓库分发。

```bash
A=hyper_parallel/models/qwen4_exp/recipes
V=$(mktemp -d)
curl -fLsS https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$V/coco128.zip"
curl -fLsS https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip -o "$V/caption_datasets.zip"
python "$A/prepare_coco.py" "$V" --steps 500
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python "$A/run_precision.py" prepare "$V/init.pt" "$V"
for case in hf hp fsdp hybrid; do
  case "$case" in
    hf|hp) count=1 ;;
    fsdp|hybrid) count=4 ;;
  esac
  python -m torch.distributed.run --standalone --nproc-per-node="$count" \
    "$A/run_precision.py" "$case" "$V/init.pt" "$V/formal" --coco "$V/coco.pt" --steps 500 || exit 1
done
python "$A/compare_precision.py" "$V/formal" --coco --steps 500
```

| 文件 | 本轮 SHA-256 |
| --- | --- |
| coco128.zip | `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e` |
| caption_datasets.zip | `4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817` |
| coco.pt | `a722700f67d1d230186efc9c6e11e6204702fea8deefec790ce01487df45b239` |
| init.pt | `bbea886260849f6c2cd69410cd13a860d0e30061dbabc3e859137ff6ab4fd4f4` |

本轮沿用 100 步实测的初始文件。跨版本重新序列化可能改变文件摘要，四组必须共用同一份文件。
离线逐批复核全部 500 个输入摘要互不重复。用相同缩放、均值和标准差的
`Qwen2VLImageProcessorPil` 对所有图像复算，网格和 patch 排列一致，像素最大绝对差为 0。

## 2026-12-14 原始方案实机结果

**三组均通过。** 四条曲线各完成 500 次独立更新，1,500 个配对点均同时满足两项严格阈值。
[逐步数据](precision/coco_steps.csv)中的 `_rel` 为比值，表中换算为百分数。
每组两项最大误差均出现在同一步。

| 对照 | 最大绝对误差 | 最大相对误差 | 峰值步 | 绝对 / 相对越界步数 |
| --- | ---: | ---: | ---: | ---: |
| Transformers 单卡 → HP 单卡 | 0.00586414 | 0.071572% | 22 | 0 / 0 |
| HP 单卡 → FSDP4 | 0.00427628 | 0.055205% | 75 | 0 / 0 |
| FSDP4 → FSDP4 + CP2 + EP2 | 0.00420856 | 0.052088% | 46 | 0 / 0 |

| 训练路径 | 第 1 步 loss | 第 500 步 loss | 前 50 步均值 | 末 50 步均值 |
| --- | ---: | ---: | ---: | ---: |
| Transformers 单卡 | 8.344196 | 6.267800 | 8.162721 | 6.316001 |
| HP 单卡 | 8.344943 | 6.267923 | 8.162717 | 6.316154 |
| FSDP4 | 8.345861 | 6.267991 | 8.163073 | 6.315685 |
| FSDP4 + CP2 + EP2 | 8.346348 | 6.267606 | 8.162983 | 6.315520 |

在相同的 1e-5 学习率下，真实描述中有重复的字节序列和可预测的语言结构，四组首尾窗口均值
均下降约 22.6%。此前的独立均匀随机 token 缺少这种信号。此处每个 token 对应一个字节或 EOS，
不能将 loss 数值与原版大词表模型直接比较，也没有单独测量图片对预测的贡献。

### 实机与复核

- 四组均使用 t131 的 Ascend 910B3。单卡分别使用 4、7 号卡，两组分布式训练依次使用 0 至 3 号卡。
  运行环境为 Python 3.11、PyTorch 2.9.0、torch_npu 2.9.0、CANN 8.5.0 和 Transformers 5.24.1。
- 每组精确回读 250 个持久状态张量，进程组均正常退出。500 个全局批次摘要与本地离线复算一致。
  逐条校对原日志中的 2,000 个步号、loss、梯度范数和学习率，用十进制复算峰值、步号及越界计数，
  与[比较脚本](recipes/compare_precision.py)一致。
- 每步均检查 AdamW 各参数组学习率。输出头 FP32 主权重每步均有更新，更新范数范围为
  0.00773 至 0.01042。三组裁剪前梯度范数的最大绝对差依次为 0.03518（第 34 步）、
  0.04382（第 48 步）和 0.12067（第 36 步）。按 loss 标准判定，梯度仅作诊断。
- 此前预热至 3e-4 的探索中，单卡对照分别在第 73、84 步首次越过绝对和相对阈值。
  中止高学习率对照，四组从同一起点重跑，未混用两轮数据。未完成高学习率偏差归因。
  本结果只覆盖裁剪模型的直接训练循环，不覆盖完整 Trainer、全量权重、断点恢复或仓库完整精度矩阵。
