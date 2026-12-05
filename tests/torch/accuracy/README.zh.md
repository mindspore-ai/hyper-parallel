# Llama3 并行场景精度测试

[English](README.md) | **简体中文**

本目录通过逐步比较训练 loss，对比 Llama3 风格示例的单设备基线与 TP+FSDP 训练结果。本地的 `model.py` 和 `parallelize.py` 副本让 torchrun worker 可以独立运行。

## 文件清单

| 文件 | 说明 |
|------|------|
| `model.py` | 精度测试 worker 使用的自包含小型 Llama3 模型。 |
| `parallelize.py` | TorchTitan 风格 TP+SP 配置。 |
| `_test_llama3_accuracy.py` | 单设备与 TP+FSDP 场景的 torchrun worker。 |
| `test_llama3_accuracy.py` | 启动 worker 用例的 pytest 入口。 |

## 精度对齐

每个用例训练 10 步，并对每一步的 loss 使用 `rtol=1e-3, atol=1e-3` 进行检查。分布式与单设备轨迹通过以下方式对齐：

1. 所有 rank 使用相同随机种子构建模型，再由 rank 0 广播参数和缓冲区，确保初始化一致。
2. 所有 worker 使用固定随机种子生成相同的 `(tokens, targets)` batch，再由 rank 0 广播给所有 rank。
3. 每个 rank 在自己的 `(B/dp, S)` batch 切片上计算 sum-reduction 交叉熵，并在 DP group 上求和，重建完整 batch 的单设备 sum-loss。
4. FSDP 梯度归约使用 `sum`，与 sum-loss 反向传播时汇总各 rank 部分梯度的语义一致。
5. 标量 loss 在 TP ranks 间复制，因此反向传播使用 `1.0 / tp_size` 作为梯度 seed，避免相同梯度被重复累计。

## 用例覆盖

| 用例 | 进程数 | Mesh | 说明 |
|------|--------|------|------|
| `test_single_card_baseline` | 1 | — | 可复现的单设备 loss 轨迹，供并行用例比较。 |
| `test_tp_fully_shard_matches_single_card` | 4 | `(dp=2, tp=2)` | 将 TP+FSDP 训练 loss 与单设备基线比较。 |

## 运行方式

从本目录运行。启动器使用相对 worker 文件名，因此 pytest 的工作目录需要与启动器目录一致：

```bash
cd tests/torch/accuracy

# 单设备基线（1 卡）
pytest -s test_llama3_accuracy.py::test_llama3_single_card_baseline

# TP + FSDP（4 卡）
pytest -s test_llama3_accuracy.py::test_llama3_tp_fully_shard_accuracy
```

并行精度检查逐步比较 loss，容差为 `rtol=1e-3, atol=1e-3`。
