# Llama3 风格示例（Torch：TP、FSDP2 与 PP）

[English](README.md) | **简体中文**

本目录提供 HyperParallel Torch 后端上的小型 Llama3 风格训练示例，涵盖张量并行（TP）、序列并行（SP）、全分片数据并行（`fully_shard`）和流水线并行（PP）。

## 文件

| 文件 | 说明 |
|------|------|
| `model.py` | 小型 Llama3 模型和注意力实现。 |
| `parallelize.py` | 使用 Colwise/Rowwise 并行样式和序列分片的 `parallelize_llama3()` TP+SP 方案。 |
| `tensor_parallel_example.py` | 在一维 mesh 上运行的纯 TP 训练示例。 |
| `fsdp_tp_example.py` | 在 `(dp, tp)` mesh 上组合 TP 和 `fully_shard`。 |
| `pipeline.py` | 流水线 stage 构建和 batch 拆分辅助函数。 |
| `pp_example.py` | 使用 `Schedule1F1B` 的纯 PP 训练示例。 |
| `pp_tp_example.py` | 在每个 PP stage 内应用 TP+SP。 |
| `demo_utils.py` | 分布式初始化和训练循环辅助函数；示例默认运行 10 步。 |

## 环境

请遵循 [`examples/README.md`](../../README.md) 中的 PyTorch、CANN 和 HyperParallel 要求。确保当前检出版本已安装或可导入，并且环境中有 `torch`；在 Ascend 上还需有 `torch_npu`。

```bash
python -c "import hyper_parallel, torch; print(hyper_parallel.__file__, torch.__version__)"
```

## 仅 TP

进程数必须等于 TP 宽度。默认使用 2 个 rank，可在仓库根目录运行：

```bash
torchrun --nnodes=1 --nproc_per_node=2 examples/torch/llama3/tensor_parallel_example.py
```

## TP + FSDP（`fully_shard`）

总 rank 数为 `world_size`。设 TP 宽度为 `TP`（`LLAMA3_TP_SIZE`，默认 `2`），则 DP/FSDP 宽度为 `world_size / TP`，所以 `world_size` 必须能被 `TP` 整除。默认 4 rank 示例使用 TP=2、DP=2：

```bash
torchrun --nnodes=1 --nproc_per_node=4 examples/torch/llama3/fsdp_tp_example.py
```

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `LLAMA3_TP_SIZE` | 张量并行宽度 | `2` |
| `LLAMA3_DEVICE_TYPE` | 设备类型：`npu` 或 `cuda` | `npu` |

## 流水线并行（PP）

`pp_example.py` 在一维 PP mesh 上使用 `Schedule1F1B`。rank 0 持有 token embedding，最后一个 rank 持有最终归一化和输出层。`world_size` 必须等于 `LLAMA3_PP_SIZE`（默认 `2`）：

```bash
torchrun --nnodes=1 --nproc_per_node=2 examples/torch/llama3/pp_example.py
```

模型层数必须不少于 PP stage 数（`n_layers >= pp_size`）。batch size 必须能被 micro-batch 数整除；示例使用 batch size 8 和 4 个 micro-batch。

## PP + TP

`pp_tp_example.py` 在 `(pp, tp)` mesh 上的每个 PP stage 内应用 TP+SP 方案。`world_size` 必须等于 `LLAMA3_PP_SIZE * LLAMA3_TP_SIZE`（默认 `2 * 2 = 4`）：

```bash
torchrun --nnodes=1 --nproc_per_node=4 examples/torch/llama3/pp_tp_example.py
```

模型层数必须不少于 PP stage 数；`n_heads` 和 `n_kv_heads` 都必须能被 TP 整除，序列长度也必须能被 TP 整除。

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `LLAMA3_PP_SIZE` | 流水线并行宽度 | `2` |
| `LLAMA3_TP_SIZE` | 张量并行宽度 | `2` |
| `LLAMA3_DEVICE_TYPE` | 设备类型：`npu` 或 `cuda` | `npu` |
| `LLAMA3_NUM_STEPS` | 训练步数 | `10` |

## 约束与说明

- TP+SP 沿序列维度 1 分片激活，因此序列长度必须能被 TP 整除。
- 两种注意力头数 `n_heads` 和 `n_kv_heads` 都必须能被 TP 整除。
- `parallelize_llama3` 当前支持 `enable_sequence_parallel=True`；尚未实现 `False` 模式。
- 训练循环中仅在 `loss.backward()` 和 `optimizer.step()` 时使用 `SkipDTensorDispatch`，不要包裹整个前向过程。
- `fsdp_tp_example.py` 将 DTensor reduction 操作设为 sum。各 rank 使用相同随机 batch 冒烟验证组合栈；这不是严格的单卡数值基准。
- 示例使用教学用小型 `Llama3DemoConfig`；数值和性能表现以本仓库实现为准。

所有示例默认运行 10 步训练，可通过 `LLAMA3_NUM_STEPS` 修改步数。
