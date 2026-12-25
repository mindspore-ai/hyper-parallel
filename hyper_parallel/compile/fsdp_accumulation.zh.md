# FSDP 联合图的微批梯度累计

[English](fsdp_accumulation.md)

使用 [DeepSeek V4.1 配置](examples/dsv41_graph/train_demo_graph_muon.yaml)，
保持 PP=1、CP=1、联合 FX 后端、TP=2 和四个数据并行 rank。每微批一行时，
全局批量为 4 或 8 分别对应每次更新一个或两个微批。沿用 Trainer 的 token 归一化与优化器更新流程。

| `fsdp_config` | 默认值 `true` | 显式设为 `false` |
| --- | --- | --- |
| `requires_grad_sync` | 逐微批规约，将舍入后的梯度分片加到优化器存储。HSDP 副本同步沿用 Trainer 调度。 | 在规约精度下累计本地完整梯度，末批统一缩放、补齐和规约。 |
| `reshard_after_backward` | 遵循前向重分片配置，下一微批重新收集。 | 在整个窗口的前向、反向与后续重放中保留收集后的计算权重，覆盖前向重分片选项。 |

两个开关可独立使用。要尽量减少 FSDP 通信，将以下字段合入现有配置，保留分片度。

```yaml
fsdp_config:
  requires_grad_sync: false
  reshard_after_backward: false
  mix_precision:
    reduce_dtype: float32
```

按选项为完整梯度、完整参数或两者预留设备内存。延迟规约会改变舍入顺序，可能影响训练结果。
BF16 参数默认在每次同步后先舍入到 BF16 再相加。启用 `optimizer.fp32_main_params` 后，
每个 `main_grad` 沿用对应参数的规约精度，包括 `fsdp_config.mix_precision.custom_params` 指定的 BF16。
未使用参数保持无梯度。联合图只返回损失与命名指标。可选策略限非流水线 FSDP FX，
PP、Inductor 与 ACLGraph 保留原默认路径，显式选择这些策略会报错。

Trainer 自动传递窗口。直接调用时，各 rank 在每次 `forward_backward` 前按从零开始的顺序
调用 `compiler.set_microbatch(i, count)`。无调度时每次调用视为单微批。
窗口内保持参数不变，末批后才更新并清零。索引零丢弃未完成的内部状态，中止一步后还需单独清空优化器梯度。
重放时保持输入树、设备、类型和静态布局一致，动态维须满足原追踪约束。
各参数的使用状态须在所有重放和对应规约组的所有 rank 上一致。

## 复现

在可编辑安装的当前仓库根目录执行。CPU 用例使用两个 Gloo 进程，无外部数据依赖。
20 个组合中有 4 个通过自定义反向的视图填充梯度，检查直接写回和延迟累计都在相关写入完成后读取梯度，
并检查规约顺序。用独立参考值核对共享、冻结和未使用参数、BF16 权重的 FP32 主梯度以及连续两步的 SGD 动量。

八卡用例需要 Ascend、HCCL 和 V4.1 运行环境。累计用例生成 packed 数据，
分别启动 eager 与图训练，对照至第二次更新。从捕图后首次执行开始，按进程组、形状和精度核对
通信启动及等待顺序，并将两个窗口的通信次数与相同微批数下的默认策略逐一比较。计时包含诊断开销。
```bash
python -m pytest -q tests/ut/compile/test_compiler.py tests/ut/compile/test_fsdp_pass.py tests/ut/trainer/test_fsdp_gradient_sync.py
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/torch/compile/_test_fsdp_gradient_accumulation.py
python -m pytest -q tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_graph_training
python -m pytest -q tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_fsdp_gradient_accumulation
```

本地 CPU 单测通过。版本 `b202b9fdf1059034e855cbe048b250cc7a775a02` 的两个 Gloo rank 均通过原有 16 个组合。
扩展后的 20 个组合仍需双进程复验。八卡 NPU 训练、峰值内存和性能验收仍为 **BLOCKED**，
CPU 结果无法证明 NPU 精度或吞吐量。
