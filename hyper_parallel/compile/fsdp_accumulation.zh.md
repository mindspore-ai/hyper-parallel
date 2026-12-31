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
45 个组合中，16 个覆盖基础训练矩阵，4 个通过自定义反向的视图填充梯度，检查直接写回和延迟累计都在相关写入完成后读取梯度，
并检查规约顺序。用独立参考值核对共享、冻结和未使用参数、BF16 权重的 FP32 主梯度以及连续两步的 SGD 动量。

其中 8 个组合让唯一根损失 `sum(w²)/2` 的反向直接返回保存的权重或前向视图。
前向重分片时，反向从重新聚合的权重读取，每个参数只累计一次，最终规约使用累计结果。
两个窗口均检查 M=1、2 时的保留和重分片、梯度清零与缓存释放。
另有两个组合分别检查显式 `_unsafe_view` 和它作为 `ones_like(w).add_(view)` 只读输入的情形。
两个组合分别用 `view.add_(1.0)` 和 `torch._foreach_add_([view], 1.0)` 通过聚合权重的兄弟视图 `_unsafe_view` 原地加 1。
3 个组合在 `_unsafe_view` 后分别调用 `unsafe_split`、`unsafe_split_with_sizes` 或 `lift`，检查反向读取重新聚合的存储。
另六个组合检查存储生命周期。原地 `temp.set_(w)` 只绑定一次，源存储在反向读取时仍有效。
函数式 `aten.set.source_Tensor` 共享源存储，反向从重新聚合的权重重建。
计算损失后保存的切片在释放前创建，反向同样从重新聚合的权重重建。
其中两个组合按相反顺序注册独立分片参数。函数式 `set(a, w)` 在绑定到 `w` 前还会读取 `a`。
所有保存的视图重建完成后再安排前向存储释放，确保该读取使用仍有效的前向聚合结果或新的反向聚合结果。
在无梯度模式下绑定临时张量后，损失 `a.sum() + (temp * w).sum()` 两步分别为 6 和 4.125。
`a` 的每个元素在两窗口的梯度均为 2，SGD 更新后依次为 0.75 和 0.5。
第三个双参数组合在反向直接返回保存的绑定结果，前向在根损失之后计算 `aux = a[:].square().sum()`。
聚合存储保留到前反向所有读取完成。两步损失为 5 和 3.5625，指标为 4 和 2.25。
独立通信可重叠，每次等待必须匹配对应的发起操作，并在调度图中先于结果消费。
4 个组合分别在 M=1、2 时将权重视图作为损失或命名指标返回。

双卡 HCCL 共运行 18 个组合，固定延迟同步、前后向均配置重分片。
保存权重和 13 个视图组合使用 M=2，另 4 个输出视图组合保留各自的微批数。初值为全 1，SGD 学习率为 0.125，
保存权重和视图的两步梯度分片依次应为 2 和 1.5，更新后的权重分片应为 0.75 和 0.5625。
损失计算后保存切片的用例两步损失为 1 和 0.5625。临时张量通过 `set_` 或函数式 `set` 绑定权重时，只有权重操作数贡献梯度，两步损失为 2 和 1.125。
只读输入用例每微批仅对临时张量写入一次，两步梯度分片应为 6 和 3，权重分片应为 0.25 和 −0.125。
兄弟视图用例每微批仅在前向聚合并等待一次，写入一次，反向读取写后的原存储。
两窗口的微批损失应为 4 和 2.25，梯度分片为 4 和 3，更新后的权重分片为 0.5 和 0.125。

V4.1 文本训练默认使用 8 张 Ascend 卡和 HCCL。仅这两个文本入口可用
`NPROC_PER_NODE=4` 运行四卡规模，TP2/SP、EP2 及微批数保持不变。
DP 和 EDP 分片度从 4 变为 2，全局批量从 4×M 变为 2×M。
累计用例生成 packed 数据，
分别启动 eager 与图训练，对照至第二次更新。从捕图后首次执行开始，按进程组、形状和精度核对
通信启动及等待顺序，并将两个窗口的通信次数与相同微批数下的默认策略逐一比较。计时包含诊断开销。
```bash
python -m pytest -q tests/ut/compile/test_compiler.py tests/ut/compile/test_fsdp_pass.py tests/ut/trainer/test_fsdp_gradient_sync.py
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/torch/compile/_test_fsdp_gradient_accumulation.py
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_fsdp_saved_weight_training
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_graph_training
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_fsdp_gradient_accumulation
```
