# 独立 Loss/PPL 评估

[English](evaluation.md) | **简体中文**

使用场景、架构、接口契约及完整示例见 [独立评估设计](../../design/eval_design.zh.md)。

`examples/training_demo/run_text.py` 使用 `run_mode: eval` 执行本功能。默认仍为 `train`。

支持单卡、DP 和 dense FSDP/HSDP，无需构建 optimizer 或 scheduler。
当前拒绝 TP/CP/EP/PP/SP、训练编译、activation checkpoint、activation swap、HyperOffload 和 worker recovery。

## 启动

修改 [配置示例](../../../examples/training_demo/qwen3/eval.yaml) 中的路径后执行：

```bash
torchrun --nproc_per_node=2 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml
```

长度统一放在 `dataset.data_config.max_seq_len`，由 Trainer 传给 transform、loader 和 collator；
使用 `evaluation.dataset` 覆盖时也必须提供。不要在 `data_transform` 重复配置长度。
`dataloader.num_workers`、`pin_memory`、`prefetch_factor`、`drop_last`、`save_by_idx` 是内部选项，
YAML 和 dotted overrides 不接受这些字段。评估内部设置有限遍历、保留尾部，无需用户配置。

设置 `checkpoint.restore_from` 指定 DCP checkpoint；使用 `LATEST` 时同时配置 `checkpoint.checkpoint_dir`。
缺失 checkpoint 会报错。未指定恢复时使用模型构建入口加载的权重。Ascend 使用 `hccl`，NVIDIA 使用 `nccl`。

## Python 对象接口

已有模型和 DataLoader 时，无需创建 Trainer 或加载 YAML：

```python
from hyper_parallel.components.losses import ModelOutputLoss
from hyper_parallel.evaluation import evaluate

report = evaluate(model=model, dataloader=eval_loader, loss_fn=ModelOutputLoss(), max_batches=20)
print(report.to_dict())
```

完整 CPU 示例：[evaluate_objects.py](../../../examples/evaluation/evaluate_objects.py)。
DataLoader 每批返回模型参数字典，包含未移位 `labels`；padding 标签为 `-100`。
模型返回标准 `output.loss` 时可用 `ModelOutputLoss`；自定义 loss 需遵守 `model_output/labels`
调用签名，并声明 `loss_normalization`。模型应支持 `use_cache=False`。
特殊 batch/预移位标签通过 `EvaluationBatch` 显式传入，详见 [接口设计](../../design/eval_design.zh.md)。

`evaluate()` 默认计算 Loss/PPL，负责无梯度执行与模型状态恢复；不加载模型、不创建 optimizer，
也不初始化或销毁进程组。模型放置和数据分片由调用方负责；多进程须传入显式 `ReductionContext`，
空 lane 须提供 `has_samples=False` 的占位 batch。`max_samples` 由调用方在数据集上实现。

已有 `TextTrainer` 可继续调用 `trainer.evaluate()`；其内部复用同一个对象接口。
配置式 CLI 保持不变，`run()` 写日志并返回 None，`evaluate()` 返回 `EvaluationReport`。
训练内周期评估回调仍是占位入口，本次对象接口没有接通该回调。

## Evaluation

### Loss 评估与生成式评估

`evaluation.mode` 默认是 `loss`。它把已有文本交给模型，在因果注意力约束下计算真实标签的
负对数似然（NLL），然后汇总 loss 和 PPL。模型处于 `eval()` 状态，关闭梯度，直接执行
`model.forward(..., use_cache=False)`；它不通过 `infer.generate` 逐 token 生成答案。

`mode: generation` 是预留配置，当前运行入口会抛出 `NotImplementedError`。
生成式评估需要先根据 prompt 生成答案，再与参考答案或判分规则比较。未来实现时应复用
predict 使用的 `infer.generate`，再增加判分和汇总逻辑，而不是维护另一套生成循环。

独立 loss 评估用于比较不同 checkpoint，例如分别加载训练第 1000、2000、3000 步保存的权重，
在同一份验证数据上计算 loss/PPL。比较时应固定数据范围、tokenizer、模板、截断与监督 mask、
统计口径和数值精度；设有 `max_batches` 时还应固定组批配置和 DP 拓扑，避免实际评估样本发生变化。
更低的 loss/PPL 表示在这份数据上预测真实 token 的能力更好，不代表所有下游任务表现都更好。
训练日志中的 loss 可能来自不同数据批次、混入辅助目标或使用不同归约口径，不能直接当作这项独立评分。

### 数据范围

`evaluation.dataset`、`evaluation.dataloader` 可以覆盖顶层数据配置。
`evaluation.split` 可选 `valid`、`test`、`dataset`，最后一种用于单个未切分 Dataset。
任务不会隐式选择训练集。

- `max_samples` 在选定 Dataset 的全局索引范围上生效，然后才做 DP 分片。
- Online Mapping 将请求上限截断到自然切分大小；`max_samples: null` 遍历整个自然切分，不读取训练迭代计划。多个加权来源采用无放回采样，权重决定顺序，某个来源耗尽后继续从剩余来源取样；固定 seed 时，改变上限仍保留相同前缀。
- Iterable 来源需要 `max_samples`；其有限前缀会物化后分片。
- Indexed 构建器需要明确样本计划，使用 `max_samples` 或构建器自己的显式 split sizes。
- `max_batches` 限制前向轮数。动态 token batching 的每轮样本数由 token budget 决定。
- 不丢弃不足整批的尾部，不通过重复有效样本补齐 DP。耗尽数据的 lane 使用零权重前向保持 FSDP 轮次一致。

例如：

```yaml
evaluation:
  mode: loss
  split: valid
  batch_size: 2
  max_samples: 1000
  max_batches: 20
  metrics:
    - _target_: hyper_parallel.evaluation.metrics.LossMetric
    - _target_: hyper_parallel.evaluation.metrics.PerplexityMetric
```

这会先选取最多 1000 条原始记录，再分给各 DP lane，每个 lane 最多执行 20 轮前向。
数据耗尽或达到轮数上限时结束；两个上限均为 `null` 时遍历选定的有限数据集。
`num_samples` 统计含有效监督的模型样本；packing 不会把多个样本算成一个 tensor row。
原始记录被 transform 切成多个窗口时，每个窗口分别计数，所以它不一定等于原始记录数。

### 动态组批与 padding

当前示例使用 [`TokenBatchLoader`](../../../hyper_parallel/data/batching/build_dataloader.py)。
`evaluation.batch_size` 表示每个 DP lane 每次前向最多包含多少个独立 packed rows，
`dataset.data_config.max_seq_len` 限制每行输入 token 数。一个 packed row 可以拼接多个完整模型样本：

```text
每轮行数 ≤ evaluation.batch_size
每行 token 数 ≤ dataset.data_config.max_seq_len
默认 padding 后的形状：[实际行数, max_seq_len]
```

例如 `batch_size: 2`、`max_seq_len: 1024`，可以容纳两条 1024-token 样本，也可以每行拼两条
512-token 样本，共四条。这里计算输入 token；loss 分母另行计算有效监督 token。
当前不提供单独的 dataloader `token_budget` 配置。

loader 按顺序扫描候选，能放入当前行就选中，放不下则保留并继续检查后面的候选；再为下一行做同样的选择。
候选长度为 `600、300、700、200`、行上限为 1024 时，第一行选 `600+300=900`，第二行选 `700+200=900`。
它不按长度排序、不要求恰好填满，也不为填空切开模型样本。原始长文本由前面的 transform 切成窗口；
进入候选缓冲区后仍超过行上限的模型样本会跳过，不会作为超预算的单独一轮执行。

`min_buffered_samples` 是候选池的最低样本数量，不是每轮样本数；通常还需累计输入 token 达到
`batch_size × max_seq_len` 才开始组批。源耗尽时排空剩余候选，Eval 内部固定 `repeat=False` 和
`drop_last=False`，因此不重复源数据，并保留不足 `batch_size` 行的最后一批。

`TextPackingCollator` 把这些行补齐成 `[B, T]`，`cu_seq_lens` 保存展平坐标下的真实样本和 padding 边界。
默认 `dataloader.collate_fn.pad_to_length: true` 将每行补到 `max_seq_len`；设为 `false` 才改成
按本批最长行做对齐。该选项是布尔值，不是指定长度的整数。padding 标签为 `IGNORE_INDEX`，不计入 loss/PPL
分母或真实样本数。每轮可以包含不同数量的模型样本，所以 `max_batches` 不能换算成固定样本数。

### 指标与统计口径

当前内置 `LossMetric` 和 `PerplexityMetric`，默认输出名分别为 `loss`、`perplexity`。
两者可在同一次 eval 中配置，报告还包括样本数、有效 token 数、前向轮数、耗时和状态。

```text
loss = 所有有效 token 的 loss 总和 / 有效 token 总数
PPL = exp(全局平均 NLL)
```

例如两轮分别有 10、90 个有效 token，平均 loss 分别为 2、1，整体 loss 是
`(10 × 2 + 90 × 1) / 100 = 1.1`，不是 batch 均值的平均值 `1.5`。

统计先累计分子、分母，最后归约；不平均 batch 均值或 rank 均值。
内置 loss/PPL 与样本数共用一次数值归约，归约前交换统计 schema 与错误状态。
`compute()` 可以重复读取，不重新归约。CPU/CUDA 使用 FP64 累加；NPU 使用带补偿的 FP32 累加，
避免 torch_npu 的 FP64 转换回退导致精度丢失。样本数在设备上保持整数计数，通信使用 FP32 高低位对，兼容 HCCL，
归约后在 CPU FP64 中合并。该方式保持常量统计内存，不逐 batch 同步到主机。
补偿用于减小本地累加误差；集合通信仍对每个通道执行 FP32 求和，不保证精确的 FP64 运算。

loss 模块必须声明 `loss_normalization`：`token_mean`、`sum` 或 `global_mean`。
已归约的 `global_mean` 不会再次累加。`LossStatistics.is_lm_nll` 是布尔标记：仅当统计量为纯语言模型 NLL 时
设为 `True`，PPL 才允许对其取指数。普通目标函数或混入辅助损失的值保持 `False`，仍可作为 loss 输出。
loss 模块可通过 `statistic_is_lm_nll`（映射或按 loss key 取值的可调用对象）声明这一含义。
chunked causal-LM loss 返回单个局部 token 均值；当模型以非零系数把 router aux 项折入其中时，
它将 `foundation` 声明为 `False`，PPL 会被明确拒绝。
aux 系数缺省或为零时保留纯 NLL，可以正常计算 PPL。
全 mask 的 batch 贡献零权重，不会把空交叉熵的 NaN 传播到最终报告。

### 自定义指标

`evaluation.metrics` 接受可导入的
[`Metric`](../../../hyper_parallel/evaluation/metrics/base.py) 类路径，例如
`_target_: my_project.metrics.CustomMetric`。
它的生命周期是：

```text
reset() → update(statistics)（每轮）→ synchronize(context, device) → compute()
```

`update()` 接收的是具名 `LossStatistics`，包含分子、分母和 `is_lm_nll`，不包含 logits、标签或生成文本。
`compute()` 返回 `{"指标名": 数值}`，只读取结果，不应再次执行分布式通信。各指标的输出名必须不同。

如果新指标只需对已有 loss 结果做换算，可以继承 `LossMetric` 并仅覆盖 `compute()`；例如纯 NLL
除以 `ln(2)` 得到 bits per token，计算前仍需检查该统计的 `is_lm_nll`。原样继承 `update` 和
`synchronize` 时可共用内置归约，覆盖任一方法则执行该子类自己的累计和同步流程。
更一般的指标可直接实现 `Metric` 的四个生命周期方法。如果只需原始共享统计，还可显式让
`supports_shared_reduction` 返回 `True`，并实现 `set_reduced_statistics`。

Accuracy、F1、BLEU、ROUGE 当前没有内置，也不能仅添加一个指标配置就获得这些数据。
例如 token accuracy 需要单步前向额外产出预测正确数和有效 token 数；生成文本指标还需要生成与判分流程。
底层 `Evaluator` 可以接收自定义 step，但 `TextTrainer.evaluate()` 当前固定装配 `LossEvalStep`，
没有配置自定义 step 的 YAML 入口。这类扩展需要同时实现单步数据产出和对应的 Trainer 侧接入。

## 分层

`evaluation/` 不导入 Trainer。Trainer 将已有数据包装为 `TrainerEvaluationData`，再把模型、数据和 loss
传入公共 `evaluate()`。默认 `LossEvalStep` 位于评估包，只依赖显式对象；`Evaluator` 每轮调用 step
并汇总统计量。普通 Python 对象入口和 YAML/CLI 共用这条执行路径。
当前 loss 评估直接执行前向，不经过 `infer.generate`。
Trainer 使用明确的 train/eval 构建分支；评估复用已有组件，跳过训练专用状态。

## 验证入口

```bash
pytest -q tests/ut/evaluation
pytest -q tests/torch/evaluation/test_eval_e2e.py
```

系统测试使用真实两层随机初始化 FP32 小模型和合成数据；不能据此推导全尺寸模型、BF16、
量化或替换算子组合的正确性。系统测试需要匹配的真实设备与后端，CPU 测试不能替代 NPU 验收。
