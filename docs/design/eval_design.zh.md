# HyperParallel 文本评估设计

[English](eval_design.md) | **简体中文**

本文说明 Eval 的使用方式、模块职责、统计口径和当前支持范围。Eval 接收固定权重的模型和带标签的数据，
计算 token 加权的 Loss 与 Perplexity（PPL），返回一份评估报告。评估只执行前向，不更新模型权重。

功能对应 [Eval PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692)。
操作说明见[中文指南](../guide/trainer/evaluation.zh.md)和[英文指南](../guide/trainer/evaluation.md)。
文本生成是独立功能，见 [Predict 设计](https://github.com/wang-hua-2019/hyper-parallel/blob/feat/offline-predict-p1/docs/design/predict_design.md)。

## 1. 使用场景与范围

Eval 用于回答“这份模型权重在这份有标签的数据上，预测真实 token 的损失是多少”。典型场景包括：

- 比较不同训练阶段保存的 checkpoint：每次加载一份权重，使用相同的验证数据和预处理方式评估。
- 检查模型加载、数据处理或 loss 实现：限定少量数据，快速完成一次前向和指标计算。
- 训练之外执行完整验证：遍历有限的 valid 或 test 数据集，得到该数据范围的 Loss/PPL。

例如，比较 step 1000 和 step 2000 时，应固定数据、分词、模板、监督 mask 和计算精度。
Loss/PPL 越低，表示模型越能预测这份数据中的真实 token；它不直接代表生成答案的准确率。
训练日志中的 loss 来自持续变化的权重和 batch，不能直接替代固定权重在固定验证集上的评估。

### 1.1 三种接入方式

| 已有条件 | 使用入口 | 输入 | 返回或输出 |
| --- | --- | --- | --- |
| Python 程序已经有模型和 DataLoader | `hyper_parallel.evaluation.evaluate()` | `model`、`dataloader`、`loss_fn`，可选指标和轮数上限 | `EvaluationReport` |
| 希望通过配置加载模型、数据和 checkpoint | `examples/training_demo/run_text.py` | `run_mode: eval` 的 YAML 和命令行覆盖参数 | 日志中的评估报告 |
| 已有 `TextTrainer` 及其评估数据流水线 | `trainer.evaluate()` | 使用已有对象和 `config.evaluation` | `EvaluationReport` |

三种方式使用同一套评估逻辑。普通 Python 程序直接传对象；YAML/CLI 通过 `TextTrainer` 完成对象构建；
已有 Trainer 复用自己的模型、loss 和数据适配器。Python 调用方无需为了评估而创建 Trainer。

如果应用已经能生成每轮统计量，还可以直接使用底层 `Evaluator(step=...)`，见第 8 节。
这是扩展接口，不是普通模型评估的必经步骤。

### 1.2 当前支持边界

| 能力 | 当前范围 |
| --- | --- |
| 评估任务 | 因果语言模型的 teacher forcing：输入真实历史 token，计算后续真实 token 的损失 |
| 内置指标 | token 加权 Loss；纯语言模型负对数似然（NLL）对应的 PPL |
| 数据 | 带标签的普通 batch；通过 `EvaluationBatch` 接入预处理或 packed batch |
| 执行 | eager 前向、`torch.no_grad()`、`use_cache=False` |
| 并行 | 单设备、DP、dense FSDP/HSDP 的数据贡献与归约模型；实际硬件验证范围见第 9 节 |
| 配置恢复 | HF 模型构建入口加载权重，或从训练 DCP checkpoint 仅恢复模型 |

`evaluation.mode: generation` 尚未实现，配置入口会明确报错。生成式评估还需要生成文本、参考答案和判分逻辑；
Accuracy、F1、BLEU、ROUGE 也不是当前内置指标。

独立评估的配置入口拒绝 TP/CP/EP/PP/SP、训练图编译、激活重计算/交换、HyperOffload、worker recovery
及 dataloader load balance。普通对象接口不检查所有外部模型包装器；调用方应提供上述支持范围内的模型和数据。
四卡 HSDP、完整规模模型、BF16、量化及任意替换算子组合尚未完成本功能的系统验收。

## 2. 架构与模块职责

对象构建与评估执行分开。数据进入公共 `evaluate()` 后，无论来自 CLI 还是 Python，后续调用路径相同：

```mermaid
flowchart TD
    CLI["YAML / run_text.py"] --> Build["TextTrainer 按配置构建<br/>环境、模型、loss、数据；按需恢复权重"]
    Build --> Trainer["TextTrainer.evaluate()"]
    Existing["已有 TextTrainer"] --> Trainer
    Trainer --> Adapter["TrainerEvaluationData<br/>适配 get_batch 和 packing 元数据"]
    Python["Python 调用方<br/>已有 model / DataLoader / loss_fn"] --> API
    Adapter --> API
    Custom["调用方自定义 step"] --> Loop
    subgraph Evaluation["hyper_parallel/evaluation/"]
        API["evaluate()<br/>管理模型评估状态，装配 step 和指标"] --> Loop["Evaluator<br/>执行循环，累计与归约，生成报告"]
        Loop -->|"step(round_index)"| Step["LossEvalStep<br/>取 batch、前向、计算可累加统计量"]
        Step -->|"EvalStepResult"| Loop
        Loop --> Report["EvaluationReport"]
    end
```

| 模块 | 负责什么 |
| --- | --- |
| [`evaluation/api.py`](../../hyper_parallel/evaluation/api.py) | 提供对象接口；切换评估状态，结束或异常时恢复模型及子模块原来的 training 标志 |
| [`evaluation/loss_step.py`](../../hyper_parallel/evaluation/loss_step.py) | 执行一轮 loss 前向，将结果转换为各项统计的分子、分母和样本数 |
| [`evaluation/evaluator.py`](../../hyper_parallel/evaluation/evaluator.py) | 控制循环和轮数上限，驱动指标累计、归约与计算，返回报告 |
| [`evaluation/types.py`](../../hyper_parallel/evaluation/types.py) | 定义输入 batch、每轮统计和分布式归约上下文 |
| [`evaluation/metrics/`](../../hyper_parallel/evaluation/metrics) 与 [`aggregation.py`](../../hyper_parallel/evaluation/aggregation.py) | 定义指标协议、Loss/PPL 计算，以及统计累计和跨进程求和 |
| [`trainer/text_trainer.py`](../../hyper_parallel/trainer/text_trainer.py) | 根据配置构建或复用对象，然后调用公共 `evaluate()` |
| [`trainer/runtime/eval_data.py`](../../hyper_parallel/trainer/runtime/eval_data.py) | 规划有限评估数据范围、DP 分片和 batch |
| [`trainer/runtime/eval_step.py`](../../hyper_parallel/trainer/runtime/eval_step.py) | 提供 `TrainerEvaluationData`，把 Trainer 的 `get_batch` 输出转成 `EvaluationBatch` |
| [`components/checkpoint/model_restore.py`](../../hyper_parallel/components/checkpoint/model_restore.py) | 在配置路径中执行 model-only checkpoint 恢复 |

`LossEvalStep` 显式接收模型、数据、loss、设备和归约上下文，不读取 `trainer.base` 或 Trainer 配置。
Trainer 数据适配器只接收 `dataloader`、`get_batch`、`batch_sampler`。依赖方向是 `trainer → evaluation`；
`evaluation/` 不导入 Trainer，也不调用文本生成模块。

### 2.1 如何控制改动范围

评估执行集中在 `evaluation/`，Trainer 只负责装配已有对象。初始化使用直接的 train/eval 分支，
保留训练构建顺序；tokenizer 和模板沿用已有的 `dataset.model_assets` 配置。

| 对已有组件的改动 | 必要原因 |
| --- | --- |
| Trainer 配置与初始化 | 增加评估入口，并允许评估时不创建 optimizer；BaseTrainer 和 mesh 各增加一处空 optimizer 兼容 |
| loss 声明与 token 计数 | 复用训练的有效 token 计数，声明归一化方式和纯 NLL 属性，避免 loss/PPL 口径错误 |
| 在线数据构建 | 评估需要有限、无放回的数据范围；训练仍使用原有默认策略 |
| checkpoint 恢复 | 复用现有 DCP loader，单独提供不依赖训练 callback 的模型恢复函数 |

Loss/PPL 共享一份统计累计和最终归约；仅自定义累计逻辑的指标保留独立状态。

## 3. Python 对象接口与完整示例

### 3.1 直接评估已有模型

公共入口为：

```text
evaluate(model, dataloader, loss_fn, *, metrics=None, max_batches=None,
         device=None, context=None, forward_context=nullcontext) -> EvaluationReport
```

调用方准备模型权重、模型设备、DataLoader 和 loss。`evaluate()` 负责评估状态和执行过程，
不重新加载模型、不创建 optimizer，也不初始化或销毁分布式进程组。

下面是可在 CPU 上运行的完整示例，无需下载模型。示例模型从当前 token 预测下一个 token，
返回与标准因果语言模型相同形式的 `output.loss`：

```python
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from hyper_parallel.components.losses import ModelOutputLoss
from hyper_parallel.evaluation import evaluate


class TinyCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Embedding(8, 8)

    def forward(self, input_ids, labels, use_cache=False):
        logits = self.projection(input_ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 8),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


torch.manual_seed(42)
model = TinyCausalLM()
tokens = torch.tensor([
    [1, 2, 3, 4, 0, 0],
    [2, 3, 4, 5, 6, 0],
    [3, 4, 5, 0, 0, 0],
])
labels = tokens.masked_fill(tokens.eq(0), -100)
samples = [{"input_ids": ids, "labels": target} for ids, target in zip(tokens, labels)]
loader = DataLoader(samples, batch_size=2, shuffle=False)

report = evaluate(model=model, dataloader=loader, loss_fn=ModelOutputLoss())
print(report.to_dict())
```

三条样本分别贡献 3、4、2 个有效预测 token，因此报告中 `num_samples=3`、`num_tokens=9`、`num_batches=2`。
尾部只有一条样本的 batch 仍会评估。仓库中对应的可执行脚本为
[`evaluate_objects.py`](../../examples/evaluation/evaluate_objects.py)：

```bash
python examples/evaluation/evaluate_objects.py
```

### 3.2 模型、batch 与 loss 的约定

| 对象 | 约定 |
| --- | --- |
| `model` | 已放置在正确设备上；接受 batch 中的模型参数及 `use_cache=False` |
| 普通 batch | 字典，含未移位的 `labels` 和 `input_ids` 等模型参数；忽略的标签为 `-100` |
| `loss_fn` | 接受 `model_output`、`labels`，并声明 `loss_normalization`；`ModelOutputLoss()` 读取模型返回的 loss |
| `metrics` | `Metric` 对象序列；省略时创建 `LossMetric()` 和 `PerplexityMetric()`，输出名必须唯一 |
| `max_batches` | 正整数或 `None`；限制本进程前向轮数，`None` 表示遍历到数据耗尽 |
| `device` | 默认取模型首个参数或 buffer 的设备，无参数和 buffer 时使用 CPU；只用于输入和统计，不搬移模型 |
| `forward_context` | 每轮前向的上下文工厂，例如调用方提供的 AMP 上下文 |

普通 batch 的顶层 tensor 会被移动到评估设备。普通标签由模型或 loss 按因果语言模型规则移位；
不要提前移位后再伪装成普通 batch。`torch.nn.CrossEntropyLoss()` 的参数签名与此处 loss 协议不同，不能直接传入。

已有预移位标签、独立 `loss_mask` 或 packing 数据时，数据适配器应返回：

```text
EvaluationBatch(model_inputs, loss_inputs, sequence_boundaries=None, has_samples=True)
```

`model_inputs` 是模型参数，`loss_inputs` 是实际 loss 所使用的标签和 mask；两者已经位于正确设备。
`sequence_boundaries` 可提供展平后的 packed 样本边界。显式分开这两个字典，是为了让有效 token 计数
与实际计算 loss 的目标一致。公共接口不会猜测预处理方式。

每次调用都会重置指标。可重复迭代的 DataLoader 从头遍历，提供 `reset()` 的数据适配器会收到重置调用；
一次性 generator 耗尽后仍需由调用方重新创建。模型及子模块的 training 标志在正常结束和异常时都会恢复。

### 3.3 返回报告

`EvaluationReport.to_dict()` 返回可序列化的普通字典：

| 字段 | 含义 |
| --- | --- |
| `metrics` | 指标名到数值的映射，默认包含 `loss` 和 `perplexity` |
| `num_samples` | 全局有有效监督的模型样本数，不含占位样本；packing 前的样本边界仍保留计数 |
| `num_tokens` | 指标使用的有效 token 分母；默认 Loss/PPL 使用 foundation 统计 |
| `num_batches` | 本进程执行的前向轮数，不是各进程轮数之和 |
| `seconds` | 本进程评估循环耗时，不含模型和数据初始化时间 |
| `status` | 正常为 `ok`；PPL 指数溢出时为 `perplexity_overflow`，并省略溢出的指标 |

没有真实样本且没有可用指标时会报错。报告直接返回给 Python 调用方；保存结果的格式和位置由应用决定。

## 4. YAML 与 CLI：从配置构建对象

### 4.1 准备模型、数据和配置

配置入口复用现有 Trainer 的模型加载、数据构建和分布式环境。独立评估使用 `run_mode: eval`，
初始化时跳过 optimizer、scheduler、训练上下文、图编译和 callbacks。

以下配置来自 [`examples/training_demo/qwen3/eval.yaml`](../../examples/training_demo/qwen3/eval.yaml)。
运行前替换模型和数据路径；模型目录需要 HF 配置、权重及 tokenizer 文件。
JSONL 每行包含一个 `text` 字符串，例如 `{"text":"北京是中国的首都。"}`。

```yaml
run_mode: eval

model:
  _target_: hyper_parallel.models._transformers.HyperAutoModelForCausalLM.from_pretrained
  pretrained_model_name_or_path: /models/Qwen3-0.6B
  local_files_only: true

training:
  backend: hccl
  seed: 42

checkpoint:
  restore_from: null
  save_ckpt: false

dataset:
  model_assets:
    tokenizer:
      _target_: hyper_parallel.data.text.build_tokenizer.AutoTokenizer.from_pretrained
      pretrained_model_name_or_path: /models/Qwen3-0.6B
      local_files_only: true
  _target_: hyper_parallel.data.text.build_dataset.build_online_text_mapping_dataset
  data_path: /inputs/evaluation.jsonl
  data_config:
    max_seq_len: 1024
    labels_are_shifted: true
    split: "0, 100, 0"
  data_transform:
    _target_: hyper_parallel.data.text.text_transform.build_text_transform
    data_type: plaintext
    text_keys: text

dataloader:
  _target_: hyper_parallel.data.batching.TokenBatchLoader
  min_buffered_samples: 4
  collate_fn:
    _target_: hyper_parallel.data.batching.build_online_text_collate_fn
  get_batch:
    _target_: hyper_parallel.data.batching.TextParallelBatch
    source_type: online
    attention_mode: dense

evaluation:
  mode: loss
  split: valid
  batch_size: 2
  max_samples: null
  max_batches: null
  metrics:
    - _target_: hyper_parallel.evaluation.metrics.LossMetric
    - _target_: hyper_parallel.evaluation.metrics.PerplexityMetric
```

该配置将全部记录划入 valid，并遍历完整数据。`labels_are_shifted: true` 对应 Trainer 的预处理数据路径，
由 `TrainerEvaluationData` 转成上一节的显式 `EvaluationBatch`，与普通 DataLoader 的未移位标签约定分开。
Ascend 使用 `hccl`，CUDA 使用 `nccl`，运行环境需安装对应设备的 PyTorch 及相关依赖。

### 4.2 执行完整评估或快速检查

从仓库根目录执行：

```bash
torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml
```

限定最多 100 条原始记录、最多 5 轮前向：

```bash
torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml \
  --evaluation.max_samples=100 --evaluation.max_batches=5
```

命令行覆盖使用 `--字段=值`。CLI 调用 `TextTrainer.run()`，在日志中输出报告；该方法返回 `None`。
需要在 Python 中读取结果时使用 `evaluate()` 或 `trainer.evaluate()`。

### 4.3 评估配置如何生效

| `evaluation` 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `mode` | `loss` | 当前只实现 loss 评估 |
| `split` | `valid` | 选择 `valid`、`test`，或用 `dataset` 表示单个未切分 Dataset |
| `batch_size` | `1` | 示例动态 loader 中，每个数据并行进程每轮最多构造的 packed 行数 |
| `max_samples` | `null` | DP 分片和文本转换前，限制全局原始记录数 |
| `max_batches` | `null` | 每个进程的前向轮数上限 |
| `dataset` / `dataloader` | `null` | 可覆盖顶层对应的数据配置 |
| `metrics` | 空列表 | 按 `_target_` 创建指标；配置入口要求至少一项 |

对象接口省略 `metrics` 时自动使用 Loss/PPL；YAML 入口则需要像完整示例一样显式配置指标。
长度统一使用有效 dataset 的 `data_config.max_seq_len`，Trainer 将其传给 transform、loader 和 collator。
Eval 内部固定有限遍历、保留尾部；`drop_last`、`num_workers` 等内部 loader 选项不在此 YAML 的公开配置中。

## 5. 已有 Trainer：复用对象进行评估

如果应用已经持有 `TextTrainer`，且评估 split 的 loader、指标配置和支持的模型拓扑已准备好，直接调用：

```python
report = trainer.evaluate()
print(report.metrics)
```

该方法读取 `config.evaluation`，复用 `trainer.base` 中的模型和 loss，将现有评估 loader 交给
`TrainerEvaluationData`，再调用公共 `evaluate()`。这次调用不重新加载权重或创建 optimizer。
适配器负责重置数据游标、清理 packing 候选缓冲区，并传递样本边界和空进程的占位 batch。

也可以在 Python 中使用配置构建一次 Trainer，再取回报告。下面脚本从仓库根目录以
`torchrun --standalone --nproc_per_node=1 evaluate_model.py` 启动：

```python
import torch.distributed as dist

from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.text_trainer import TextTrainer

config = load_training_config(
    "examples/training_demo/qwen3/eval.yaml",
    ["--evaluation.max_samples=100"],
)
try:
    trainer = TextTrainer(config)
    report = trainer.evaluate()
    if dist.get_rank() == 0:
        print(report.to_dict())
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
```

这里创建 Trainer 是为了使用配置构建对象。已有普通模型和 DataLoader 时，直接使用第 3 节的对象接口。
`max_samples` 在构建评估数据范围时生效；修改它后只调用 `trainer.evaluate()` 不会重新构建数据集。
训练模式创建的 Trainer 也不会因这次调用自动换成独立评估的数据计划，调用方需提供合适的评估 loader 和范围。
周期性评估的 `EvaluateCallback` 仍未实现，本次接口没有自动向训练循环插入评估任务。

## 6. 一次评估如何得到 Loss/PPL

### 6.1 从前向结果到全局指标

公共 `evaluate()` 保存模型状态并切换到 eval 模式后，执行以下流程：

1. 重置指标和数据迭代状态。
2. `LossEvalStep` 取一个 batch，在无梯度、关闭 KV cache 的条件下前向。
3. 根据实际监督标签统计有效 token，将 loss 转换为可相加的分子和分母。
4. `Evaluator` 累计统计；达到轮数上限或数据耗尽后，归约各数据贡献进程的结果。
5. 指标计算最终数值，生成报告；恢复模型原来的 training 状态。

不能直接平均各 batch 的 loss。例如：

| batch | 有效 token 数 | token 平均 loss | loss 总和 |
| --- | --- | --- | --- |
| A | 10 | 2.0 | 20 |
| B | 90 | 1.0 | 90 |
| 合计 | 100 | **1.1** | 110 |

最终 `loss = (20 + 90) / (10 + 90) = 1.1`。直接平均 batch 均值会得到 1.5，改变长短样本的权重。
多进程同理：先对分子、分母分别求和，再相除，不能平均各 rank 的均值。

`LossEvalStep` 按 loss 的声明处理结果：

| `loss_normalization` | 转换方式 |
| --- | --- |
| `token_mean` | 本地平均 loss × 本地有效 token 数，得到分子 |
| `sum` | loss 已是本地总和，直接作为分子 |
| `global_mean` | 已跨进程归约，跳过该项，避免重复计数 |

分母必须对应这项 loss 的真实监督目标。未声明归一化方式会报错；没有对应 token 计数的辅助项会被跳过并记录警告。
全 mask 样本和占位 batch 贡献零权重，即使空交叉熵产生 NaN，也不进入最终分子。

### 6.2 PPL 何时有意义

`PPL = exp(全局 token 平均 NLL)`，要求输入是纯语言模型负对数似然。
默认 foundation 统计按语言模型交叉熵处理；自定义 loss 若把 router aux 等辅助目标混入 foundation，
必须声明 `statistic_is_lm_nll=False`。此时可使用 `LossMetric`，`PerplexityMetric` 会拒绝计算。
辅助损失单独返回时，不会自动污染 foundation 的 PPL。

同一统计在不同 batch 和 rank 上的 NLL 声明必须一致。指数溢出时保留有限 loss，并通过报告状态表示 PPL 缺失。

### 6.3 数据范围与动态组批

配置路径的数据处理顺序是：

```text
选择 split → 按 max_samples 限制全局原始记录 → DP 分片
          → 文本转换为模型样本 → packing / batch → 最多执行 max_batches 轮
```

因此，`max_samples=100` 和 `max_batches=5` 表示从限定的 100 条记录中最多执行 5 轮，
不保证处理完 100 条记录。原始长文本可能转换成多个模型窗口，多个窗口又可能放进同一 packed 行。
报告的 `num_samples` 统计有有效监督的模型样本，不一定等于原始记录数或 packed 行数。

示例中 `batch_size=2`、`max_seq_len=1024` 表示每轮最多两行，每行最多 1024 个输入 token。
两行可以容纳两条长样本，也可以容纳多条短样本。loader 从候选池中选择能放入一行的完整模型样本，
不会为了填空切开样本；原始长文本的切分由上游 transform 完成。

`min_buffered_samples` 控制候选池下限。源耗尽后会排空剩余候选，保留不足两行的尾批；
默认 collator 将每行补到 `max_seq_len`，padding 标签不计入 loss。`pad_to_length: false` 可改为按本批长度补齐。
候选模型样本若仍超过行长限制会被跳过，调用方应使 transform 与 loader 的长度设置一致。

有限 Online Mapping 数据可以将两个上限都设为 `null`，完整遍历选定切分。
Iterable 来源需要 `max_samples` 来物化有限前缀；Indexed 构建器需要 `max_samples` 或显式 split sizes 的样本计划。
普通 Python 对象接口直接消费调用方提供的 DataLoader，取子集和分片由调用方完成。
使用 `max_batches` 比较模型时，还应固定组批设置和 DP 拓扑，确保比较的数据范围一致。

## 7. 多进程评估与 checkpoint 恢复

### 7.1 归约范围与空进程

每个数据并行进程必须贡献不同的真实数据。普通 Python 多进程调用需要先建立进程组、分片数据，
再显式传入 `ReductionContext(group=dp_group, world_size=dp_size)`；Trainer 路径从已有 mesh 构建该上下文。
所有参与进程应使用相同的指标配置和前向轮数上限。

例如，3 条样本分到 2 个进程，一边可能先耗尽。FSDP 前向包含集合通信，先耗尽的进程不能直接退出：
`LossEvalStep` 每轮检查是否仍有进程持有真实数据，已耗尽的进程使用零监督权重的占位 batch 继续参与前向。
所有进程都耗尽后共同停止，真实样本不会被重复计入指标。

从第一轮就没有数据的进程无法复用上一批形状，需要数据适配器提供 `has_samples=False` 的 `EvaluationBatch`。
Trainer 的评估数据计划会提供该模板；普通对象接口的调用方需自行准备。缺少模板时，各进程会在前向前报错。

这个归约组必须代表不重复的数据贡献，不能直接把 TP 的重复统计或 CP 的部分统计当作 DP 求和。
当前实现没有自动推导这些并行方式的归一化规则。

内置 Loss/PPL 与样本计数共享最终数值归约，统计 schema 检查、轮次对齐和 FSDP 前向仍会产生通信。
CPU/CUDA 使用 FP64 累计；NPU 使用带补偿的 FP32 累计和高低位 FP32 通信，最后在 CPU FP64 合并。
这一方式减少累计误差，但 HCCL 求和本身仍是 FP32 运算。

### 7.2 固定权重与 model-only 恢复

对象接口评估传入模型的当前权重。YAML/CLI 路径按以下规则准备权重：

| `checkpoint.restore_from` | 行为 |
| --- | --- |
| `null` | 保留模型构建入口加载的权重 |
| 显式 DCP 目录 | 构建模型后，从该目录恢复模型权重和支持的模型外部状态 |
| `LATEST` | 从 `checkpoint.checkpoint_dir` 解析最新 checkpoint 后恢复 |

例如，在同一份配置上比较两个 checkpoint：

```bash
for step in 1000 2000; do
  torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
    examples/training_demo/qwen3/eval.yaml \
    --checkpoint.restore_from="/checkpoints/global_step_${step}"
done
```

也可传入 `--checkpoint.restore_from=LATEST --checkpoint.checkpoint_dir=/checkpoints`。
需要复现结果时应记录实际解析出的目录。DCP 恢复仍需模型配置构建网络，以及数据处理所需的 tokenizer。
缺失的恢复路径或不匹配的模型状态会报错。

独立 eval 不创建训练 callbacks，因此需要单独的 model-only 恢复入口；底层仍复用现有 DCP loader。
它不恢复 optimizer、scheduler、训练数据游标或训练 RNG。普通对象接口可由应用在调用前自行加载不同权重。

## 8. 底层统计接口与指标扩展

### 8.1 应用提供自己的 step

已经有自定义前向或统计过程时，可直接给 `Evaluator` 提供 step。每轮返回 `EvalStepResult`，
其中每项 `LossStatistics` 包含可相加的 `numerator`、`denominator` 和 `is_lm_nll`；返回 `None` 表示结束。

下面的 CPU 示例直接使用第 6 节的两轮统计，结果为 Loss 1.1、PPL `exp(1.1)`，不加载模型：

```python
import torch

from hyper_parallel.evaluation import (
    EvalStepResult, Evaluator, LossMetric, LossStatistics,
    PerplexityMetric, ReductionContext,
)

contributions = [(20.0, 10, 1), (90.0, 90, 3)]


def step(round_index: int) -> EvalStepResult | None:
    if round_index >= len(contributions):
        return None
    total, tokens, samples = contributions[round_index]
    return EvalStepResult(
        statistics={"foundation": LossStatistics(
            numerator=torch.tensor(total),
            denominator=torch.tensor(tokens),
            is_lm_nll=True,
        )},
        sample_count=torch.tensor(samples),
    )


report = Evaluator(
    step=step,
    metrics=[LossMetric(), PerplexityMetric()],
    context=ReductionContext(),
    device=torch.device("cpu"),
).run()
print(report.to_dict())
```

`Evaluator.run(max_batches=None)` 每次重置指标，并调用 step 的可选 `reset()` 方法。
底层 Evaluator 不持有模型，自定义 step 需自行管理模型状态、无梯度前向、数据获取和分布式轮次对齐。

### 8.2 扩展 Metric

指标按 `reset → 每轮 update → synchronize → compute` 的生命周期执行。
`compute()` 返回指标名到数值的字典，不应重复通信。内置 `LossMetric(statistic="foundation", name="loss")`
和 `PerplexityMetric(statistic="foundation", name="perplexity")` 可选择输入统计和输出名。

Python 接口接收 `Metric` 实例；YAML 用 `_target_` 构建同样的实例。多个指标的输出 key 必须唯一。
仅换算已有统计的指标可以复用 LossMetric，例如将 NLL 换算为 bits/token；扩展示例见使用指南。

当前 step 只传递损失统计，指标拿不到 logits、原始标签或生成文本。因此增加 Accuracy/F1/ROUGE 等指标，
需要同时设计对应的 step 和统计契约，不能只增加一个 YAML 项。
`TextTrainer.evaluate()` 当前固定装配 `LossEvalStep`；替换 step 应使用上面的底层对象接口。

## 9. 验证与结果

2026-12-02，轻量化对象接口在主干 `3fdc93f7` 上完成以下本地验证：

| 验证 | 结果 | 覆盖内容 |
| --- | --- | --- |
| CPU 核心回归 | 747 passed、728 subtests，49.80 秒 | Eval、Trainer、loss、checkpoint、在线数据，以及双进程范围/空进程和 LATEST 恢复 E2E |
| Ascend 双卡系统测试 | 6 passed，155.87 秒 | 单卡/DP、真实 FSDP 分片、空进程对齐、HCCL 累计和 LATEST 模型恢复 |
| CPU 对象示例 | 3 个样本、9 个有效 token、2 轮前向 | 普通 DataLoader、模型输出 loss 和报告统计 |
| 静态与依赖检查 | 通过 | pylint、代码风格、公共接口 docstring、增量复杂度，以及 evaluation 不导入 Trainer |

对象接口测试覆盖重复评估、尾批、mask、独立数值参考、模型状态与异常恢复、关闭梯度和 KV cache，
以及进程组生命周期由调用方持有。回归还验证训练构建顺序、训练实例上的评估拓扑检查、指标共享累计，
以及模型外部状态恢复时仍严格校验 dense 参数。

系统测试使用两层随机初始化 FP32 模型和合成数据。恢复测试会改变权重后保存 DCP，再恢复并与独立交叉熵参考比较。
NPU 测试使用 Ascend 910B3 双卡和 HCCL；完整规模权重、四卡 HSDP、BF16、量化和替换算子组合仍不在本轮验收范围内。
CPU/NPU 分别记录 15/5 条既有 warning，主要来自 pytest marker 注册和 profiler 提示。

主要验证入口：

```bash
python -m pytest -q tests/ut/evaluation
python -m pytest -q tests/torch/evaluation/test_eval_e2e.py
```

系统测试需要对应设备和后端。以上本地结果不代表 PR CI 状态；门禁状态以
[PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692) 及其关联流水线为准。
