# HyperParallel Text Evaluation Design

**English** | [简体中文](eval_design.zh.md)

Eval takes a model with fixed weights and labeled data, computes token-weighted loss and
perplexity (PPL), and returns an evaluation report. It runs forward passes without updating weights.
This document describes its use cases, interfaces, module responsibilities, statistics and supported scope.

Implementation: [Eval PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692).
For operational instructions, see the [English guide](../guide/trainer/evaluation.md) or
[Chinese guide](../guide/trainer/evaluation.zh.md). Text generation is a separate feature;
see the [Predict design](https://github.com/wang-hua-2019/hyper-parallel/blob/feat/offline-predict-p1/docs/design/predict_design.md).

## 1. Use Cases and Scope

Eval measures the loss of predicting the true tokens in a labeled dataset using fixed model weights.
Typical uses are:

- Compare checkpoints from different training steps with the same validation data and preprocessing.
- Check model loading, data processing or a loss implementation on a small, bounded dataset.
- Evaluate an entire finite validation or test split outside the training loop.

When comparing steps 1000 and 2000, keep the data, tokenizer, template, supervision mask and precision fixed.
Lower loss/PPL indicates better prediction of this dataset's true tokens; it does not directly measure generated
answer accuracy. Training logs use changing weights and batches and cannot replace fixed-weight evaluation.

### 1.1 Three Entry Points

| Existing resources | Entry point | Input | Result |
| --- | --- | --- | --- |
| A Python model and DataLoader | `hyper_parallel.evaluation.evaluate()` | `model`, `dataloader`, `loss_fn`, optional metrics and round limit | `EvaluationReport` |
| Configuration for a model, data and checkpoint | `examples/training_demo/run_text.py` | YAML with `run_mode: eval` and CLI overrides | Report in the log |
| A `TextTrainer` with an evaluation data pipeline | `trainer.evaluate()` | Existing objects and `config.evaluation` | `EvaluationReport` |

All three paths use the same evaluation logic. Python callers pass objects directly. YAML/CLI uses `TextTrainer`
to construct them. An existing Trainer reuses its model, loss and data adapter. Python callers do not need to
construct a Trainer solely to evaluate a model.

Applications that already produce per-round statistics can use `Evaluator(step=...)` directly, as described in
Section 8. This extension interface is optional for ordinary model evaluation.

### 1.2 Supported Scope

| Capability | Current scope |
| --- | --- |
| Task | Causal language model teacher forcing: predict the next true token from true preceding tokens |
| Built-in metrics | Token-weighted loss and PPL for pure language-model negative log-likelihood (NLL) |
| Data | Ordinary labeled batches; prepared or packed batches through `EvaluationBatch` |
| Execution | Eager forward, `torch.no_grad()`, `use_cache=False` |
| Parallelism | Single device, DP and the data contribution/reduction model for dense FSDP/HSDP; hardware validation is listed in Section 9 |
| Configured weight loading | HF model construction or model-only restoration from a training DCP checkpoint |

`evaluation.mode: generation` is not implemented and is rejected by the configuration entry point. Generative
evaluation needs generated text, references and scoring logic. Accuracy, F1, BLEU and ROUGE are not built-in metrics.

The standalone configuration path rejects TP/CP/EP/PP/SP, training graph compilation, activation checkpointing/swapping,
HyperOffload, worker recovery and dataloader load balancing. The object API does not inspect every external model
wrapper; callers must supply models and data within the supported scope. Four-device HSDP, full-size models, BF16,
quantization and arbitrary operator replacement combinations have not completed system validation for this feature.

## 2. Architecture and Responsibilities

Object construction is separate from evaluation execution. Once data reaches the public `evaluate()` function,
CLI and Python callers follow the same execution path:

```mermaid
flowchart TD
    CLI["YAML / run_text.py"] --> Build["TextTrainer builds environment,<br/>model, loss and data; optionally restores weights"]
    Build --> Trainer["TextTrainer.evaluate()"]
    Existing["Existing TextTrainer"] --> Trainer
    Trainer --> Adapter["TrainerEvaluationData<br/>adapts get_batch and packing metadata"]
    Python["Python caller<br/>existing model / DataLoader / loss_fn"] --> API
    Adapter --> API
    Custom["Application-defined step"] --> Loop
    subgraph Evaluation["hyper_parallel/evaluation/"]
        API["evaluate()<br/>manages model state, step and metrics"] --> Loop["Evaluator<br/>loops, accumulates, reduces and reports"]
        Loop -->|"step(round_index)"| Step["LossEvalStep<br/>loads a batch, runs forward and computes additive statistics"]
        Step -->|"EvalStepResult"| Loop
        Loop --> Report["EvaluationReport"]
    end
```

| Module | Responsibility |
| --- | --- |
| [`evaluation/api.py`](../../hyper_parallel/evaluation/api.py) | Object API; changes evaluation state and restores each module's original training flag after success or failure |
| [`evaluation/loss_step.py`](../../hyper_parallel/evaluation/loss_step.py) | One loss forward; converts outputs into numerators, denominators and sample counts |
| [`evaluation/evaluator.py`](../../hyper_parallel/evaluation/evaluator.py) | Loop and round limits; metric accumulation, reduction and report construction |
| [`evaluation/types.py`](../../hyper_parallel/evaluation/types.py) | Input batch, per-round statistics and distributed reduction context |
| [`evaluation/metrics/`](../../hyper_parallel/evaluation/metrics) and [`aggregation.py`](../../hyper_parallel/evaluation/aggregation.py) | Metric protocol, loss/PPL computation, accumulation and cross-process summation |
| [`trainer/text_trainer.py`](../../hyper_parallel/trainer/text_trainer.py) | Constructs or reuses objects and calls public `evaluate()` |
| [`trainer/runtime/eval_data.py`](../../hyper_parallel/trainer/runtime/eval_data.py) | Finite evaluation ranges, DP partitioning and batching |
| [`trainer/runtime/eval_step.py`](../../hyper_parallel/trainer/runtime/eval_step.py) | `TrainerEvaluationData`, which converts `get_batch` output into `EvaluationBatch` |
| [`components/checkpoint/model_restore.py`](../../hyper_parallel/components/checkpoint/model_restore.py) | Model-only checkpoint restoration for the configuration path |

`LossEvalStep` receives the model, data, loss, device and reduction context explicitly; it does not read `trainer.base`
or Trainer configuration. The Trainer data adapter takes only `dataloader`, `get_batch` and `batch_sampler`.
Dependencies point from `trainer` to `evaluation`. The evaluation package imports neither Trainer nor text generation.

### 2.1 Keeping Changes Small

Evaluation execution lives in `evaluation/`; Trainer assembles existing objects. Initialization uses direct train/eval
branches and preserves the training construction order. Tokenizers and templates reuse `dataset.model_assets`.

| Existing component change | Reason |
| --- | --- |
| Trainer configuration and initialization | Add evaluation and allow construction without an optimizer; BaseTrainer and mesh each need one compatibility change |
| Loss declarations and token counting | Reuse training token counts and declare normalization/NLL semantics to compute correct loss/PPL |
| Online dataset construction | Evaluation needs finite sampling without replacement; training keeps its defaults |
| Checkpoint restoration | Reuse the DCP loader through a model-only function that does not depend on training callbacks |

Loss/PPL share one accumulator and final numeric reduction. Only metrics with custom accumulation retain independent state.

## 3. Python Object API and Complete Example

### 3.1 Evaluate an Existing Model

The public entry point is:

```text
evaluate(model, dataloader, loss_fn, *, metrics=None, max_batches=None,
         device=None, context=None, forward_context=nullcontext) -> EvaluationReport
```

Callers supply model weights, device placement, a DataLoader and a loss. `evaluate()` manages evaluation state and
execution. It does not reload weights, build an optimizer, or initialize/destroy distributed process groups.

This complete CPU example needs no model download. Its model predicts the next token from the current token and
returns `output.loss` in the same form as a standard causal language model:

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

The three samples contribute 3, 4 and 2 valid prediction tokens, so the report contains `num_samples=3`,
`num_tokens=9` and `num_batches=2`. The final one-sample batch is retained. The executable version is
[`evaluate_objects.py`](../../examples/evaluation/evaluate_objects.py):

```bash
python examples/evaluation/evaluate_objects.py
```

### 3.2 Model, Batch and Loss Contracts

| Object | Contract |
| --- | --- |
| `model` | Already on the correct device; accepts the batch's model arguments and `use_cache=False` |
| Ordinary batch | Dictionary containing unshifted `labels` and model arguments such as `input_ids`; ignored targets use `-100` |
| `loss_fn` | Accepts `model_output` and `labels`, and declares `loss_normalization`; `ModelOutputLoss()` reads the model's loss |
| `metrics` | Sequence of `Metric` objects; defaults to `LossMetric()` and `PerplexityMetric()`; output names must be unique |
| `max_batches` | Positive integer or `None`; bounds this process's forward rounds, or runs until exhaustion |
| `device` | Defaults to the first model parameter/buffer device, or CPU if neither exists; moves inputs/statistics, not the model |
| `forward_context` | Context factory for each forward, such as a caller-provided AMP context |

Top-level tensors in ordinary batches move to the evaluation device. The model or loss performs the causal label
shift; do not pass pre-shifted targets as an ordinary batch. `torch.nn.CrossEntropyLoss()` has a different argument
signature and cannot be used directly as this loss adapter.

For pre-shifted labels, separate `loss_mask` values or packing, return an explicit batch:

```text
EvaluationBatch(model_inputs, loss_inputs, sequence_boundaries=None, has_samples=True)
```

`model_inputs` contains model arguments; `loss_inputs` contains the targets and masks actually consumed by the loss.
Both must already be on the correct device. `sequence_boundaries` can identify flattened packed samples. Separating
these dictionaries keeps token counting consistent with the loss targets; the API does not infer preprocessing.

Each call resets metrics. A re-iterable DataLoader starts from the beginning, and adapters with `reset()` receive
that call. Callers must recreate exhausted one-shot generators. Model and submodule training flags are restored
after both successful evaluation and exceptions.

### 3.3 Evaluation Report

`EvaluationReport.to_dict()` returns a serializable dictionary:

| Field | Meaning |
| --- | --- |
| `metrics` | Metric names mapped to values; defaults include `loss` and `perplexity` |
| `num_samples` | Global model samples with valid supervision, excluding placeholders; individual packed sample boundaries remain countable |
| `num_tokens` | Valid-token denominator used by the metrics; default loss/PPL uses foundation statistics |
| `num_batches` | Forward rounds on this process, not the sum across processes |
| `seconds` | Evaluation loop time on this process, excluding model/data initialization |
| `status` | `ok`, or `perplexity_overflow` with the overflowing metric omitted |

Evaluation raises an error if there are no real samples and no available metrics. Python callers receive the report
directly and choose how and where to save it.

## 4. YAML and CLI: Construct Objects from Configuration

### 4.1 Prepare Model, Data and Configuration

The configuration path reuses Trainer's model loading, data construction and distributed environment.
`run_mode: eval` skips the optimizer, scheduler, training context, graph compilation and callbacks.

The following configuration comes from [`examples/training_demo/qwen3/eval.yaml`](../../examples/training_demo/qwen3/eval.yaml).
Replace model/data paths before running. The model directory needs HF configuration, weights and tokenizer files.
Each JSONL record contains a `text` string, for example `{"text":"Beijing is the capital of China."}`.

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

This assigns every record to `valid` and traverses the entire dataset. `labels_are_shifted: true` describes Trainer's
prepared-data path: `TrainerEvaluationData` converts it into the explicit `EvaluationBatch` contract above.
Ordinary DataLoader batches instead use unshifted labels. Use `hccl` on Ascend or `nccl` on CUDA and install the
corresponding PyTorch device runtime and dependencies.

### 4.2 Full Evaluation and Quick Checks

From the repository root:

```bash
torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml
```

Limit evaluation to at most 100 source records and five forward rounds:

```bash
torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml \
  --evaluation.max_samples=100 --evaluation.max_batches=5
```

CLI overrides use `--field=value`. The CLI calls `TextTrainer.run()`, which logs the report and returns `None`.
Use `evaluate()` or `trainer.evaluate()` to obtain the report in Python.

### 4.3 Evaluation Configuration

| `evaluation` field | Default | Meaning |
| --- | --- | --- |
| `mode` | `loss` | Only loss evaluation is implemented |
| `split` | `valid` | `valid`, `test`, or `dataset` for a single unsplit Dataset |
| `batch_size` | `1` | Maximum packed rows per forward on each DP process in the example dynamic loader |
| `max_samples` | `null` | Global source-record limit before DP partitioning and text transformation |
| `max_batches` | `null` | Forward-round limit per process |
| `dataset` / `dataloader` | `null` | Overrides for the corresponding top-level configuration |
| `metrics` | Empty list | Metrics constructed through `_target_`; the configuration path requires at least one |

The object API defaults to loss/PPL when `metrics` is omitted. YAML must explicitly configure metrics, as above.
Trainer passes the effective dataset's `data_config.max_seq_len` to the transform, loader and collator.
Evaluation selects finite iteration and retains tails internally; loader options such as `drop_last` and
`num_workers` are not exposed by this YAML configuration.

## 5. Existing Trainer: Reuse Objects

If an application already has a `TextTrainer` with an evaluation split loader, configured metrics and a supported
model topology, call:

```python
report = trainer.evaluate()
print(report.metrics)
```

This reads `config.evaluation`, reuses the model and loss in `trainer.base`, and passes the existing evaluation
loader through `TrainerEvaluationData` to public `evaluate()`. The call does not reload weights or create an
optimizer. The adapter resets data cursors, clears packing candidate buffers and supplies sample boundaries
and placeholder batches for empty processes.

Python can also construct a Trainer once from configuration and obtain its report. Launch the following script
from the repository root with `torchrun --standalone --nproc_per_node=1 evaluate_model.py`:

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

Here Trainer constructs objects from configuration. Applications with ordinary models and DataLoaders should use
Section 3's object API. `max_samples` takes effect when the evaluation range is built; changing it and calling
`trainer.evaluate()` does not rebuild the dataset. A Trainer constructed in training mode also keeps its data plan;
the caller must supply a suitable evaluation loader and range. Periodic `EvaluateCallback` execution is not
implemented, and this API does not automatically insert evaluation into training.

## 6. Computing Loss and PPL

### 6.1 From Forward Outputs to Global Metrics

After saving model state and entering evaluation mode, public `evaluate()`:

1. Resets metrics and data iteration state.
2. Uses `LossEvalStep` to obtain a batch and run forward without gradients or KV cache.
3. Counts valid supervised tokens and converts loss into additive numerators and denominators.
4. Accumulates statistics in `Evaluator`; at exhaustion or the round limit, reduces contributions across processes.
5. Computes final metrics and the report, then restores the original model training state.

Averaging batch losses directly is incorrect:

| Batch | Valid tokens | Token-mean loss | Loss sum |
| --- | --- | --- | --- |
| A | 10 | 2.0 | 20 |
| B | 90 | 1.0 | 90 |
| Total | 100 | **1.1** | 110 |

The correct loss is `(20 + 90) / (10 + 90) = 1.1`. Averaging the two batch means gives 1.5 and changes sample
weighting. Across processes, sum numerators and denominators separately before dividing; do not average rank means.

`LossEvalStep` follows the loss's declared normalization:

| `loss_normalization` | Conversion |
| --- | --- |
| `token_mean` | Multiply the local mean by its valid-token count to obtain a numerator |
| `sum` | Use the local loss sum directly as the numerator |
| `global_mean` | Skip this already-reduced statistic to avoid counting it twice |

Each denominator must match that loss's supervised targets. Missing normalization declarations raise errors.
Auxiliary terms without corresponding token counts are skipped with a warning. Fully masked samples and placeholder
batches contribute zero weight; even NaN from empty cross-entropy is excluded from the numerator.

### 6.2 When PPL Is Meaningful

`PPL = exp(global token-mean NLL)` requires pure language-model negative log-likelihood. Foundation statistics default
to language-model cross-entropy. A custom loss mixing auxiliary objectives such as router loss into foundation must
declare `statistic_is_lm_nll=False`: `LossMetric` can report it, while `PerplexityMetric` rejects it. Separately
returned auxiliary losses do not automatically change foundation PPL.

The NLL declaration for a statistic must agree across batches and ranks. On exponential overflow, finite loss is
retained and the report status indicates that PPL is absent.

### 6.3 Data Ranges and Dynamic Batching

The configuration path processes data in this order:

```text
Select split → limit global source records by max_samples → partition across DP
             → transform into model samples → pack / batch → run at most max_batches rounds
```

`max_samples=100` and `max_batches=5` run at most five rounds from the selected 100-record range; they do not guarantee
that every selected record is processed. Long source records may become multiple model windows, and multiple windows
may share one packed row. `num_samples` counts model samples with valid supervision, not necessarily records or rows.

In the example, `batch_size=2` and `max_seq_len=1024` allow at most two rows per forward, each with at most 1024 input
tokens. They may hold two long samples or several short ones. The loader packs complete candidate model samples and
does not split them to fill gaps; the upstream transform splits long source text.

`min_buffered_samples` sets the candidate pool's lower bound. At source exhaustion, remaining candidates are drained,
including a final batch with fewer than two rows. The default collator pads rows to `max_seq_len`, excluding padding
labels from loss. `pad_to_length: false` pads to this batch's length instead. Model samples still exceeding the row
limit are skipped, so transform and loader length settings must agree.

Finite Online Mapping datasets can use `null` for both limits to traverse a whole split. Iterable sources require
`max_samples` to materialize a finite prefix. Indexed builders need a sample plan from `max_samples` or explicit split
sizes. The object API consumes the caller's DataLoader; subsetting and partitioning belong to the caller. Comparisons
using `max_batches` must also fix batching settings and DP topology to keep the evaluated range consistent.

## 7. Distributed Evaluation and Checkpoint Restoration

### 7.1 Reduction Scope and Empty Processes

Each DP process must contribute distinct real data. Multi-process Python callers establish process groups and shard
data before passing `ReductionContext(group=dp_group, world_size=dp_size)`. Trainer builds this context from its mesh.
All participating processes must use the same metric configuration and forward-round limit.

For example, when three samples are split across two processes, one may exhaust first. FSDP forward includes
collectives, so an exhausted process cannot simply exit. `LossEvalStep` checks every round whether any process still
has real data. Exhausted processes perform zero-supervision placeholder forwards until all processes finish;
real samples are not counted twice.

A process empty from the first round cannot reuse a previous batch's shape. Its data adapter must provide an
`EvaluationBatch` with `has_samples=False`. Trainer's evaluation data plan supplies it; object API callers must
prepare it. Without a template, participating processes raise an error before forward execution.

The reduction group must represent distinct data contributions. TP duplicates and CP partial statistics cannot be
summed as if they were DP contributions; their normalization rules are not inferred automatically.

Built-in loss/PPL and sample counts share the final numeric reduction. Schema checks, round alignment and FSDP
forward still communicate. CPU/CUDA accumulates in FP64; NPU uses compensated FP32 accumulation and high/low FP32
communication, then combines values on CPU in FP64. This reduces accumulation error, but HCCL summation remains FP32.

### 7.2 Fixed Weights and Model-Only Restoration

The object API evaluates the supplied model's current weights. YAML/CLI prepares weights as follows:

| `checkpoint.restore_from` | Behavior |
| --- | --- |
| `null` | Keep weights loaded by the model builder |
| Explicit DCP directory | Restore model weights and supported external model state after construction |
| `LATEST` | Resolve the latest checkpoint under `checkpoint.checkpoint_dir`, then restore |

Compare two checkpoints using the same configuration:

```bash
for step in 1000 2000; do
  torchrun --standalone --nproc_per_node=1 examples/training_demo/run_text.py \
    examples/training_demo/qwen3/eval.yaml \
    --checkpoint.restore_from="/checkpoints/global_step_${step}"
done
```

Alternatively, use `--checkpoint.restore_from=LATEST --checkpoint.checkpoint_dir=/checkpoints`. Record the resolved
directory for reproducibility. DCP restoration still needs model configuration to construct the network and a
tokenizer for data preparation. Missing paths and incompatible model state raise errors.

Standalone evaluation does not construct training callbacks, so it needs a separate model-only entry point that
reuses the DCP loader. It does not restore the optimizer, scheduler, training data cursor or training RNG.
Object API callers can load different weights before calling `evaluate()`.

## 8. Low-Level Statistics API and Metric Extensions

### 8.1 Supply an Application Step

Applications with custom forward/statistics logic can supply a step to `Evaluator`. Each round returns an
`EvalStepResult` with `LossStatistics` containing additive `numerator`, `denominator` and `is_lm_nll` values.
Returning `None` ends evaluation.

This CPU example uses Section 6's two contributions, producing loss 1.1 and PPL `exp(1.1)` without loading a model:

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

`Evaluator.run(max_batches=None)` resets metrics and calls the step's optional `reset()` method each time.
The low-level Evaluator does not own a model. Custom steps manage model state, gradient-free forward, data access
and distributed round alignment themselves.

### 8.2 Extend Metric

The metric lifecycle is `reset → update each round → synchronize → compute`. `compute()` returns a dictionary of
metric names and values and should not communicate again. Built-in `LossMetric(statistic="foundation", name="loss")`
and `PerplexityMetric(statistic="foundation", name="perplexity")` select an input statistic and output name.

Python accepts `Metric` instances; YAML constructs the same instances through `_target_`. Output keys must be unique.
Metrics that transform existing statistics can reuse LossMetric, for example converting NLL into bits/token;
see the usage guide for an extension example.

The current step supplies loss statistics, not logits, raw targets or generated text. Adding Accuracy/F1/ROUGE needs
a corresponding step and statistics contract, not just another YAML entry. `TextTrainer.evaluate()` currently
constructs `LossEvalStep`; use the low-level object API above to replace the step.

## 9. Validation and Results

The lightweight object API completed the following local validation on 2026-12-02, against base `3fdc93f7`:

| Validation | Result | Coverage |
| --- | --- | --- |
| CPU regression | 747 passed, 728 subtests, 49.80 seconds | Eval, Trainer, loss, checkpoint, online data, two-process range/empty-process and LATEST restoration E2E |
| Two-device Ascend system tests | 6 passed, 155.87 seconds | Single device/DP, real FSDP sharding, empty-process alignment, HCCL accumulation and LATEST model restoration |
| CPU object example | 3 samples, 9 valid tokens, 2 forward rounds | Ordinary DataLoader, model-output loss and report counts |
| Static/dependency checks | Passed | pylint, code style, public API docstrings, incremental complexity and no Trainer import from evaluation |

Object API tests cover repeated evaluation, tails, masks, independent numeric references, model-state restoration
including exceptions, disabled gradients/KV cache, and caller-owned process-group lifecycle. Regressions also cover
training construction order, topology checks on training-mode Trainers, shared metric accumulation and strict dense
parameter checks during external model-state restoration.

System tests use two-layer, randomly initialized FP32 models and synthetic data. Restoration tests change weights,
save DCP, then restore and compare against an independent cross-entropy reference. NPU tests use two Ascend 910B3
devices and HCCL. Full-size weights, four-device HSDP, BF16, quantization and operator replacement combinations are
outside this validation scope. CPU/NPU runs reported 15/5 existing warnings, mainly pytest markers and profiler hints.

Main validation entry points:

```bash
python -m pytest -q tests/ut/evaluation
python -m pytest -q tests/torch/evaluation/test_eval_e2e.py
```

System tests require the corresponding devices and backend. Local results do not establish PR CI status;
consult [PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692) and its linked pipeline.
