# Standalone loss/PPL evaluation

**English** | [简体中文](evaluation.zh.md)

Design, API contracts and application examples: [Standalone evaluation design](../../design/eval_design.md).

`examples/training_demo/run_text.py` runs this task with `run_mode: eval`. The default remains `train`.

Supports one device, DP and dense FSDP/HSDP without an optimizer or scheduler.
TP/CP/EP/PP/SP, training compilation, activation checkpointing/swapping, HyperOffload and worker recovery
are currently rejected.

## Launch

Update paths in the [example configuration](../../../examples/training_demo/qwen3/eval.yaml), then run:

```bash
torchrun --nproc_per_node=2 examples/training_demo/run_text.py \
  examples/training_demo/qwen3/eval.yaml
```

Set the sequence length in `dataset.data_config.max_seq_len`; Trainer supplies it to the transform,
loader and collator. An `evaluation.dataset` override must provide it too. Do not duplicate the length in
`data_transform`. Loader options `num_workers`, `pin_memory`, `prefetch_factor`, `drop_last` and `save_by_idx`
are internal and cannot be set in YAML or dotted overrides. Evaluation itself selects finite iteration and
retains incomplete tails.

Set `checkpoint.restore_from` to a DCP checkpoint path, or use `LATEST` with `checkpoint.checkpoint_dir`.
Missing checkpoints raise an error. Without a restore request, use the weights loaded by the model builder.
Ascend uses `hccl`; NVIDIA uses `nccl`.

## Python object API

Reuse an existing model and DataLoader without constructing a Trainer or loading YAML:

```python
from hyper_parallel.components.losses import ModelOutputLoss
from hyper_parallel.evaluation import evaluate

report = evaluate(model=model, dataloader=eval_loader, loss_fn=ModelOutputLoss(), max_batches=20)
print(report.to_dict())
```

Runnable CPU example: [evaluate_objects.py](../../../examples/evaluation/evaluate_objects.py).
Each batch is a model-keyword mapping with unshifted `labels`; ignored targets use `-100`.
`ModelOutputLoss` reads standard `output.loss`; custom adapters must accept `model_output` and `labels`
and declare `loss_normalization`. Models must support `use_cache=False`.
Use explicit `EvaluationBatch` objects for prepared inputs, shifted targets or packing boundaries.

`evaluate()` defaults to Loss/PPL, disables gradients and restores all model training flags after success
or failure. It does not load weights, build an optimizer, initialize or destroy process groups.
Callers own model placement and data partitioning. Multi-process calls require an explicit
`ReductionContext`; initially empty lanes need dummy batches with `has_samples=False`.
Apply sample limits to the dataset before calling this API.

Existing `TextTrainer.evaluate()` delegates to this same API. The configuration-based CLI is unchanged:
`run()` logs the report and returns None, while `evaluate()` returns an `EvaluationReport`.
The scheduled in-training evaluation callback remains a placeholder.

## Evaluation

### Loss and generation evaluation

`evaluation.mode` defaults to `loss`: provide existing text, evaluate the likelihood
of its true labels under causal attention, and aggregate loss and perplexity. The
model runs in `eval()` mode without gradients and calls
`model.forward(..., use_cache=False)` directly. It does not generate an answer
token by token through `infer.generate`.

`mode: generation` is reserved and currently raises `NotImplementedError` at the
run-mode boundary. Generative evaluation would generate an answer from a prompt,
then score it against a reference or judging rule. Its generation stage should reuse
the same `infer.generate` as prediction, with scoring and aggregation added afterward.

Standalone loss evaluation can compare checkpoints, for example weights saved after
training steps 1000, 2000 and 3000, on the same validation data. Hold the data range,
tokenizer, template, truncation, supervision masks, statistics and numerical precision
constant. When using `max_batches`, also fix batching and DP topology so that the
evaluated sample set does not change. Lower loss/PPL means better prediction of the
true tokens on this dataset, not necessarily better performance on every downstream
task. Training log losses can use different data batches, auxiliary terms or reduction
rules and are not a substitute for this independent score.

### Data ranges

`evaluation.dataset` and `evaluation.dataloader` can override the top-level data
configuration. `evaluation.split` accepts `valid`, `test` or `dataset`; the last
option selects a single unsplit Dataset. Tasks never implicitly select training data.

- `max_samples` bounds the selected Dataset's global index range before DP partitioning.
- Online Mapping caps the request at the natural split size; `max_samples: null` traverses that entire split without a training iteration plan. Weighted sources are sampled without replacement: weights determine order while exhausted sources yield to the remaining sources. Changing the cap preserves the selected prefix for a fixed seed.
- Iterable sources require `max_samples`; the finite prefix is materialized before partitioning.
- Indexed builders require an explicit sample plan, supplied through `max_samples` or the builder's explicit split sizes.
- `max_batches` limits forward rounds. Dynamic token batching determines each round's sample count from its token budget.
- Incomplete tails are retained. Valid samples are never duplicated to fill DP lanes. Exhausted lanes execute zero-weight forwards to keep FSDP rounds aligned.

For example:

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

This selects up to 1000 source records before DP partitioning and executes at most
20 forward rounds per lane. Evaluation ends on exhaustion or the round limit; both
limits set to `null` traverse the selected finite dataset. `num_samples` counts model
samples with valid supervision, including individual packed sequences. If a transform
splits one source record into multiple windows, each window counts separately, so the
reported count need not equal the source-record count.

### Dynamic batching and padding

The example uses [`TokenBatchLoader`](../../../hyper_parallel/data/batching/build_dataloader.py).
`evaluation.batch_size` caps the independently packed rows in each forward on one DP lane;
`dataset.data_config.max_seq_len` caps input tokens in each row. A row may pack multiple complete model samples:

```text
rows per forward <= evaluation.batch_size
tokens per row <= dataset.data_config.max_seq_len
default padded shape: [actual_row_count, max_seq_len]
```

For example, `batch_size: 2` and `max_seq_len: 1024` can hold two 1024-token samples or four 512-token
samples, with two packed into each row. These limits count input tokens, separately from valid supervision
tokens in the loss denominator. There is no separate dataloader `token_budget` configuration option.

The loader scans buffered candidates in order. A candidate that fits the current row is selected; one that
does not fit is retained while the scan continues. Selection repeats for the next row. With a 1024-token row
limit and candidate lengths `600, 300, 700, 200`, the first row contains `600+300=900` tokens and the second
contains `700+200=900`. Rows need not fill exactly. The loader neither sorts by length nor splits samples
to fill gaps. The preceding transform chunks long source records into model windows; a model sample still
exceeding the row limit is skipped by the candidate buffer, rather than emitted as an oversized forward.

`min_buffered_samples` sets the minimum candidate pool, not the number of samples per forward. Normally,
both that threshold and a total of `batch_size * max_seq_len` buffered tokens must be reached before batching.
At finite source exhaustion, the remaining candidates are drained. Evaluation internally sets `repeat=False`
and `drop_last=False`, so it never restarts the source and keeps a final batch with fewer than `batch_size` rows.

`TextPackingCollator` pads the rows to `[B, T]`. `cu_seq_lens` preserves real-sample and padding boundaries
in flattened coordinates. The default `dataloader.collate_fn.pad_to_length: true` pads each row to
`max_seq_len`; set it to `false` to pad only to the aligned longest row in that batch. This option is a boolean,
not a length integer. Padding labels use `IGNORE_INDEX` and contribute neither valid tokens nor real samples.
A forward may still contain a variable number of model samples, so `max_batches` is not a fixed sample count.

### Metrics and statistical meaning

The built-in metrics are `LossMetric` and `PerplexityMetric`, with default output names
`loss` and `perplexity`. Configure both in one evaluation to obtain both values. The
report also contains sample/token counts, forward rounds, elapsed time and status.

```text
loss = sum of valid-token losses / number of valid tokens
PPL = exp(global mean NLL)
```

For example, batches with 10 and 90 valid tokens and mean losses of 2 and 1 produce
`(10 × 2 + 90 × 1) / 100 = 1.1`, not the unweighted batch mean of `1.5`.

Statistics accumulate numerators and denominators before reduction, rather than
averaging batch or rank means. Built-in loss/PPL and sample counts share one numerical
reduction after exchanging schemas and error status. Repeated `compute()` calls do
not reduce again. CPU/CUDA accumulation uses FP64. NPU accumulation uses compensated
FP32 sums to avoid precision loss in torch_npu's FP64 cast fallback. Sample counts remain
integer-valued on device. Communication uses FP32 high/low pairs for HCCL compatibility;
the final components are combined in CPU FP64 after reduction. This keeps memory bounded
without synchronizing each batch to the host. Compensation limits local summation error;
the collective still sums each channel in FP32 and does not provide exact FP64 arithmetic.

Loss modules declare `loss_normalization` as `token_mean`, `sum` or `global_mean`.
Already-reduced `global_mean` values are not accumulated again.
`LossStatistics.is_lm_nll` is a boolean: only a pure language-model NLL should declare
`True` so that PPL may exponentiate it. Other objectives, including a loss with auxiliary
terms mixed in, keep `False` and can still be reported as loss. A loss module may declare
`statistic_is_lm_nll` as a mapping or callable of the loss key. The chunked causal-LM
loss reports one local token mean; when the model folds a router auxiliary term with
a nonzero coefficient into it, it declares `foundation` as `False`, so PPL is refused.
An absent or zero auxiliary coefficient preserves the pure NLL and its perplexity.
Fully masked batches contribute zero weight and do not propagate empty-cross-entropy
NaNs to the report.

### Custom metrics

`evaluation.metrics` accepts importable
[`Metric`](../../../hyper_parallel/evaluation/metrics/base.py) class targets, for example
`_target_: my_project.metrics.CustomMetric`. The lifecycle is:

```text
reset() → update(statistics) for each round → synchronize(context, device) → compute()
```

`update()` receives named `LossStatistics` with a numerator, denominator and
`is_lm_nll`, not logits, labels or generated text. `compute()` returns a flat
`{"metric_name": value}` mapping and reads results without another collective.
Metric output names must be distinct.

For a transformation of an existing loss, subclass `LossMetric` and override only
`compute()`. For example, dividing pure NLL by `ln(2)` gives bits per token and still
requires checking the statistic's `is_lm_nll`. Subclasses share the built-in reduction
while they inherit both `update` and `synchronize` unchanged. Overriding either method
keeps their own accumulation and synchronization. More general metrics can implement
all four `Metric` lifecycle methods. A custom metric may explicitly return `True` from
`supports_shared_reduction` and implement `set_reduced_statistics` when the raw shared
statistics alone are sufficient.

Accuracy, F1, BLEU and ROUGE are not built in and cannot be enabled just by adding a
metric target. Token accuracy needs a step that also produces correct-token and
valid-token counts; text metrics need generation and scoring. The underlying
`Evaluator` accepts a custom step, but `TextTrainer.evaluate()` currently constructs
`LossEvalStep` with no YAML setting to replace it. Such extensions need both the
step's data production and a corresponding Trainer-side integration.

## Boundaries

`evaluation/` does not import Trainer. Trainer wraps existing data dependencies in
`TrainerEvaluationData`, then passes model, data and loss objects to the public `evaluate()` function.
The default `LossEvalStep` lives in the evaluation package and holds only explicit dependencies.
`Evaluator` calls the injected step and aggregates its statistics. Python objects and YAML/CLI tasks
therefore share one execution path. Loss evaluation does not call `infer.generate`.
Trainer uses explicit train/eval branches, reusing existing components and omitting training-only state for evaluation.

## Validation entry points

```bash
pytest -q tests/ut/evaluation
pytest -q tests/torch/evaluation/test_eval_e2e.py
```

System tests use real two-layer randomly initialized FP32 models and synthetic data. They do not establish
coverage for full-size models, BF16, quantization or replacement-operator combinations. System tests require
the matching device/backend; CPU tests cannot replace NPU acceptance.
