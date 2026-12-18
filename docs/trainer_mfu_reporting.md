# Trainer MFU reporting

Per-step model-FLOPs utilization for a whole training job, under the PaLM
convention. The configuration is `training.mfu`
([`MfuConfig`](../hyper_parallel/trainer/config/training.py)); the reporting runs
inside [`EnvironMeterCallback`](../hyper_parallel/trainer/callbacks/environ_meter_callback.py),
and the formula and parameter counting live in
[`model_flops.py`](../hyper_parallel/trainer/runtime/model_flops.py). Numbers
below are format examples.

## Turning it on

```yaml
training:
  mfu:
    enabled: true
    peak_tflops_per_device: 400       # dense device peak for the training precision
    hfu_extra_tflops_per_step: null   # declared extra executed work per device per step
    target_mfu_percent: null
    target_hfu_percent: null
    target_tokens_per_s_per_device: null
    target_step_time_s: null
```

`enabled` on its own reports achieved model TFLOPs per device. The utilization
percentages need `peak_tflops_per_device`: no peak is ever assumed, because the
dense peak depends on the device and on the training precision.

## What it logs

| Metric | Meaning | Requires |
| ------ | ------- | -------- |
| `performance/model_tflops_per_device` | achieved model TFLOPs per device | `enabled` |
| `performance/tokens_per_s_per_device` | model-input tokens per second per device | `enabled` |
| `performance/mfu_percent` | model FLOPs over device peak | the peak |
| `performance/hfu_percent` | executed FLOPs over device peak | the peak, and full recompute or a declared extra term |

The metrics join `step_env_metrics`, so the logging callback and the monitor
backends carry them with the other step metrics; see
[monitor usage](trainer_monitor_usage.md) for where step metrics surface.

Three log lines come with them, all on rank 0: at training start, the active
matmul parameters per token `N`, the softmax-attention and delta-rule layer
counts, the peak and what HFU includes; at the first measured step, the
sequence length and the model FLOPs per token; at training end, one summary line
per configured target.

## Convention

Model FLOPs per trained token are `6 * N` plus, for every softmax-attention
layer, `12 * H * Q * T` (forward and backward), and three times the forward
recurrence of every delta-rule layer.

- `N` counts the matmul parameters a single token activates. Routed experts
  count at `top_k / num_experts`, shared experts in full, and embeddings are
  excluded unless they are tied to the output head. Parameters under a vision
  encoder are excluded from the decoder count and reported separately.
- The token count is every input position the model processed, prompt tokens
  included and padding excluded, reduced over DP and CP so context-parallel
  shards rejoin whole sequences. The attention sequence length is that count
  divided by the samples in the step.
- Under pipeline parallelism each stage's parameter count is gathered once and
  divided by the ranks per stage.
- MFU excludes recomputation. HFU adds the replayed decoder forward when
  `activation_checkpoint.mode` is `full`, plus `hfu_extra_tflops_per_step`,
  which is an operator-derived per-device estimate of other executed work per
  step — optimizer Newton–Schulz iterations, router fix-ups, selective
  recompute. Record where that number came from wherever the run is reported.

## When it reports nothing

If the model holds a shape the counter cannot resolve exactly — multi-token
prediction layers, routed experts without a top-k or expert count in the model
config, an attention geometry it cannot read — rank 0 logs
`PaLM MFU reporting is disabled: <reasons>` and no utilization metric appears.
The reporting never guesses a parameter count.

A non-positive peak, a non-positive target or extra term, a utilization target
without a peak, and an HFU target that could never be measured are rejected at
training start rather than at the first step.

## Targets

A target turns an acceptance requirement into a verdict. Utilizations and
throughput are met at or above their target, step time at or below. Every
logged step is judged, and the training-end summary states each target's mean,
its met-step count and its verdict.

## Tests

[`test_model_flops.py`](../tests/ut/trainer/test_model_flops.py) covers the
formula and the parameter counting;
[`test_environ_meter_callback.py`](../tests/ut/trainer/test_environ_meter_callback.py)
covers the reported metrics, the disabled paths and the target verdicts.
