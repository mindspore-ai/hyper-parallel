# Microbatch accumulation in the FSDP joint graph

[简体中文](fsdp_accumulation.zh.md)

Use the [DeepSeek V4.1 recipe](examples/dsv41_graph/train_demo_graph_muon.yaml)
with PP=1, CP=1, the joint FX backend, TP=2 and four data ranks. With one row
per microbatch, global batch sizes 4 and 8 give one and two microbatches
per update. Keep Trainer's token normalization and optimizer step unchanged.

| `fsdp_config` | Default (`true`) | Explicit `false` |
| --- | --- | --- |
| `requires_grad_sync` | Reduce each microbatch and add the rounded shard to optimizer storage. HSDP replica timing follows Trainer. | Sum full local gradients in reduction dtype. Scale, pad and reduce once on the final microbatch. |
| `reshard_after_backward` | Follow the configured forward reshard policy and gather again next microbatch. | Keep gathered compute weights through forward, backward and subsequent replays. This overrides forward resharding for the window. |

The switches are independent. To minimize FSDP communication, merge these
fields into the existing recipe, keeping the shard degrees.

```yaml
fsdp_config:
  requires_grad_sync: false
  reshard_after_backward: false
  mix_precision:
    reduce_dtype: float32
```

Budget device memory for full gradients and/or full gathered parameters.
Delayed reduction changes rounding order and can change training results.
With BF16 storage, each synchronized contribution rounds to BF16 before
addition by default. With `optimizer.fp32_main_params`, each `main_grad`
keeps its parameter's reduction dtype, including BF16 overrides in
`fsdp_config.mix_precision.custom_params`. Unused weights keep
missing gradients. The joint graph returns the loss and named metrics only.
The new policies require non-pipeline FSDP FX. PP, Inductor and ACLGraph
retain their existing default paths and reject these opt-ins.

Trainer supplies the window. Direct callers must call
`compiler.set_microbatch(i, count)` before each `forward_backward` in
zero-based order on every rank. Without scheduling, each call is a single
microbatch. Keep parameters fixed within a window. Update and clear optimizer
gradients only after its last call. Index zero discards unfinished internal
state. Clear optimizer gradients separately when abandoning a step.
Use identical input trees, devices, dtypes and static layouts on replay.
Dynamic dimensions must satisfy the original guards. Usage of each parameter
must stay fixed across replays and ranks in its reduction group.

## Reproduction

Run from the editable checkout. The CPU worker uses two Gloo ranks and no
external data. Four of its 20 cases check gradients filled through a view
in a custom backward. Both immediate writeback and delayed accumulation must
observe the last write before reduction. These cases also compare tied weights,
frozen and unused weights, FP32 main gradients for BF16 weights, and SGD
momentum across two updates against an independent reference.

The eight-rank tests require Ascend, HCCL and the V4.1 runtime.
The accumulation test generates packed data and compares isolated eager and
graph runs, including the second update. Starting with the first execution
after capture, the test checks launches and waits by group, shape and dtype.
It compares both windows against the default run for the same microbatch count.
Reported times include diagnostics.

```bash
python -m pytest -q tests/ut/compile/test_compiler.py tests/ut/compile/test_fsdp_pass.py tests/ut/trainer/test_fsdp_gradient_sync.py
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/torch/compile/_test_fsdp_gradient_accumulation.py
python -m pytest -q tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_graph_training
python -m pytest -q tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_fsdp_gradient_accumulation
```

Local CPU unit tests passed. The original 16 Gloo cases passed on both ranks
at `b202b9fdf1059034e855cbe048b250cc7a775a02`. The expanded 20-case worker
still requires a two-rank run.
Eight-rank NPU training, peak memory and performance remain **BLOCKED** pending
hardware validation. CPU checks cannot establish NPU parity or throughput.
