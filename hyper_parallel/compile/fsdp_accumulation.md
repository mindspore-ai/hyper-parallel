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
external data. Of the 45 cases, 16 cover the basic training matrix and four check gradients filled through a view
in a custom backward. Both immediate writeback and delayed accumulation must
observe the last write before reduction. These cases also compare tied weights,
frozen and unused weights, FP32 main gradients for BF16 weights, and SGD
momentum across two updates against an independent reference.

Eight cases return the saved weight or a forward view directly from the
backward of the sole root loss `sum(w²)/2`. With forward resharding the
backward reads the regathered weight, accumulates once per parameter and
feeds that result to the final reduction. Both windows check retention,
resharding, gradient clearing and cache release for M=1 and M=2.
Two more cases exercise an explicit `_unsafe_view` and its use as the
read-only operand of `ones_like(w).add_(view)`. Only the temporary is written.
Two further cases add one through a sibling `_unsafe_view` of the gathered
weight using `view.add_(1.0)` or `torch._foreach_add_([view], 1.0)`.
Three cases apply `unsafe_split`, `unsafe_split_with_sizes` or `lift` to
`_unsafe_view` and check that backward reads the regathered storage.
Six cases check storage lifetimes. In-place `temp.set_(w)` keeps the source
live through backward without repeating the binding. Functional `aten.set.source_Tensor`
shares the source storage and is rebuilt from the backward gather. A slice saved
after computing the loss must be created before release and rebuilt for backward.
Two cases register independent sharded parameters in opposite orders. Functional
`set(a, w)` also reads `a` before binding to `w`. The pass schedules forward
storage releases after rebuilding all saved views so this read uses either a
live forward gather or a fresh backward gather. With loss `a.sum() + (temp * w).sum()`
and a detached binding, the two losses are 6 and 4.125. The gradient of each
element of `a` is 2 in both windows, giving 0.75 then 0.5 after SGD.
A third two-parameter case returns the saved binding as the gradient and computes
`aux = a[:].square().sum()` after the root loss. The gather stays live through
the last read across both phases. The losses are 5 and 3.5625 and the metrics
are 4 and 2.25. Independent collectives can overlap. Each wait must match its
launch and precede consumption in the scheduled graph.
Four cases return a weight view as the loss or a named metric at M=1 and M=2.

The two-rank HCCL test runs 18 cases with delayed synchronization and both
reshard flags enabled. It runs the saved weight and thirteen view cases at M=2,
plus the four output view cases at their respective microbatch counts. From all ones, SGD with learning rate 0.125 should see
gradient shards of 2 and 1.5 and yield weights of 0.75 and 0.5625 for
the saved weight and view. The late slice gives losses of 1 and 0.5625.
With a detached temporary rebound to the weight, the losses are 2 and 1.125
and only the weight operand contributes a gradient.
The temporary write in the read-only operand case must execute once per
microbatch, giving gradients of 6 and 3 and weights of 0.25 and −0.125.
The sibling write must run once per microbatch. Backward reads the modified
storage after a single forward gather and wait. The two windows should yield
losses of 4 and 2.25, gradient shards of 4 and 3, and weights of 0.5 and 0.125.

V4.1 text training defaults to eight Ascend ranks with HCCL. Only the two
text launchers accept `NPROC_PER_NODE=4` for a four-rank run. TP2/SP, EP2
and the microbatch count M stay fixed. DP and EDP shard degrees drop from
4 to 2 and the global batch size changes from 4×M to 2×M.
The accumulation test generates packed data and compares isolated eager and
graph runs, including the second update. Starting with the first execution
after capture, the test checks launches and waits by group, shape and dtype.
It compares both windows against the default run for the same microbatch count.
Reported times include diagnostics.

```bash
python -m pytest -q tests/ut/compile/test_compiler.py tests/ut/compile/test_fsdp_pass.py tests/ut/trainer/test_fsdp_gradient_sync.py
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/torch/compile/_test_fsdp_gradient_accumulation.py
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_fsdp_saved_weight_training
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_graph_training
python -m pytest -q -s tests/torch/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_fsdp_gradient_accumulation
```
