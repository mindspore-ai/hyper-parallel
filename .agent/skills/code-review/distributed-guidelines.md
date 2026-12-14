# Distributed System Guidelines

This document covers distributed system correctness for HyperParallel PR reviews
**with Bad/Good examples**.

**Hard-rule source of truth:** `.agent/rules/distributed.md` (shortlist also in
`.agent/rules/project-overview.md`). Do not treat this file as a second copy of
those bullets — when rules and examples disagree, **rules win**; fix this file.

As a top level principle, **missing stream synchronization is the leading root cause of memory stomping and stale data bugs**. Any change involving async operations, cross-stream access, or device transfers must be reviewed with extreme care.

As a reviewer, you MUST be paranoid about stream sync and memory lifecycle. These bugs are silent — they produce incorrect results without exceptions or crashes.

## Stream Synchronization

Canonical requirements: `.agent/rules/distributed.md` § Stream Synchronization.
Below: why it bites in review, plus Bad/Good patterns.

### The Core Problem

GPU operations execute asynchronously on streams. CPU code ordering does NOT guarantee GPU execution ordering across different streams. The only way to establish GPU-side ordering across streams is via events.

### Rules (summary — full text in `distributed.md`)

| Pattern | Requirement | Consequence of Violation |
|---------|-------------|--------------------------|
| `async_op=True` collective | `handle.wait()` before reading output | Stale or partial data |
| `non_blocking=True` transfer | Stream sync before reading destination | Reading uninitialized memory |
| Cross-stream tensor access | `event.record(src)` → `event.wait(dst)` | Memory stomping |
| Activation swap offload/load | `wait_offload/wait_load` before compute | Corrupted activations |

### Common Violations

#### 1. Missing handle.wait()

**Bad:**

```python
handle = all_gather(output, input, async_op=True)
# BUG: using output before wait
result = output.reshape(...)
```

**Good:**

```python
handle = all_gather(output, input, async_op=True)
handle.wait()  # GPU-side dependency via cudaStreamWaitEvent
result = output.reshape(...)
```

#### 2. non_blocking Without Sync

**Bad:**

```python
gpu_tensor = cpu_tensor.to(device, non_blocking=True)
# BUG: gpu_tensor may not be ready
loss = model(gpu_tensor)
```

**Good:**

```python
gpu_tensor = cpu_tensor.to(device, non_blocking=True)
torch.cuda.current_stream().synchronize()  # or use event wait
loss = model(gpu_tensor)
```

#### 3. Cross-Stream Access Without Event

**Bad:**

```python
with torch.cuda.stream(comm_stream):
    all_reduce(grad)
# BUG: default stream may read grad before comm_stream finishes
optimizer.step()
```

**Good:**

```python
with torch.cuda.stream(comm_stream):
    all_reduce(grad)
    event = torch.cuda.Event()
    event.record(comm_stream)
event.wait(torch.cuda.current_stream())
optimizer.step()
```

#### 4. Activation Swap Stream Mismatch

**Bad:**

```python
swap_group.launch_load()  # runs on copy_stream
# BUG: compute stream doesn't wait for copy_stream
output = layer(activation)
```

**Good:**

```python
swap_group.launch_load()
swap_group.wait_load()  # event wait: copy_stream → compute stream
output = layer(activation)
```

### HSDP gradient completion

Follow [HSDPStateV2.post_backward](../../../hyper_parallel/core/fully_shard/hsdp_state.py)
through the selected reduction path. Check the queues shared by
[HSDPSchedulerContext](../../../hyper_parallel/core/fully_shard/hsdp_scheduler.py).
The root backward hook normally calls `_finalize_gradients()`. When `defer_grad_finalize`
is set, trace completion in the pipeline schedule before allowing the optimizer to step.

## Memory Lifecycle

Canonical requirements: `.agent/rules/distributed.md` § Memory Management.
Below: why it bites in review, plus Bad/Good patterns.

### The Core Problem

Follow ownership across streams, saved tensors and views. Release storage after its last consumer.

### Patterns

| Pattern | When | How |
|---------|------|-----|
| Free device memory | After consuming all-gather output | Follow `HSDPParamV2.to_sharded()` for owned vs shared storage |
| Clear comm buffers | After consuming reduced gradients | `clear_reduce_scatter_output()` / `clear_all_reduce_output()` |
| Null grad references | After gradient consumed | `param.grad = None` |
| Reuse buffers | When buffer size is known | `resize_(expected_size)` instead of new allocation |
| Pipeline cleanup | On consumption | Release receive buffers by micro-batch and preserve pending backward state |
| Swap cleanup | After reload | Pass the load event to the host pool before reusing buffers |

### Common Leaks

#### 1. Missing Storage Free

Trace [HSDPParamV2.to_sharded](../../../hyper_parallel/core/fully_shard/hsdp_param.py).
The sharded parameter is reinstalled on all owning modules. When the unsharded buffer aliases
the shard, freeing it would destroy live data. Check the identity guard before
`free_unsharded_param()` and the extension release path.

#### 2. Stale Gradient Reference

**Bad:**

```python
reduced_grad = reduce_scatter(grad)
param.data -= lr * reduced_grad
# BUG: param.grad still points to old gradient tensor
```

**Good:**

```python
reduced_grad = reduce_scatter(grad)
param.data -= lr * reduced_grad
param.grad = None  # release reference
```

#### 3. Pipeline Buffer Accumulation

[Pipeline stages](../../../hyper_parallel/core/pipeline_parallel/_stage.py) release receive buffers by
micro-batch. `clear_cache()` also clears `_dw_cache` for every index.
Reproduce the failure with the [split-backward case](../../../tests/ut/core/pipeline_parallel/test_stage_backward.py).

**Bad:**

```python
stage.backward_input_one_chunk(0)
stage.clear_cache()
stage.backward_weight_one_chunk(0)  # pending weight state was discarded
```

**Good:**

```python
stage.backward_input_one_chunk(0)
stage.backward_weight_one_chunk(0)
```

#### 4. Activation Swap

[SwapGroup.wait_load](../../../hyper_parallel/core/activation_memory/swap.py) clears storage references
and calls `release_cpu_buffers(event=load_event)`. Verify that the pool respects the event before
reuse and check `SwapManager.abort_group()` on the failure path.

## Collective Calling Conventions

### Rules

1. **Autograd paths go through the `differentiable_*` helpers** — `differentiable_all_reduce`,
   `differentiable_reduce_scatter`, `differentiable_all_to_all_single(_async)`,
   `differentiable_variable_all_gather` in `core/dtensor/_utils.py` and
   `core/utils/communication.py`. Raw `dist.*` calls there drop the graph.
2. **Group arguments are process groups**, not rank lists — resolve once with
   `create_group(rank_list)` or `layout.get_comm_group_by_axis(dev_dim)`, then pass `group`
   down; no positional group juggling at the call site.
3. **Every collective needs its `wait()` on the async path** — an `async_op=True` work object
   that is never waited on both leaks and reorders.
4. **Bounds and shapes are settled before the call** — `torch.chunk` / `input_splits` must line
   up with `output_splits` on every rank, or the collective hangs rather than raising.

### Common Pitfalls

| Pitfall | Example | Fix |
|---------|---------|-----|
| Raw collective on an autograd path | `dist.all_reduce(grad)` in a backward-reachable fn | `differentiable_all_reduce(grad, op, group)` |
| Dropped async handle | `dist.all_gather(..., async_op=True)` never waited | `work.wait()` for Work, `wait_async_tensor(tensor)` for an async tensor |
| Rank list where a group is expected | `all_reduce(x, [0, 1])` | `create_group([0, 1])` then pass the handle |
| Splits disagree across ranks | `input_splits` computed from local shape only | match each send count `input_splits_i[j]` to `output_splits_j[i]` |
| Sync in a hot path | `torch.npu.synchronize()` inside the step | sync only at the boundary that needs it |

## All-Reduce / Reduce-Scatter Example

**Canonical bullets:** `.agent/rules/distributed.md` § Collective Calling Conventions.
Compare [TensorRedistribution](../../../hyper_parallel/core/dtensor/tensor_redistribution.py) with the
[helper signature](../../../hyper_parallel/core/utils/communication.py).

**Bad:** a raw `dist.reduce_scatter_tensor` on a tensor that still needs gradients; or passing a
rank list where the helper expects an already-resolved process group.

**Good:**

```python
from hyper_parallel.core.dtensor._utils import differentiable_reduce_scatter


def _reduce_scatter_along_dev_dim_with_axis(x, axis, op, layout, dev_dim):
    dev_num = layout.mesh_shape[layout.alias_name.index(dev_dim)]
    group = layout.get_comm_group_by_axis(dev_dim)
    return differentiable_reduce_scatter(x, dev_num, axis, op, group)
```

## Review Checklist Summary

When reviewing a PR, ask these questions:

1. **Stream sync**: Does any tensor cross a stream boundary? Is there an event/wait?
2. **Memory lifecycle**: Is every intermediate buffer freed after consumption?
3. **Gradient cleanup**: Are grad references nulled after use?
4. **Collective semantics**: Is the autograd path on a `differentiable_*` helper? Is every async
   work object waited on? Does every send count match its peer's receive count?
5. **DTensor invariants**: Is `is_partial()` called correctly? Can this redistribution reduce directly to the target layout?
6. **Group plumbing**: Is the process group resolved once and threaded through, rather than
   re-created or passed as a rank list?
7. If still unsure about correctness, **flag it** — silent bugs are worse than false positives.
