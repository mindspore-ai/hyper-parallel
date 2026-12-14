---
name: distributed
description: Rules for distributed system code (DTensor, collectives, stream sync, memory)
paths:
  - hyper_parallel/core/**
  - hyper_parallel/collectives/**
  - hyper_parallel/distributed/**
---

# Distributed Systems

## DTensor

- `is_partial()` is a **method**, not a property — always call with parentheses
- [Redistribution](../../hyper_parallel/core/dtensor/tensor_redistribution.py) can reduce a partial
  directly into the target sharding on a matching mesh shape. Resolve partial state explicitly
  before changing mesh shape. The uneven export path has separate constraints.
- ReduceScatter must be ordered before AllReduce (see `core/dtensor/tensor_redistribution.py`)
- Use `SkipDTensorDispatch` context manager when operating on raw local tensors inside gradient hooks
- Distributed ops are registered via YAML in `core/shard/ops/yaml/`; implementations in `core/shard/ops/parallel_*.py`

## Collective Calling Conventions

The `platform/` abstraction is gone — these conventions now apply to direct Torch calls and to
the shared wrappers in `core/utils/communication.py` and `core/dtensor/_utils.py`. Stream
ordering, autograd correctness, and memory-lifetime requirements below still apply everywhere.

### `differentiable_*` vs eager collectives

- Code in `TensorRedistribution` and any forward/backward computation path **must** use the `differentiable_*` helpers, not the eager ones.
- Eager `dist.all_reduce` / `dist.reduce_scatter_tensor` are only for contexts outside autograd (e.g., parameter sync, buffer broadcast).
- When adding a new collective call, ask: "Does this tensor need gradients?" — if yes, use `differentiable_*`.

### `group` vs `group_info` parameter types

- Eager `torch.distributed` collectives take a process group directly.
- The `differentiable_*` helpers in `core/utils/communication.py` and `core/dtensor/_utils.py` take a **raw group**.
- `create_group()` (`core/dtensor/_utils.py`) returns a raw process group.
- When in doubt, read the wrapper signature before wiring a call.

## Stream Synchronization

- `async_op=True` handles must be waited via `handle.wait()` before accessing the output tensor
- `non_blocking=True` transfers execute asynchronously — destination tensor must not be read until stream completes
- Cross-stream dependencies require events: `event.record(stream_A)` then `event.wait(stream_B)` — CPU code order does NOT guarantee GPU execution order
- Follow the reduction waits in [HSDPStateV2](../../hyper_parallel/core/fully_shard/hsdp_state.py)
  before releasing or reusing communication buffers.
- Activation Swap: `launch_offload/launch_load` run on `copy_stream`; must `wait_offload/wait_load` before compute stream access

## Memory Management

- Use `resize_(0)` only after all views, saved tensors and asynchronous consumers have finished.
- Clear communication buffers (`clear_reduce_scatter_output()` / `clear_all_reduce_output()`) after consuming reduced gradients
- Clear a consumed source gradient only after its contribution has been accumulated or transferred.
- Prefer buffer reuse (`resize_`) over reallocation
- [SwapGroup](../../hyper_parallel/core/activation_memory/swap.py) holds a list of storages.
  On the normal path `wait_load()` clears it and releases CPU buffers with the load event.
  Check `SwapManager.abort_group()` on failure.
- [Pipeline stages](../../hyper_parallel/core/pipeline_parallel/_stage.py) clear receive buffers
  by microbatch index. `clear_cache()` clears all indices, including deferred weight-backward state.
  Preserve pending backward work until it is consumed.
