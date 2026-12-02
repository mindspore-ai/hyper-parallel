# Activation Checkpoint Exclusion

Activation checkpoint exclusion runs selected modules or functions once in a PyTorch eager forward and reuses their
cached outputs during replay. Backward can recover saved inputs from upstream recomputation.

## Public interface

Wrap the expensive region with `checkpoint_exclude_wrapper` and place it inside `checkpoint` or `checkpoint_wrapper`.
`use_reentrant` selects the outer checkpoint mode and defaults to `False`.

```python
from hyper_parallel.core.activation_memory import checkpoint_exclude_wrapper, checkpoint_wrapper

block.mm = checkpoint_exclude_wrapper(block.mm)
block = checkpoint_wrapper(block, use_reentrant=True)
```

`checkpoint_exclude_wrapper(module, *, swap=False, group_swap=False, cpu_pool=None)` caches all excluded outputs in
both modes, replacing the earlier `save_output` option. With `swap=True`, the active swap group can offload eligible
cached outputs and internal activations. `group_swap` enables fused copies and `cpu_pool` supplies a pinned-memory
pool. Outside an active HyperParallel checkpoint, the wrapper calls the region directly. [Activation checkpoint guide](../../guide/activation_checkpoint.md#reentrant-checkpointing-and-excluded-regions),
[wrapper implementation](../../../hyper_parallel/core/activation_memory/wrapper.py),
[exclusion swap PR #1348](https://github.com/mindspore-ai/hyper-parallel/pull/1348)

## Saved-input rederivation

When a replayed LayerNorm feeds an excluded MatMul, MatMul's backward needs its input `y`. The old pack hook kept the
original `y` resident across forward and backward, even though replay regenerated it. Tensor-object tags also missed
views and local aliases of DTensor inputs. Both checkpoint modes now use storage-based matching.
[Source issue #1173 and baseline diagrams](https://github.com/mindspore-ai/hyper-parallel/issues/1173),
[PyTorch implementation PR #1237](https://github.com/mindspore-ai/hyper-parallel/pull/1237)

1. At wrapper entry, walk positional and keyword arguments, including nested containers. Record each eligible
   input's path, weak `untyped_storage()` identity, dtype, shape, stride, storage offset, and version. Use
   `to_local()` for DTensor inputs. Weak storage identity prevents false matches when a device address is reused.
2. The local `saved_tensors_hooks` pack hook tries an exact-object match first, then checks storage identity,
   dtype, version, and layout. For a non-exact alias, the input must be non-overlapping and dense and the saved
   view must fit its covered storage span. The recipe stores the view's shape, stride, and offset relative to the input.
3. On replay, resolve the argument path, validate the base layout and version, and bind the handle to a detached input or
   an `as_strided` view at `replay_storage_offset + relative_offset`. Replay can also bind an input supplied by an
   earlier excluded call's cached output. A zero-element dependency on the excluded outputs triggers non-reentrant
   replay before backward unpacks the handle.
4. The hook saves the actual tensor if the version or dtype differs, the view is out of span, storage is unusable, or
   backward needs a saved DTensor wrapper. Parameters and their views bypass both rederivation and swap.
   [Input recipes and replay cache](../../../hyper_parallel/core/activation_memory/checkpoint_exclude.py),
   [MindSpore reference issue #208](https://github.com/mindspore-ai/hyper-parallel/issues/208),
   [Meta remat view handling](https://github.com/meta-pytorch/remat/blob/main/torch_remat/_view.py)

```mermaid
flowchart TD
    A["Capture input paths, storage identity, and layout"] --> B["Pack saved tensor"]
    B --> C{"Exact input or safe view?"}
    C -- "No" --> D["Save tensor or use eligible swap fallback"]
    C -- "Yes" --> E["Store a handle with the input or view recipe"]
    E --> F["Bind handle to the replay input"]
    F --> G["Unpack rebuilt activation for backward"]
```

## Reentrant checkpointing and split backward

The outer reentrant forward runs under `no_grad`. It installs saved-tensor hooks only inside excluded regions, where
gradients are enabled to record the local tape. This limits per-operator host callbacks in workloads such as short
sequences with deep pipelines. Each checkpoint invocation owns its cache and consumes repeated calls to the same
wrapper in FIFO order. [Source issue #1172](https://github.com/mindspore-ai/hyper-parallel/issues/1172),
[Torch adaptation PR #67](https://github.com/mindspore-ai/hyper-parallel/pull/67)

```mermaid
flowchart LR
    A["Outer forward under no_grad"] --> B["Excluded region<br/>Enable gradients and local hooks"]
    B --> C["Record input recipes<br/>Save or swap other tensors"]
    B --> D["Cache outputs and local tape"]
    A --> E["Backward replay<br/>Rebuild inputs"]
    C --> F["Bind recipes and connect replay bridge"]
    D --> F
    E --> F
    F --> G["Local tape backward<br/>Parameter and input gradients"]
    G --> H["Outer checkpoint returns input gradients"]
```

The input boundary borrows activations during recording and retains only gradient edges and slots through a zero-element
root. `_ReplayBridge` connects the cached outputs to current inputs and calls the local tape during backward. Split
stages use deduplicated proxies for explicit parameters and keep closure-captured parameters on the tape.
[Input boundary and replay bridge](../../../hyper_parallel/core/activation_memory/reentrant_exclude.py)

| Backward phase | Gradient routing |
| --- | --- |
| Ordinary | The tape calls `torch.autograd.backward` to accumulate parameter gradients. The bridge reads input gradients from boundary slots. |
| Pipeline `dx` | `torch.autograd.grad(..., retain_graph=True)` targets the input edges and keeps the replay graph and tape per microbatch. |
| Pipeline `dw` | Differentiation targets stage parameters and each frame's zero-element `backward_trigger`, which also reaches frames with only closure-captured parameters. This phase accumulates parameter gradients and releases the retained graph. |

`ScheduleInterleaved1F1B(overlap_b_f=True, enable_dxdw_split=True)` shares a replay across both phases. The first stage
can use full backward. Reentrant split stages require stable parameter identities and reject FSDP/HSDP and `retain_backward_graph=True`. The outer reentrant checkpoint
rejects `policy_fn`, `swap_inputs`, `group_swap`, `cpu_pool`, nondefault `early_stop`, `debug`, `determinism_check`, and
`torch.compile`. Nested reentrant checkpoints, nested exclusion, and higher-order gradients are outside the accepted scope.
[Pipeline stage integration](../../../hyper_parallel/core/pipeline_parallel/_stage.py),
[reentrant checkpoint runtime](../../../hyper_parallel/core/activation_memory/reentrant_checkpoint.py),
[split backward design #205](https://github.com/mindspore-ai/hyper-parallel/issues/205),
[MindSpore reference PR #1392](https://github.com/mindspore-ai/hyper-parallel/pull/1392)

## RNG, swap, and resource lifetime

- Reentrant replay restores autocast and enters the `context_fn` replay context. With `preserve_rng_state=True`, the
  checkpoint restores CPU and initialized device RNG states, then advances them to each skipped call's cached exit state.
- Input recipes take precedence over swap. Wait for the device-to-host copy before freeing device storage and for
  the host-to-device copy before consuming tensors. Eligibility depends on the active group and protected aliases.
- Keep saved values through `dw`, including across the first unpack in `dx`. Isolate frames, cache entries, and swap
  groups by microbatch. Release the cache, bindings, and tape on completion, early stop, session clear, or failure.
  Keep in-flight buffers alive until their transfers finish.

## Verification

PyTorch tests cover exact inputs, views, fallback, and adjacent exclusions. The RMSNorm-to-MatMul test checks device
memory against legacy exclusion. Issue #1173 records an earlier MindSpore run that saved about 1.25 GiB over 20 layers
and reported an optimized-to-baseline time ratio near 0.9995.
[Unit tests](../../../tests/ut/core/activation_memory/test_checkpoint_exclude.py),
[memory test](../../../tests/torch/activation_memory/checkpoint_exclude.py),
[reported MindSpore measurements](https://github.com/mindspore-ai/hyper-parallel/issues/1173)

The reentrant RFC reports single-card caching and swap, swap plus split backward independently on each of two ranks
across microbatches, distributed split without swap on 2, 4, and 8 ranks, ordinary FSDP, and non-reentrant regressions.
Cross-rank pipeline overlap with swap, transfer failures, complex aliases, and model-level grouped matmul and
FlashAttention measurements remain open. [Ascend suite](../../../tests/torch/activation_memory/test_reentrant_exclude_suite.py),
[pipeline tests](../../../tests/torch/pipeline_parallel/test_reentrant_checkpoint.py)
