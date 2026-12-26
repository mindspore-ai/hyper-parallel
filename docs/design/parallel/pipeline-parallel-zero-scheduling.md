# Pipeline Parallel ZeRO Scheduling

Pipeline parallelism (PP) uses HSDP module policies to control full-parameter residency and gradient synchronization
across microbatches. Unit hooks gather parameters on demand. The schedule can leave gradient reductions in flight
across stages and microbatches, including split input-gradient and weight-gradient backward (dX/dW).
[RFC #1105](https://github.com/mindspore-ai/hyper-parallel/issues/1105),
[implementation PR #1571](https://github.com/mindspore-ai/hyper-parallel/pull/1571).

## Residency and gradient synchronization

Call `fully_shard()`, materialize each local chunk, and configure its module setters and prefetch targets before
constructing `PipelineStage` and the schedule. The three flags apply recursively by default. Use `recurse=False` to
configure a single HSDP unit. A unit is one scheduler and its parameters, including modules wrapped together by
`fully_shard([...])`. [Pipeline guide](../../guide/pipeline_parallel.md),
[configuration decision](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6784962901).

| Policy | `set_reshard_after_forward` | `set_reshard_after_backward` | `set_requires_gradient_sync` |
| --- | --- | --- | --- |
| ZeRO1 | `False` | `False` | `False` |
| ZeRO2 | `False` | `False` | `True` |
| ZeRO3 | `True` | `True` | `True` |
| Rebuild on use and synchronize at the end | `True` | `True` | `False` |

Each reshard flag releases full parameters after the corresponding use. Pending dW graphs and callback retention can
extend their lifetime. With gradient sync enabled, full backward or dW submits ReduceScatter (RS) when weight
gradients are ready. With sync disabled, it accumulates full gradients until the final backward. Earlier backwards
disable replica AllReduce (AR). When only one microbatch's backward remains, the schedule forces gradient sync and
replica AR for its full backward or dW, keeping the configured reshard policy.
[Stage entry points](../../../hyper_parallel/core/pipeline_parallel/_stage.py).

A stage can contain nested or list-wrapped HSDP units beneath a managed or ordinary root. Traverse the full tree and
deduplicate schedulers. Each stage needs independent schedulers, parameter wrappers, and mutable storage. Tied
weights across stages use distinct copies and the existing pipeline gradient synchronization.
[Stage structure review](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6680111509).

## Backward and deferred reductions

| Stage entry point | Parameter and reduction behavior |
| --- | --- |
| `forward_one_chunk()` | Module hooks gather full parameters on demand. Record the original full parameter objects used by the graph and cache outputs before starting the boundary send. |
| `backward_one_chunk()` | Full autograd triggers each unit's `post_backward()`. Submit RS at the gradient-ready boundary and let the root's final reduction stay in flight. |
| `backward_input_one_chunk()` | Run `stage_backward_input()` with reductions, gradient writeback, and resharding suppressed. Retain the full parameters and graph resources needed by the paired dW. |
| `backward_weight_one_chunk()` | Run `stage_backward_weight()` in the saved parameter-group order. Its autograd path reaches weight leaves directly, bypassing HSDP's input-side post-backward hook. Once all weight gradients are ready, consume old work and submit the new batch of reductions. Release the paired cache and record completion once. |

The first stage uses full backward. On another stage with no differentiable input, the paired weight step runs one
full backward from the retained graph. Lazy initialization and subsequent AllGathers preserve the full parameter
identities referenced by pending dW graphs.
[Split-backward review](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6703744260),
[HSDP scheduler](../../../hyper_parallel/core/fully_shard/hsdp_scheduler.py).

One `FSDPCommController` per schedule tracks each stage's original HSDP context, saved settings, completed
microbatches, pending dX/dW pairs, and pending reduction tail. During a PP run, `defer_grad_finalize` lets the root
callback finish autograd and recompute bookkeeping while the schedule owns the gradient waits and writeback.
Standalone HSDP finalizes at its root callback.
[Controller](../../../hyper_parallel/core/pipeline_parallel/fsdp_comm_controller.py).

| Controller method | Action |
| --- | --- |
| `reduce_dw_gradients(stage_index)` | Consume the prior RS batch and submit all ready RS operations consecutively after dW. The new batch stays in flight until a later dependency. |
| `flush_reduce_scatter(stage_index)` | Consume the originating stage's submitted RS work and issue the ready replica AR operations. |
| `wait_all_reduce(stage_index)` | Wait for the already submitted AR operations before splitting their results. |

The landed schedule temporarily hands off a pending tail across an eligible compute step that cannot reduce
gradients for its owner. After that step, it restores the queues to the original context, drains them, and applies
the gradients. A same-owner gradient-producing step can consume the old tail at its own dependency. Replica group
membership and reduction operation are fixed at submission.
[Landed scheduler](../../../hyper_parallel/core/pipeline_parallel/scheduler.py),
[merged commit](https://github.com/mindspore-ai/hyper-parallel/commit/47d0404bd6a2c312673d993cf8a6ab305ef883e7).

## Gradient ownership and finalization

At RS submission, transfer the input to the parameter's communication slot and clear the source full-gradient slot.
Wait before reading the old result, freeing its input, or reusing its slot. The transferred input can outlive a
later microbatch's gradient production. The legacy wait path in the figure also clears the later gradient, whether
it was written to `.grad` or the accumulation slot. The fix limits cleanup to the consumed communication work.
[Original gradient-loss figure](https://github.com/user-attachments/assets/0776fe23-ffc3-423f-b127-65aebc594f54),
[parameter slots](../../../hyper_parallel/core/fully_shard/hsdp_param.py),
[reduction state](../../../hyper_parallel/core/fully_shard/hsdp_state.py).

```mermaid
stateDiagram-v2
    state "Microbatch 0 produces g0" as First
    First: .grad = g0
    state "Submit ReduceScatter and defer the root wait" as Submit
    Submit: _grad = g0
    Submit: .grad = None
    state "Microbatch 1 produces g1" as Next
    Next: _grad = g0
    Next: .grad = g1
    state "Wait for old work and release its input" as Drain
    Drain: _grad = None
    Drain: .grad = g1
    state "Legacy cleanup discards g1" as Loss
    Loss: .grad = None
    First --> Submit
    Submit --> Next
    Next --> Drain
    Drain --> Loss: Legacy path
```

At step end, check every backward completion and dW pairing and release callback holds. Drain old slots before
submitting remaining reductions, consume RS, and wait for dependent replica AR. Apply source-layout TP reductions
and write back optimizer gradients, return parameters to stable shards, and restore the saved settings. Finish
shared-parameter gradient synchronization and P2P before optimizer or checkpoint operations. Propagate
initialization, compute, or communication failures to the caller.
[Finalization](../../../hyper_parallel/core/pipeline_parallel/fsdp_comm_controller.py),
[failure handling review](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6702272141).

The design calls for an earlier sharded gradient with no final full gradient to go directly to replica AR, or to the
optimizer with one replica, using the usual dtype, SUM or AVG, and one-time scaling. The archive snapshot's final
submission selects parameters with full gradients or full-gradient accumulation. Final delivery of a historical
shard-only contribution with multiple replicas remains open.
[Archive snapshot](https://github.com/mindspore-ai/hyper-parallel/commit/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8),
[gradient selection](../../../hyper_parallel/core/fully_shard/hsdp_state.py).

## Communication overlap cases

These are dependency windows to check in device traces. Record the stage, microbatch, unit, collective submission
and wait, and computation interval. [RFC timelines](https://github.com/mindspore-ai/hyper-parallel/issues/1105),
[OverlapBF timing clarification](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6813242120).

| Case | Submission and overlap window | Consumption to verify |
| --- | --- | --- |
| Forward AllGather prefetch | A forward pre-hook launches the next unit's AllGather using `set_modules_to_forward_prefetch()`. The current unit computes while it runs. | Wait before the next unit reads full parameters. |
| Backward AllGather prefetch | A backward pre-hook uses `set_modules_to_backward_prefetch()` during full backward or dX. The paired dW reuses the retained weights. | Wait before the next unit's backward reads full parameters. |
| RS within full backward | One unit submits from `post_backward()` when its gradient is ready. The next unit computes backward while RS runs. | Consume old work at the next gradient-ready hook, before submitting new work to the same slot. |
| Root RS across backwards | The earlier root returns with the final RS pending. The next microbatch can begin backward. | Wait at its first gradient-ready dependency and preserve the new gradient. |
| RS with the same stage's next forward | OverlapBF runs backward then forward on the same tree. Retain the first unit needed by forward to avoid an intervening AllGather. | The retained unit's forward can run while the old RS is pending. |
| RS after split dW | dX can overlap another stage's forward. Once the later dW completes, submit its RS batch. Later forward, dX, dW compute, or P2P can overlap the batch. | Consume the old batch after the next whole dW computation, at a full backward's first gradient-ready hook, or at the schedule's tail handoff boundary. |
| RS across local stages | An outgoing stage leaves a tail while a different stage computes using its own HSDP context. | Restore and consume the tail in the originating stage's context. |
| Replica AR during final sync | RS completion makes the prior unit eligible for AR. A later unit's backward can overlap that AR and the current unit's RS. | Wait for AR before splitting the buffer and writing gradients back. |

For custom `OverlapBF`, enable `overlap_b_f` and register the callback for `MetaStepType.OVERLAP_B_F`. Use
`retained_backward_units` for same-stage reuse. With distinct stages and resident parameters,
`CommComputeOverlap.run()` can execute forward and backward concurrently. The callback preserves P2P dependencies,
orders collective submission consistently on all participating ranks, establishes events across streams, and joins
both paths before it returns. With `enable_dxdw_split=True`, eligible dX runs in the container and dW runs in a
later step. [OverlapBF guide and callback example](../../guide/pipeline_parallel_overlap_b_f.md).

## Scope and evidence

The managed path covers `ScheduleGPipe`, `Schedule1F1B`, and `ScheduleInterleaved1F1B` with eager PyTorch,
`comm_fusion=False`, and device-resident parameters and optimizer state. It covers non-reentrant recompute and
requires backward execution for managed stages. Ordinary PP retains activation swap, with swap actions placed at
compute and P2P container boundaries and activation reads gated by the swap-in wait. MPipe requires ordinary stages
at the archive baseline. [Pipeline swap](../../../hyper_parallel/core/pipeline_parallel/pipeline_swap.py),
[MPipe schedule](../../../hyper_parallel/core/pipeline_parallel/mpipe/schedule.py).

The RFC specifies parity of losses, gradients, and updates for PP2/HSDP(2,2) with interleaving, split backward,
recompute, and OverlapBF, and for PP4/HSDP(1,2) with 1F1B or GPipe. It also calls for PP/HSDP/TP and ordinary PP
regressions and steady-state timing and peak allocated and reserved memory on Ascend and NVIDIA. The complete device
trace and performance matrix remains open.
[Stage tests](../../../tests/ut/core/pipeline_parallel/test_fsdp_stage.py),
[composition tests](../../../tests/torch/pipeline_parallel/test_pp_composite.py),
[TP composition tests](../../../tests/torch/pipeline_parallel/test_pp_fsdp_tp_composite.py).

A standalone HSDP reproduction at `5cde7c54` used Python 3.12.14 and Torch 2.12.0+cpu with four CPU/Gloo ranks, a
row-major 2×2 mesh, FP32 main gradients, and SUM. The parameter `early` participated only in microbatch 0. That
microbatch reduced shards with replica AR disabled, and microbatch 1 re-enabled AR. Its reference full gradient has
rows `[10, 4, 10, 8]`, each repeated across four columns. All four ranks instead reported `early.main_grad=None` and
retained partials.
[Evidence comment](https://github.com/mindspore-ai/hyper-parallel/issues/1105#issuecomment-6516038348),
[issue #1368](https://github.com/mindspore-ai/hyper-parallel/issues/1368),
[pinned results and reproduction commands](https://github.com/xingleixu123/hyper-parallel/tree/81e94a7b5349e603b12244f35a417718b074592f/docs/validation/hp-hsdp-partial-20261030).

| Standalone scheduler | Fusion off | Fusion on |
| --- | --- | --- |
| Baseline | 8/16 passed | 8/16 passed |
| [Draft full-no-sync patch #1369](https://github.com/mindspore-ai/hyper-parallel/pull/1369) | 12/16 passed | 12/16 passed |

The draft repaired full-no-sync cases. The shard-only case still failed with either fusion setting. The reproduction
covers standalone CPU HSDP, and an equivalent PP run on device remains open.
