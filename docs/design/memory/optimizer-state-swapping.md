# Optimizer State Swapping

Optimizer state swapping keeps eligible state in pinned CPU memory between steps and stages it on device in batches.
The PyTorch design adds a Muon adapter for `momentum_buffer` to the shared runtime and reuses Muon's momentum,
Newton–Schulz, and parameter update algorithms.
[Source issue #1077](https://github.com/mindspore-ai/hyper-parallel/issues/1077),
[implementation PR #956](https://github.com/mindspore-ai/hyper-parallel/pull/956)

## Public interface

```python
from hyper_parallel.core.optimizer import Muon, SwapOptimizerConfig, swap_optimizer

optimizer = swap_optimizer(Muon(params), SwapOptimizerConfig(swap_times=8))
```

`swap_optimizer(optimizer, config=None)` and the `SwapOptimizer` facade dispatch by optimizer family. Wrap each
eligible leaf individually before creating a `ChainedOptimizer`.
[Public configuration and dispatch](../../../hyper_parallel/core/optimizer/swap_optimizer.py) · [AdamW state selection](../../../hyper_parallel/core/optimizer/swap_adam.py)

| Option | Default | Behavior |
| --- | --- | --- |
| `swap_times` | `16` | Positive target batch count, capped by the number of atomic update units. |
| `state_keys` | `None` | Defaults depend on the optimizer family. Muon supports `momentum_buffer`. AdamW supports `exp_avg` and `exp_avg_sq`, plus `max_exp_avg_sq` for AMSGrad. An omitted or empty selection uses the family defaults. |
| `min_numel` | `1024` | Nonnegative minimum local tensor size in elements. |
| `packed_swap` | `True` | Use packed transfers with two staging buffers. Set to `False` for per-tensor transfers. |

Call `step()` or `step(closure=None)`. The wrapper rejects a non-null closure or extra arguments and proxies `zero_grad()`.
The leaf's PyTorch step hooks run with swappable state off device. Muon preserves `post_update_fn` call boundaries and
rejects a custom `momentum_update_fn` because partitioning changes when it would run.
[Step-hook support PR #1570](https://github.com/mindspore-ai/hyper-parallel/pull/1570)

## State lifecycle and transfer overlap

Muon requires dense gradients. A swappable slot holds contiguous floating-point local state on an accelerator with
at least `min_numel` elements and storage size equal to its payload. Construction offloads eligible existing momentum.
The first update with a gradient initializes eligible new momentum on the host. HSDP keeps slots on owners and
discards stale non-owner state.
[Shared runtime](../../../hyper_parallel/core/optimizer/swap_optimizer_base.py)

### Order and partition updates

The Muon adapter emits local shape-grouped updates first, then HSDP assignments in assignment-batch and parameter-group
order. A sharded assignment is atomic. For unsharded assignments, ranks derive the same owner schedule and preserve
positions where a rank has no local update. Callbacks and broadcast launches stay at the original update boundaries.
Each step waits for outstanding parameter broadcasts before returning.
[Muon adapter](../../../hyper_parallel/core/optimizer/swap_muon.py)

Muon uses rank-independent logical state bytes to keep batch boundaries identical when local transfer sizes differ.
The runtime grows each contiguous batch toward the average remaining cost. It assigns zero-byte units weight one,
reserves one unit per later batch, and puts the remaining units in the final batch.

### Per-tensor transfers

For batch `n`, wait for its host-to-device copy (H2D) and the previous batch's device-to-host copy (D2H), then
release the previous batch's device storage. Prefetch batch `n + 1` before updating batch `n` and offload batch `n`
after compute. The copy stream serializes transfers. Drain the last offload at step completion and pending
transfers on failure. Between steps, a device tensor shell can remain with released storage.
[Prefetch rollback PR #1294](https://github.com/mindspore-ai/hyper-parallel/pull/1294)

```mermaid
---
config:
  gantt:
    displayMode: compact
    leftPadding: 128
---
gantt
    title PyTorch per-tensor swap optimizer pipeline
    dateFormat X
    axisFormat %S
    tickInterval 5second
    todayMarker off
    section Copy stream
    H2D 0 :h0, 0, 3s
    section Compute waits
    B0 ready :milestone, w0, after h0, 0s
    section Compute stream
    Update 0 :active, u0, after w0, 5s
    section Copy stream
    H2D 1 :h1, after w0, 3s
    D2H 0 :crit, d0, after h1 u0, 3s
    section Compute waits
    B1 ready :milestone, w1, after h1 d0, 0s
    section Compute stream
    Update 1 :active, u1, after w1, 5s
    section Copy stream
    H2D 2 :h2, after w1, 3s
    D2H 1 :crit, d1, after h2 u1, 3s
    section Compute waits
    B2 ready :milestone, w2, after h2 d1, 0s
    section Compute stream
    Update 2 :active, u2, after w2, 5s
    section Copy stream
    H2D 3 :h3, after w2, 3s
    D2H 2 :crit, d2, after h3 u2, 3s
    section Compute waits
    B3 ready :milestone, w3, after h3 d2, 0s
    section Compute stream
    Update 3 :active, u3, after w3, 5s
    section Copy stream
    D2H 3 :crit, d3, after d2 u3, 3s
    section Compute waits
    Drain :milestone, w4, after d3, 0s
```

![Original per-tensor swap timeline with four updates, serialized H2D and D2H copies, and gold lines marking compute-stream waits](https://github.com/user-attachments/assets/a7e5c934-1b92-40fe-9f7c-6b031e41c715)

### Packed transfers

Pack active slots into pinned host buffers by dtype and batch order. Inactive slots stay at the host tail, outside the
active copy ranges. Two device arenas alternate by batch parity. Prefetch batches 0 and 1 when present. Each update
waits for H2D and uses temporary staging views. The copy stream waits for compute, writes batch `n` back to the host,
then loads batch `n + 2` into the same arena while the other is in use. Rebind the old batch to CPU views before
activating the new device views. Drain transfers and release staging on completion or failure. Packed slots must
share a device and occur only once in the plan. The original timeline labels the compute blocks Adam to illustrate the shared runtime.

```mermaid
---
config:
  sequence:
    messageMargin: 18
    boxMargin: 10
---
sequenceDiagram
    participant S as Copy stream
    participant C as Compute stream

    S->>S: H2D B0 (staging S0)
    S-->>C: H2D B0 complete
    par Copy stream
        S->>S: H2D B1 (staging S1)
        S-->>C: H2D B1 complete
    and Compute stream
        C->>C: Update B0 (staging S0)
    end

    C-->>S: Update B0 complete
    par Copy stream
        S->>S: D2H B0 (staging S0)
        S->>S: H2D B2 (staging S0)
        S-->>C: H2D B2 complete
    and Compute stream
        C->>C: Update B1 (staging S1)
    end

    C-->>S: Update B1 complete
    par Copy stream
        S->>S: D2H B1 (staging S1)
        S->>S: H2D B3 (staging S1)
        S-->>C: H2D B3 complete
    and Compute stream
        C->>C: Update B2 (staging S0)
    end

    C-->>S: Update B2 complete
    par Copy stream
        S->>S: D2H B2 (staging S0)
        S->>S: H2D B4 (staging S0)
        S-->>C: H2D B4 complete
    and Compute stream
        C->>C: Update B3 (staging S1)
    end

    C-->>S: Update B3 complete
    par Copy stream
        S->>S: D2H B3 (staging S1)
    and Compute stream
        C->>C: Update B4 (staging S0)
    end

    C-->>S: Update B4 complete
    S->>S: D2H B4 (staging S0)
```

![Original packed swap timeline with five Adam updates, separate copy and compute streams, and alternating S0 and S1 staging buffers](https://github.com/user-attachments/assets/c799aca2-88ce-4f14-a37f-000f3be833b6)

## Compatibility and verification

### Parameter reset and checkpointing

- Call `reset_optimizer_parameters(new_to_old_param=None)` at an idle boundary after replacing parameters or changing
  layouts. The wrapper synchronizes CPU mirrors, rebinds parameter and shard metadata, and invalidates packing.
  A failed reset must succeed on retry before stepping or exporting state.
- `state_dict()` exports real CPU state with logical DTensor metadata. An HSDP export stages owner state for broadcast
  in bounded device buffers and returns the received values to CPU. A leaf reuses an outer chain checkpoint window
  when present so state is synchronized once before the live bindings are restored.
  [DTensor checkpoint metadata fix PR #1607](https://github.com/mindspore-ai/hyper-parallel/pull/1607)
- `load_state_dict()` delegates ordinary state and hyperparameters to the base optimizer and restores eligible
  tensors into CPU mirrors. Owner state is staged on device when its next update needs it.

### Validation and measured trade-offs

The RFC reports parity with plain Muon for loss, parameters, and momentum at 1, 2, and 16 partitions, with HSDP
ordering checked for empty or uneven shards. Coverage includes packed and per-tensor checkpoint continuation on
eight-device HSDP (replicate 2, shard 4), local continuation, lazy momentum, FP32 main weights, mixed dtypes,
callbacks, and isolated Muon and AdamW leaves in a chain.
[Muon system tests](../../../tests/torch/swap_optimizer/test_swap_muon.py),
[Muon unit tests](../../../tests/ut/core/optimizer/test_swap_muon.py),
[reported scenarios](https://github.com/mindspore-ai/hyper-parallel/issues/1077)

The shared checkpoint suite uses two-rank Gloo with AdamW to verify DTensor metadata and Distributed Checkpoint
restoration to replicated and sharded layouts. [Optimizer checkpoint tests](../../../tests/torch/swap_optimizer/test_swap_optimizer_checkpoint.py)

The RFC benchmarks use eight devices and Qwen3-30B with microbatch size 1. GBS is global batch size. Timing cells
list no swap, per-tensor swap, and packed swap in order. The first A2 timing column uses unbound runs.
[Source benchmark results](https://github.com/mindspore-ai/hyper-parallel/issues/1077)

| Device and configuration | Peak GB, no swap → swap | Step time (s) | NUMA-bound step time (s) |
| --- | ---: | --- | --- |
| A5, GBS 8, DP 8, sequence 6144 | 79.46 → 72.20 | 1.600 / 1.870 / 1.716 | — |
| A5, GBS 8, DP 2, sequence 1024 | 75.22 → 61.84 | 3.900 / 4.087 / 3.998 | — |
| A2, GBS 32, DP 8, sequence 1024 | 46.58 → 42.80 | 3.471 / 3.700 / 3.769 | 3.456 / 3.627 / 3.514 |
| A2, GBS 8, DP 1, TP 2, CP 2, EP 2, sequence 128 | 13.52 → 11.02 | 2.103 / 2.562 / 2.332 | 2.090 / 2.247 / 2.209 |

Both modes reduced peak memory by 8.1–18.5%. Packing shortened step time relative to per-tensor swap in five of six comparisons.
