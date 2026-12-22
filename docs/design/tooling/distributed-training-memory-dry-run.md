# Distributed Training Memory Dry Run

Dry run estimates a rank's peak logical device memory and attributes allocations to Python
call sites. It reuses `TextTrainer.train()` for loss aggregation, backward, microbatch
synchronization, resharding, clipping, and optimizer updates. Fake execution skips weight
reads and physical accelerator allocations and produces a PyTorch MemoryViz-compatible snapshot. [Design issue #610](https://github.com/mindspore-ai/hyper-parallel/issues/610) · [Implementation PR #102](https://github.com/mindspore-ai/hyper-parallel/pull/102)

## Launch and configuration

Launch the intended training world size with the ordinary recipe and a `dry_run` section.

```bash
torchrun --standalone --nproc_per_node=8 -m hyper_parallel.tools.dryrun path/to/training.yaml
```

```yaml
dry_run:
  target_device: npu
  ranks: [0, 7]
  snapshot:
    path: outputs/dry_run
    stack_depth: 64
```

`target_device` accepts `npu` (default) and `cuda`. The default rank list is `[0]`. Rank
IDs must be unique global ranks within the launched world. Each selected rank writes
`rank_<rank>/memory.pickle` under the snapshot root. A null path keeps the snapshot in memory.
`stack_depth` accepts 0 to 256, with zero disabling stack capture. Step count follows
`training.train_iters` or `training.train_samples`. Two or more steps capture both lazy
optimizer-state initialization and subsequent use. [Dry-run configuration](../../../hyper_parallel/tools/dryrun/config.py)

## Runtime and dispatch

Only selected ranks build the model. The runtime uses the requested world size and rank
to initialize the PyTorch `fake` backend with an in-process `HashStore`. It requires an uninitialized
process group. `DistributedSetup` and `DeviceMesh` construct the configured topology, and collectives
preserve operand geometry without exchanging payloads. If the target guard or visible hardware is
unavailable, CPU FakeTensors retain the topology but can change backend-specific branches. [Dry-run runtime](../../../hyper_parallel/tools/dryrun/runtime.py)

The runner builds and shards on Meta. FakeTensor materialization exposes the simulated device
to optimizer grouping, collective staging, and offload logic. The regular DataLoader supplies
geometry and CPU loss token counts. The `get_batch` adapter mocks model tensor payloads.
[Dry-run runner](../../../hyper_parallel/tools/dryrun/runner.py) · [Batch adapter](../../../hyper_parallel/tools/dryrun/data_adapter.py)

```mermaid
flowchart TD
    Launch["Parse recipe and select global ranks"] --> Runtime["Set up fake groups and virtual device"]
    Runtime --> Model["Build and shard on Meta"]
    Model --> Materialize["Materialize FakeTensors and assemble Trainer"]
    Materialize --> Batch["Probe CPU token counts and mock the batch"]
    Batch --> Track["Seed the tracker with existing model and optimizer storages"]
    Track --> Train["Run training with operator and storage tracking"]
    Train --> Save["Return and optionally write a rank snapshot"]
```

The runner enters `FakeTensorMode` before `LogicalMemoryTracker`. Dispatch enters the most
recent mode first, so the tracker observes storages before and after the fake or Meta kernel.
DTensor dispatch and autograd retain their roles above these modes. Before `c10d` operations,
the tracker clears FakeTensor constants to prevent real collective execution during constant
propagation. A functional `wait_tensor` returns its input in fake mode to avoid counting
a second allocation. [Memory tracker](../../../hyper_parallel/tools/dryrun/memory_tracker.py)

```mermaid
sequenceDiagram
    participant D as DTensor dispatch and autograd
    participant L as LogicalMemoryTracker
    participant F as FakeTensorMode
    participant M as Meta or fake kernel
    D->>L: Dispatch a Torch operation
    L->>L: Observe input storages
    L->>F: Forward the operation
    F->>M: Infer output metadata
    M-->>F: Return shape, dtype, and layout
    F-->>L: Return the FakeTensor result
    L->>L: Observe new or changed storages
    L-->>D: Return the logical result
```

## Storage accounting and stream lifetime

The tracker accounts for `UntypedStorage`, including the local shard behind a DTensor. Views
share `int(storage._cdata)`. Fake and zero-byte storage can share a zero data pointer.
First observation of a positive-size storage records a stack, emits `segment_alloc` and
`alloc`, and updates live and peak bytes. Synthetic addresses start at `0xF00000000000`
and align to 512 bytes. The tracker hooks `UntypedStorage.resize_` because FSDP and swap can
change sizes outside dispatch. Storage release emits `free_requested`, `free_completed`,
and `segment_free`. A weak reference observes final release, and a zero-size entry
retains its identity for regrowth. [Memory tracker](../../../hyper_parallel/tools/dryrun/memory_tracker.py)

```mermaid
stateDiagram-v2
    state "Live logical allocation" as Live
    state "Zero bytes with storage identity" as Empty
    [*] --> Live: Observe positive-size storage
    Live --> Live: Positive-size resize records free and alloc
    Live --> Empty: Resize to zero
    Empty --> Live: Regrow storage
    Live --> [*]: Final reference released
    Empty --> [*]: Storage identity released
```

`hold_for_simulated_stream` retains storage for an in-flight copy after the host drops its
temporary reference. A simulated wait or synchronization releases pending holds. Event
`query()` reports ready. The ledger follows host ordering.
[Simulated streams and events](../../../hyper_parallel/tools/dryrun/simulation.py)

```mermaid
sequenceDiagram
    participant H as Host training code
    participant S as Swap stream
    participant L as Storage lifetime
    H->>S: Wait for the producer and enqueue offload
    H->>L: Hold storage for the in-flight copy
    H->>S: Record the offload event
    H->>H: Drop the temporary tensor reference
    H->>S: Wait for completion
    S-->>L: Release pending holds
    H->>L: Resize storage to zero when safe
```

## Integration API

| Interface | Responsibility |
| --- | --- |
| `DryRunConfig`, `DryRunSnapshotConfig` | Validate the recipe settings and output configuration. |
| `HyperModelsDryRunRunner`, `DryRunRuntime`, `DryRunBatchMocker` | Orchestrate the training loop, virtual rank, and fake batch. |
| `LogicalMemoryTracker`, `write_memory_snapshot` | Capture `segments`, `device_traces`, `summary`, simulation assumptions, and run metadata. Write the protocol-4 pickle atomically. |
| `register_fake_op`, `register_builtin_fake_ops`, `DryRunOpRegistry`, `get_dryrun_op_registry` | Register metadata-only kernels and expose the registry. |
| `register_model_patch`, `install_moe_replay`, `install_dryrun_patches`, `install_trainer_patches` | Install model, instance, and Trainer adaptations. |

Custom operators must reach the Torch dispatcher and return the real operator's output
shape, stride, dtype, and logical device from their fake implementations. Register eager
schemas first or use `register_lazy_op_loader` to register fake kernels after extension load.
The mHC wrappers use dispatcher-visible forward and backward operators.
[Dry-run package](../../../hyper_parallel/tools/dryrun) · [mHC pre wrapper](../../../hyper_parallel/components/functional/mhc_pre.py) · [mHC post wrapper](../../../hyper_parallel/components/functional/mhc_post.py)

The FakeTensor DTensor path creates its Meta shell with fake mode temporarily unset and
forwards `grad`, `data`, and local storage access. Trainer patches supply fake object
collective metadata, Muon shard geometry, loss-parallel replay, and scalar shims. Model
class patches install before runner initialization. At the instance level, call
`install_moe_replay` after sharding with `balanced`, `hotspot`, or `explicit` mode.
Use `source_expert_loads` to supply a specific routing distribution in explicit mode.
[DTensor shell](../../../hyper_parallel/core/dtensor/dtensor_base.py) · [Example integration](../../../hyper_parallel/tools/dryrun/examples/deepseek_v41.py) · [Example recipe](../../../hyper_parallel/tools/dryrun/examples/deepseek_v41.yaml)

## Scope and measured evidence

`snapshot["summary"]["peak_gib"]` reports the logical peak. The model excludes allocator reserve
and fragmentation, persistent communication pools, runtime allocations, private workspaces,
and kernel micro-timing. Replay approximates value-dependent shapes. The runner requires PyTorch 2.7
or later and supports full, selective, hybrid, and disabled activation checkpoint modes.
It rejects PP, FSDP-native activation checkpointing, HyperOffload, PEFT, and Torch compilation.

The eight-device reconciliation test checks that the dry-run peak divided by the device
trace peak falls in `[0.90, 1.05]`. It compares call sites and frequencies for allocations
of at least 32 MiB, with documented exclusions for selected replayed and device-internal
allocations. [Dry-run unit tests](../../../tests/ut/tools/dryrun) · [Device reconciliation test](../../../tests/torch/tools/test_dryrun_memory_sync.py) · [Comparison helper](../../../tests/torch/tools/dryrun_sync_common.py)

The design issue reports the following DeepSeek-V4.1-Flash results on eight Ascend 910B
devices. Peaks are from logical allocations and device traces, respectively.
[Measured runs in issue #610](https://github.com/mindspore-ai/hyper-parallel/issues/610)

| Scenario | Dry-run peak (GiB) | Device trace peak (GiB) | Ratio | Reported outcome |
| --- | ---: | ---: | ---: | --- |
| Baseline, EP8 / FSDP8 | 11.487 | 11.287 | 1.0177 | Reconciled |
| CP2 / EP4 / FSDP4 | 4.968 | 4.797 | 1.0356 | Reconciled |
| FSDP CPU offload | 11.160 | 11.160 | 1.0000 | Reconciled |
| Attention swap | 8.694 | — | — | Simulated snapshot |
| TP2, CP1 / EP4 / DP shard4 | 6.582 on ranks 0 and 7 | — | — | Separate simulated snapshots |
