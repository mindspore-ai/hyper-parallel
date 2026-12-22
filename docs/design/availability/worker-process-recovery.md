# Worker Process Recovery

Source [HyperParallel RFC #1180](https://github.com/mindspore-ai/hyper-parallel/issues/1180) and [integration PR #1443](https://github.com/mindspore-ai/hyper-parallel/pull/1443). The source describes recoverable optimizer-step boundaries and reports validation on specific revisions.

## Motivation and scope

A distributed job restart discards training progress made after the last disk checkpoint and reconstructs the model and runtime on every worker. Process recovery keeps healthy workers and their device state alive. The launcher starts a failed worker at its original rank. The replacement obtains model and optimizer tensors from a complete live replica, and all workers resume from the same committed step.

The design holds world size and rank identity fixed. It transfers weights, FP32 main parameters and optimizer tensors, staging host-resident offload or swap state through the communication device. It derives donor eligibility from the DeviceMesh, parameter placements and actual optimizer ownership. Muon's secondary grouping within HSDP must also match. A topology without a complete donor is rejected during attachment. The design integrates at Trainer construction and update boundaries and reuses the original TextTrainer or VLMTrainer loop. The issue did not qualify full VLM NPU recovery.

## Architecture and ownership

```mermaid
flowchart TD
    Manager["Deployment management or ClusterD"] <-->|Failure, policy and result| TaskD["TaskD Manager and Agent"]
    TaskD -->|Recreate worker at its original rank| Replacement["Replacement worker"]
    TaskD -.->|May host| Controller["MindIO Controller"]
    Controller <-->|Status and recovery commands| Processor["MindIO Processor on each worker"]
    Processor -->|Registered Python callbacks| Session["HyperParallel RecoverySession"]
    Session --> Groups["GroupRegistry<br/>Record and rebuild communication groups"]
    Session --> Topology["ReplicaTopology<br/>Resolve complete model and optimizer donors"]
    Session --> State["ModelOptimizerState and TrainState<br/>Bind tensors and restore progress, loader and RNG"]
    Session --> Metadata["DeviceMetadataBank<br/>Version rank metadata and mutable buffers"]
    Session --> Transport["ReplicaTransport<br/>Mirror metadata and transfer state during repair"]
    Metadata <--> Transport
```

MindIO coordinates the protocol. HyperParallel repairs training state. The existing launcher or TaskD Agent starts replacement workers, while Pod lifecycle, node isolation and scheduling belong to deployment management. The Controller does not create the training processes, and the Agent does not perform model state repair.

## Configuration

The RFC's initial YAML used `worker_recovery.enable_worker_reboot`. On master, the [current YAML interface](../../guide/high_availability/process_recovery.md) uses `high_availability.worker_recovery.enable`, off by default. For rank-0 hosting, configure a reachable address and optionally a port, which defaults to 8000.

```yaml
high_availability:
  worker_recovery:
    enable: true
    controller_ip: "192.168.1.10"
    controller_port: 8000
```

Omitting both endpoint fields chooses a Controller hosted by TaskD. The deployment supplies that Controller endpoint, separately from the distributed rendezvous. In self-hosted mode, rank 0 owns a native Controller thread. Each training worker has its own Processor. A replacement starts independently with the old rank environment, inside the same logical job.

Master can also disable `mirror_metadata` when complete replicas have truly interchangeable per-rank metadata. Matching weights alone is insufficient. With mirroring enabled, retain the owner and version of rank-specific metadata.

## Commit protocol

During construction, `RecoverySession` starts the worker processor, records the order of process-group creation and validates complete donors when attaching model, optimizer and training state. The initial checkpoint step establishes progress without publishing a recoverable replica snapshot.

Each optimizer step fences prior device work and aligns workers before opening the SDK update window. The Trainer performs the optimizer and scheduler updates inside that window. After synchronization, the session mirrors the required metadata and calls `tft_end_updating_os(step)` only after the mirror succeeds. Model and optimizer tensors remain in their live training storage. A donor must hold the exact committed tensor version, even when older per-rank metadata is still available.

## Recovery protocol

The RFC illustrates rank 1 failing after step 8 with rank 5 as the complete donor. PRELOCK prevents workers from advancing into the next update while the Controller coordinates recovery. It does not asynchronously cancel an individual running operator.

```mermaid
sequenceDiagram
    participant C as MindIO Controller
    participant L as TaskD Agent or launcher
    participant H as Surviving workers and rank 5 donor
    participant R as Replacement rank 1
    C->>H: Gather status and enter PRELOCK
    C->>H: Stop after management selects recovery
    H-->>C: Park Trainer and acknowledge device stop
    C->>H: Clean interrupted step and restart device
    L->>R: Start with original rank and world size
    R->>C: Attach bound state and report PREREPAIR_FINISH
    C->>H: Rebuild default and member groups
    C->>R: Rebuild communication groups
    H-->>C: Rebuild complete
    R-->>C: Rebuild complete
    C->>H: Repair from donor version at step 8
    C->>R: Receive state for rank 1 at step 8
    H->>R: Send equivalent device tensors and rank 1 metadata
    C->>H: Roll back all survivors, including the donor
    C->>R: Restore committed state and progress
    C->>H: NotifyNormal and resume training
    C->>R: NotifyNormal and resume training
```

- **Stop and clean.** The callback stops the device. The force-stop handshake lets the main thread park in the SDK. Cleanup discards interrupted iteration state and restarts the device, marking retained storage safe before it is used again.
- **Replacement and rebuild.** The replacement constructs local training objects and groups in the original order. It skips incompatible initialization collectives and the initial checkpoint load. An ordinary Processor registration does not satisfy the readiness gate. Uniform rebuild waits for `PREREPAIR_FINISH` after attachment.
- **Repair.** After all groups have been reinitialized, the donor transmits weights, main parameters and optimizer tensors for the agreed version. Use a registered group with exact membership when available and a temporary matching group otherwise. Verify sender and topology before updating rank 1's live state. Replica-equivalent values can come from the donor. Rank-owned RNG, cursor and buffers come from rank 1's mirror, not rank 5's own state.
- **Rollback and re-entry.** Restore each worker's mutable state, progress, scheduler and data provider. Rebuild Muon's derived runtime state and clear stale DCP plans or persistence tasks. Keep the restored RNG and explicit generator state pending until the main thread has initialized the ordinary callbacks and iterator, then apply it once. NotifyNormal releases all workers to replay uncommitted step 9.

The Trainer constructs the ordinary iterator on each re-entry. The checkpoint callback owns the one-time initial load and allows retry after failure. Survivors do not repeat it, and replacements skip it. Production group objects do not track generation counts solely for observation. Configuration checks are in the recovery validation module, while tests count reconstructions independently.

## Compatibility and known failure windows

| Area | Contract and limits |
| --- | --- |
| Runtime | Fixed ranks and world size, eager Ascend and HCCL, audited AdamW and Muon paths, and a recoverable data cursor. The DataLoader can save multiprocessing state and rebuild workers. Trainer background prefetch is disabled in this path. |
| Replica layout | All owned model and optimizer state must have a complete donor. Pure FSDP without redundancy is insufficient. TP/EP state must match ownership and layout, including optimizer grouping, even when shapes happen to match. |
| Other training features | The RFC records integration with synchronous and asynchronous CP, activation swap and recomputation, HSDP CPU offload, optimizer swap, FP16, built-in current scaling, asynchronous DCP and diagnostic callbacks. Each relevant NPU combination needs acceptance. The original limits include PP, compile, PEFT, Magi, evaluation and active model integration. Persistent quantized tensor formats and custom stateful recipes require adaptation. |
| Groups and callbacks | Ordinary group creation is sealed after attachment. Recovery reinitializes registered process groups and reuses healthy training objects. Re-entered callbacks with collectives must preserve membership and call order. |
| Controller and deployment | Self-hosted Controller loss with rank 0 is outside the recovery contract. Production ClusterD, Pod replacement, node loss and rank-0 replacement require separate validation. Process-level repair uses no disk or CPU weight snapshots as fallback. |
| Errors and PRELOCK | Unknown runtime errors still follow the SDK and deployment policy. A persistent shape error can recur. The source records a race between PRELOCK and entry into the update window. Donor version verification refuses mismatched state. |

## Source-reported validation

At revision `a597cc8b3803e1e11d7dc7aee88b164105a76a44`, real MindIO and TaskD Manager/Agent were exercised on eight NPUs. Forward and backward failure, two consecutive recoveries, and simultaneous exit of ranks 4–7 recovered with matching final protected state and per-step loss, including DataLoader generator state. Failures during optimizer update or midway through metadata mirroring timed out in PRELOCK and exited. The report records 1,618 matching source files, 419 CPU tests and 172 subtests, plus two native DCP tests with 59 subtests.

The same report describes a one-shot injected error in full TextTrainer with a cropped Qwen3 MoE, HSDP and mixed Muon/AdamW. Rank 1 was replaced, rank 5 supplied state from step 8, and the run matched the baseline at step 12. This establishes recovery for that injected event.

At the earlier `9da7728f` revision, 146 CPU tests and 140 subtests were reported. The eight-device offline Trainer scenario covered 2×4 HSDP and a one-worker loader, and continued from step 8 to 12 with the same healthy PIDs and a new rank-1 PID. Model, optimizer, cursor, progress and main-process RNG matched. The iterator generator consumed one additional seed at that revision. The report also tracked consecutive loader rollback with one and four workers and randomized Dataset state. Treat the runs as separate revision-specific evidence.

Production Kubernetes and physical-node recovery, VLM multi-device scenarios, additional parallel combinations, large-model performance and long-duration runs remain acceptance work.

## Implementation references

- [Configuration](../../../hyper_parallel/high_availability/config.py), [validation](../../../hyper_parallel/high_availability/validation.py), [session](../../../hyper_parallel/high_availability/recovery_session.py) and [group registry](../../../hyper_parallel/high_availability/group_registry.py).
- [Replica topology](../../../hyper_parallel/high_availability/replica_topology.py), [training state](../../../hyper_parallel/high_availability/recovery_state.py), [model recovery](../../../hyper_parallel/high_availability/model_recovery.py) and [transport](../../../hyper_parallel/high_availability/replica_transport.py).
- [Current process recovery guide](../../guide/high_availability/process_recovery.md) and [system-test entry point](../../../tests/torch/high_availability/test_process_recovery.py).
