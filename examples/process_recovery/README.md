# Checkpoint and process recovery experiments

Run from the repository root in an editable checkout. The CPU examples need PyTorch, Gloo and the unit test dependencies. Install the matching torch-npu and CANN stack for NPU tests. The recovery acceptance case additionally needs MindIO TTP, TaskD and grpcio. The experimental deployment used the 26.2.0 TaskD and MindIO packages. Use dedicated machines and a private network.

## Verify the recovery mechanisms on CPU

```bash
python -m pip install -e .
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python examples/process_recovery/layout_check.py
python examples/process_recovery/policy_check.py
python examples/process_recovery/cpu_check.py
python examples/process_recovery/reverse_state.py --split 100 --steps 200
python examples/process_recovery/reverse_state.py --split 40 --steps 60
python -m pytest -q tests/ut/high_availability tests/ut/core/optimizer/test_swap_optimizer.py tests/ut/core/optimizer/test_swap_muon.py tests/ut/trainer/test_checkpoint_callback.py tests/ut/components/checkpoint/test_dcp_checkpointer.py
```

The policy check uses temporary files and a process-local address-space limit on Linux. The store check interrupts its own rank-zero worker and replaces its agent. An independent TCPStore survives. The reverse-state check uses the Host Engram test fixture, replaces rank zero after the split and compares loss, gradient and state at every subsequent step against a continuous run with the same horizon. This small CPU case exercises live state transfer. Validate checkpoint round trips separately. Both use loopback. No external job is targeted.

## Save and load with four NPUs

```bash
out=$(mktemp -d)
python -m torch.distributed.run --standalone --nproc-per-node=4 examples/process_recovery/checkpoint.py "$out"
```

Each rank must print PASS for both sync and async. The example uses known FP32 weights, momentum, a nonzero optimizer step and a separate cursor per rank. It mutates the source after submission and loads into a fresh model. The example keeps files under the supplied directory for inspection.

The trainer borrows Swap optimizer CPU mirrors while DCP reads or stages the payload. Async DCP takes an independent CPU snapshot before training can modify the mirrors. Wait for completion before treating a new checkpoint as durable. The restore path allocates temporary CPU momentum targets for pristine contiguous FP32 Swap Muon leaves. It keeps the group step visible to flattened loading. Existing states, gradients and other layouts continue through the regular path. Host Engram uses the current unified DCP layout. This example does not convert historical sidecar checkpoints.

## Replace rank zero on four NPUs

Use the opt-in acceptance worker on an idle host. Its driver exercises the real TaskD Manager and MindIO Controller with a local test service supplying the orchestration decisions. It starts a continuous reference and a replacement run. The driver kills the selected test worker after step 8 and checks the exact final state at step 12, including progress, RNG and optimizer state.

```bash
export HP_RECOVERY_TEST_CONTROLLER=taskd HP_RECOVERY_TEST_WORLD_SIZE=4
export HP_RECOVERY_TEST_FAULT_RANKS=0
export TASKD_LOG_PATH="$out/taskd" TTP_LOG_PATH="$out/mindio"
mkdir -p "$TASKD_LOG_PATH" "$TTP_LOG_PATH"
python -m pytest -qs tests/torch/high_availability/_test_process_recovery.py::test_worker_replacement
```

Repeat with two Muon replicas and pre-update metadata exchange. The optimizer setting is the deduplication group size. Set it to 1 to retain a full owner on each HSDP replica. The fault is still injected after the committed step.

```bash
HP_RECOVERY_TEST_INDEPENDENT=1 HP_RECOVERY_TEST_OPTIMIZER=muon HP_RECOVERY_TEST_MUON_REPLICA_COUNT=1 \
  python -m pytest -qs tests/torch/high_availability/_test_process_recovery.py::test_worker_replacement
```

## Deploy the control plane separately

For an existing ClusterD deployment, run the following on a management host outside the replacement set. Configure a unique job identifier, reachable addresses, fixed worker counts and free ports. The TaskD Manager owns the MindIO Controller. The management process also owns the rendezvous TCPStore. All three must survive worker replacement.

```bash
export PROCESS_RECOVER=on POD_IP="$MASTER_ADDR"
export WORLD_SIZE=$((NNODES * LOCAL_WORLD_SIZE))
python examples/process_recovery/control_plane.py
```

Set MASTER_ADDR, MASTER_PORT, TTP_PORT, MINDX_SERVER_IP, MINDX_TASK_ID, NNODES and LOCAL_WORLD_SIZE before startup. MINDX_SERVER_IP on the management host points to ClusterD. On each worker host set POD_IP to its own address, RANK to the logical **node** index and use the same job identifier, controller port and rendezvous endpoint. Set the trainer worker recovery configuration to enabled and leave the rank-zero controller endpoint unset.

```bash
export PROCESS_RECOVER=on PROCESSOR_ADDR="$MASTER_ADDR" MINDX_SERVER_IP="$MASTER_ADDR"
export TORCH_DIST_INIT_BARRIER=0 HCCL_ASYNC_ERROR_HANDLING=0 TORCH_HCCL_ASYNC_ERROR_HANDLING=0
export TORCH_ELASTIC_WORKER_IDENTICAL=1
python examples/process_recovery/agent.py --nnodes="$NNODES" --nproc-per-node="$LOCAL_WORLD_SIZE" \
  --node-rank="$RANK" --rdzv-backend=external_static --rdzv-id="$MINDX_TASK_ID" \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-conf="rank=$RANK" --max-restarts=3 \
  "$TRAIN_ENTRY" "$@"
```

Fence old agents before reusing their logical indices. Preserve topology, shard ownership and rank numbering. The scheduler must supply the replacement machines and coordinate the recovery strategy. This example does not automate scheduling, make the management host redundant or repair a partially surviving SHMEM bootstrap group.

## Optimizer update boundary

Independent updates are opt-in. Call `session.enable_independent_updates(prepare)` before the first update only when each surviving replica can finish without communicating with a failed replica. Move all cross-replica reductions and rank-local buffer changes into prepare. The session stages rank state before writes, checks it again after the local device fence and publishes completed replica state. A modified cursor or RNG invalidates the transaction. Use `register_device_restart` for local, synchronized restoration before replica transport. Never select a partially updated donor. The rank-zero acceptance case covers a committed boundary. It does not establish arbitrary mid-update recovery.

For loss comparisons keep the entire scheduler horizon, warmup, dataset cursor, topology and precision settings identical. Changing total iterations for one run can change the update immediately preceding a fault. Compare at least two uninterrupted runs and also inspect the same rank immediately before and after recovery.

## Resume and interrupted saves

With worker recovery active, the trainer writes a new attempt in a unique
`.pending-global_step_*` sibling. Rank zero checks for DCP metadata before
renaming that directory and atomically replacing the latest pointer. Use a
shared filesystem supporting same-directory atomic rename. Failed attempts
are left for inspection. Remove them only after fencing old writers. Use a
fresh output directory when replaying already published steps.

Set `checkpoint.fast_host_resume=true` only for a strict full restore with
an explicit checkpoint path. Restore optimizer, training and dataloader
state together. LATEST, partial restores, PEFT, pipeline parallelism and graph
compilation retain the regular initialization path. Check the resumed step,
learning rate, sample cursor and optimizer state against continuous training.

## Distinguish training errors from process loss

This example requires a shared, private directory per run. Export its path as
`RUN` on all workers and the manager. Add this example directory to the
Python import path. After attaching the recovery session, call
`training_guard.install(trainer)` once before training. It adds one scalar
MAX reduction before each update. Use this only when every rank executes
the same update schedule and nonfinite metrics are fatal. Dynamic loss
scaling needs its own overflow policy.

In a single coordinator instantiate `policy = fault_policy.Policy(Path(os.environ["RUN"]))`.
Poll `policy.decide()` while the job is running. On a false result, stop the
job and inspect `decision.json`. Immediately before authorizing a distinct
recovery, call `policy.decide(request=True)` once. Deduplicate callback
retries in the coordinator. A missing process without fatal evidence gets
one recovery attempt per run. The example cannot distinguish all transient
allocation failures from deterministic failures. A kernel kill needs an
external observer with access to kernel logs and a current PID-to-rank map.
The policy does not run a scheduler or terminate processes itself.

For an isolated test job only, pass `fault_fixture.inject` as the second
argument to `training_guard.install`. Write one of `nan`, `host_oom` or
`npu_oom` to `$RUN/scenario`. Set `HP_FAULT_RANK` and `HP_FAULT_STEP` identically on every worker to select the target. By default at step 2, rank zero injects a nonfinite
metric, fails a 1 GiB mapping under a temporary process limit, or requests
more memory than the device capacity. Expect an abort before the selected update
and no recovery command. Host allocation failure does not exercise the
kernel OOM killer. Use the rank-zero acceptance test above as the process
loss control.

The original 128-rank B77 experiments used two 64-rank replicas, an external
manager and a site-specific scheduler adapter. They observed three aborts
and one successful rank-zero replacement with the healthy replica intact.
Those measurements predate this port. Site-specific launchers, historical
Engram sidecar writers and compiled caches are excluded.

## Preflight for mirrored experts

For a TP1/PP1 deployment, call `Layout.resolve(config, world, replicas)` from
`layout.py` before building the model. Supply the actual process count and
independent replica count. The example assumes a vocabulary group per replica.
Validate each rank's DP and CP group membership with `check_reduction` before
a world reduction. Divide global means by the actual world size. Keep integer
counts separate from floating point metrics.

Use `aligned_assets` on the original vocabulary metadata for a new run.
Only physical padding changes. Existing checkpoints need a compatible layout
or explicit conversion. Feed `owner_blocks` local projection pairs in model
order as tuples of (name, shard handle, tensor, host view), plus hidden size,
expert intermediate size and a byte budget. A block never splits a pair.
The budget limits each allocation, not the total resident memory.
Check launcher PID, executable, arguments and entry digest against an
independent TaskD receipt using `check_launcher`. Retain CPU mask checks.
These helpers require integration into the site's launcher. The layout
tests simulate shard sizes and do not exercise device kernels.

## Diagnose activation host allocations

The individual activation swap path uses pinned memory by default. Set
`HP_ACTIVATION_PAGEABLE_MIN_BYTES` to a positive byte threshold to use
pageable memory at or above that size. Zero disables the threshold.
`HP_ACTIVATION_PAGEABLE_ON_PIN_FAILURE=1` allows one pageable retry on
a pinned allocation error containing both MallocHost and 207001. Pageable
copies block in both directions and can increase step time. Neither option
changes explicit pools or fused group allocations. Measure host usage,
device peak memory and step time before enabling this in production.
Device OOM still requires a separate investigation.
