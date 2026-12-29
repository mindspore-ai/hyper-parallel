# VeOmni adapter

The adapter has four components.

- `adapter.py` owns activation, framework bindings, parameter loading and FSDP options.
- `optimizer.py` owns optimizer selection, shared-storage views and optimizer checkpoint state.
- `checkpoint.py` translates replica optimizer chunks into Torch DCP save and load plans.
- `__init__.py` only exports the public activation entry points.

Reusable tensor-layout and model-checkpoint conversions remain in `integration/torch`.

Activate once before building the model:

```python
from hyper_parallel.integration.veomni import apply_hyper_parallel_patch

apply_hyper_parallel_patch()
# Construct and run the original VeOmni trainer here.
```

With VeOmni's adapter startup entry, enable it in the training configuration:

```yaml
model:
  accelerator:
    fsdp_config:
      fsdp_mode: hyper_fsdp2
      fsdp_scope: module
      reshard_after_forward: true
      reshard_after_backward: true
      forward_prefetch: true
      offload: false
      offload_pin_memory: true
      low_precision_reduce_scatter_comm: false
      max_load_broadcast_size: 20.0
      mixed_precision:
        enable: true
        param_dtype: bfloat16
        reduce_dtype: float32
        output_dtype: null
        cast_forward_inputs: true
      hyper_parallel:
        comm_fusion: false
        comm_fusion_vit: null
        forward_prefetch_depth: 1
        backward_prefetch_depth: 1
        reduce_comm_interval: 1
  optimizer:
    type: hyper_muon
```

The standard VeOmni trainers activate the adapter before constructing the model.
SeedOmni training and inference are not supported by this integration.

Then run its normal task:

```bash
torchrun --standalone --nproc_per_node=2 \
  tasks/train_text.py config.yaml
```

## Replica optimizer state and FP32 main parameters

VeOmni automatically enables replica deduplication for `hyper_fsdp2` with
`hyper_muon` when `model.accelerator.dp_replicate_size` is greater than one
and mixed precision uses BF16 parameters and FP32 gradient reduction.
Single-replica runs, other backend combinations and other precision policies
keep their existing optimizer and precision behavior.

Set `model.accelerator.dp_replicate_size` and
`model.accelerator.dp_shard_size` to the intended HSDP grid. Each worker keeps
its model shard in BF16 and reduces gradients into FP32 main gradients. The
optimizer distributes FP32 main parameters, Muon momentum and AdamW moments
over the replica axis. Muon assigns whole matrices and AdamW assigns flat
intervals. The setting leaves Muon's communication packing unchanged.

Python callers can assign a `ReplicaDedupConfig` or its dictionary form to
`args.model.accelerator.fsdp_config.hyper_parallel.replica_dedup` before
trainer construction. Assign `False` to disable deduplication.
The current VeOmni YAML schema does not declare this field.

Use VeOmni's DCP checkpointer for training and resume with deduplication enabled.
The model checkpoint and HF export contain model weights. The optimizer DCP
also stores FP32 main parameters, optimizer slots and initialization flags.
The planner maps local intervals to global tensor coordinates, including when
the DCP writer stages a CPU copy. A full resume requires these entries. For
a weights-only restart, load the model through `model_path` and initialize a
fresh optimizer. Loading an older optimizer without the replica metadata as
a full replica checkpoint is unsupported.

## Backend selection

FSDP and Muon are selected independently. `fsdp_mode: hyper_fsdp2`
selects Hyper FSDP/HSDP; `fsdp_mode: fsdp2` retains native FSDP2.
`optimizer.type: hyper_muon` selects Hyper Muon; `type: muon` retains VeOmni Muon.
AdamW reuses VeOmni's parameter-name and weight-decay grouping rules. With
ExtraParallel, the adapter reads the live Hyper mesh and constructs native AdamW
on the original parameters, including shared EP LoRA. When `state_offload: cpu`
is selected, shared-storage Torch views let VeOmni's native factory create
`SwapAdamW` with the configured memory fraction and pinned-memory setting.
Neither path replaces live training parameters.

Hyper Muon accepts `muon_adjust_lr_fn: match_rms_adamw` or `original`.
With `original`, an unspecified `muon_lr` defaults to 25 times the AdamW LR,
matching VeOmni. Explicit Muon LR and decoupled weight decay are preserved.
Head splitting uses `muon_head_group_size` together with
`muon_head_split_modules`, for example `[q_proj, k_proj, v_proj]`. VeOmni
resolves head layouts; Hyper's existing reshape callback orthogonalizes each
row block and scales its update using the block dimensions. Restoring a
checkpoint with a different head-block layout or LR policy is rejected.
These options use Hyper's existing optimizer interfaces without modifying
its FSDP or Muon core algorithms.

Direct factory calls default to `gram_quack`, matching VeOmni; unsupported
devices fall back to Gram through VeOmni's existing dispatcher. Parameters
shaped `[E, 1, H]` are presented as E independent `[1, H]` matrices to NS.
Checkpoint restore requires matching NS coefficients, epsilon, iteration count,
variant, implementation and Gram reset indices. Mismatches are rejected before
loading that Muon optimizer, because NS callbacks retain construction-time
settings. During real VeOmni DCP loads, required option templates contain
unloaded markers rather than usable current defaults. Partial loading cannot
make an absent checkpoint option appear to have been saved.

Checkpoints missing required Muon metadata are rejected.

The original public FSDP configuration is reused. `comm_fusion` is forwarded
to native Hyper, which automatically enables zero-copy when fusion is enabled.
The adapter uses VeOmni's original block wrap targets, initialization and loading. Prefetch depth
counts following blocks and `forward_prefetch: false` disables forward prefetch.
Backward reshard and reduction intervals use the native Hyper setters.
The Torch-only low-precision RS transport hook is not supported.

For VeOmni's standard VLM task, `comm_fusion_vit` optionally overrides fusion
for the visual tower; `null` inherits `comm_fusion` without changing wrapping.
For example, `comm_fusion: false` with `comm_fusion_vit: true` fuses only vision
communication. The adapter reuses VeOmni's visual-tower resolver and block
wrapping, then separately shards visual leftovers (patch embedding, merger)
before the VLM root. Explicit overrides require a recognized visual tower.
Zero-copy follows each unit's effective fusion setting automatically.

With Hyper FSDP and native Muon, the optimizer consumes shared-storage Torch
parameter views; the live training parameters stay Hyper DTensors. Native Muon
algorithms, ExtraParallel grouping and state handling are reused, including
the expert zero-communication layout. With Torch FSDP and Hyper Muon, sharding, loading and
clipping stay native; only the optimizer factory is adapted.

All bindings are confined to VeOmni module attributes. Loading readers,
broadcasting, model forward, runtime, trainer, schedulers and native DCP remain
owned by VeOmni. Hyper owns real training DTensors, sharding and Hyper Muon
execution. Clipping reuses VeOmni's norm reductions and scaling through local
gradient views, including FP32 main gradients and ExtraParallel ownership.
Checkpoint-only Torch DTensor views expose existing local storage to
native DCP; they never replace live training parameters.

Importing this package does not import VeOmni or activate bindings. Torch exports
and DTensor types are not patched. `remove_hyper_parallel_patch()` restores owned VeOmni bindings;
`VeOmniAdapter()` also supports a context manager. Activation and deactivation are
startup/shutdown operations, not safe to run concurrently with model execution.
External application-local references captured before activation are not rebound.

An adapter instance uses `patch()`, `unpatch()` and `is_patched` for its lifecycle.
Its `bound_targets` lists the module attributes replaced at application time.

## Reusable Torch-facing interfaces

Other frameworks can use the same interface boundary without importing VeOmni:

```python
from hyper_parallel.integration.torch import DTensor, fully_shard, clip_grad_norm_

fully_shard(model, mesh=mesh)
clip_grad_norm_(model.parameters(), 1.0)
```

Here `DTensor` is Hyper's original type. `fully_shard` translates Torch mesh and
policy descriptions, then calls native Hyper FSDP. Gradient clipping is the
original Hyper function. The checkpoint helpers expose shared-storage Torch views
only for transport. Native Torch type checks are unchanged; framework call sites
that explicitly require Torch DTensor still need opt-in bindings.

### Interface scope

`fully_shard(model, **kwargs)` accepts native Hyper arguments: `mesh`, boolean
`reshard_after_forward`, `shard_placement_fn`, `mp_policy`, `offload_policy`,
`ignored_params`, `replicate_params`, `comm_fusion`, `comm_fusion_zero_copy` and
`source_shard_infos`. Torch mesh, mixed-precision and ordinary/CPU offload
descriptors are translated; execution and remaining validation stay in Hyper.
Unknown keywords and integer reshard modes fail before mesh translation.
The compatibility entry takes one module; pre-sharded Torch parameters are unsupported.

`get_model_state_dict(model, *, options=None)` supports native Hyper full/sharded
export, `cpu_offload` and `ignore_frozen_params`. `set_model_state_dict(model,
model_state_dict, *, options=None)` restores sharded state in place and honors
`strict`. Full-state restore, rank-zero broadcast and non-default
`dsd_fqn_modifiers` are rejected before resharding. Checkpoint views support only
ordinary Shard/Replicate placements; special layouts fail rather than lose semantics.

The adapter binds VeOmni components in three files. `adapter.py` owns
the weight dispatcher's `_dispatch_parameter`/`_find_submodule` (under
`models.checkpoint.weights`) and FSDP/clipping bindings;
`optimizer.py` owns `build_optimizer`, `_collect_muon_kwargs`,
`_make_param_groups_for_subset`, and native Muon grouping/NS calls.
`checkpoint.py` extends VeOmni’s DCP planners for replica optimizer state.
Optimizer binding requires named, keyword-compatible `model`, `optimizer_type`
and `param_groups` parameters. Additional parameters are allowed; incompatible
signatures fail at activation without installing partial bindings.

The validated scope includes reduced Qwen3/Qwen3-MoE, Qwen3.5 and Flash-Next models,
FSDP/HSDP, BF16 compute with FP32 parameters/reduction, non-reentrant checkpointing,
microbatch accumulation, rank0-broadcast and EP-sharded loading, clipping,
AdamW/Hyper Muon and sharded native DCP on NPU. Reduced-model boundary checks also
cover active MTP, image/predecoded-video inputs, persistent PLE tables and shared
EP LoRA. Same-backend continuation checks compare at least ten resumed updates;
small reported-loss and PLE-moment differences remain documented in validation
records rather than being described as bitwise precision acceptance.
Full-model convergence/performance, multi-node training, CUDA/QuACK, real CPU
offload and asynchronous DCP remain outside this validation scope.

Pre-sharded Torch TP/EP parameters and full-state/broadcast DCP restore are
explicitly unsupported. Muon reuses native parameter selection instead of custom
groups; supported head splitting is described above. AdamW retains native
ExtraParallel group names and decay rules while using live Hyper parameters. The default optimizer path's HSDP Muon
checkpoint limitation for an owner parameter that has never received gradients
is not fixed by this adapter; unused/frozen-owner checkpoint scenarios remain
outside the validated scope. No Hyper core algorithm is modified here.
