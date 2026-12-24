# Optimizer Guide

**English** | [简体中文](optimizer.zh.md)

HyperParallel provides chained Muon+AdamW optimizers and learning rate schedulers, with sharded optimizer support and FSDP/HSDP integration.

## Core Concepts

| Optimizer | Description | Use case |
|--------|------|----------|
| AdamW | Standard AdamW optimizer | General training |
| Muon | Momentum-based optimizer | Large model training |
| ChainedOptimizer | Chained Muon+AdamW combination | Training with mixed parameter groups |

Muon applies momentum-based updates to selected parameter groups, such as embedding and projection layers, while AdamW handles the remaining parameters for hybrid optimization.

## API Overview

| Interface | Description |
|------|------|
| `AdamW` | Standard AdamW optimizer |
| `Muon` | Momentum-based optimizer |
| `ChainedOptimizer` | Chained optimizer combining Muon and AdamW |
| `get_hyper_optimizer` | Optimizer factory function |
| `ReplicaDedupConfig` | Set per-domain group sizes, communication overlap and the Flat bucket limit |
| `build_sharded_optimizer` | Share optimizer state and updates across replicas in a standalone loop |

---

## Basic Usage

### 1. Create a Chained Optimizer with get_hyper_optimizer

```python
from hyper_parallel.core.optimizer import get_hyper_optimizer

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_param_groups,   # Muon parameter groups
    adamw_params=adamw_param_groups,  # AdamW parameter groups
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

`get_hyper_optimizer` creates Muon and AdamW instances internally and combines them with `ChainedOptimizer`. Parameter grouping:

- `muon_params`: Parameter groups optimized by Muon, typically large projection parameters.
- `adamw_params`: Parameter groups optimized by AdamW, typically embeddings and biases.
- If either parameter group is an empty list, its optimizer is not created.

### 2. Parameter Grouping Example

```python
# Split model parameters into Muon and AdamW groups.
muon_params = []
adamw_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    # Use Muon for large projection layers.
    if any(key in name for key in ["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"]):
        muon_params.append(param)
    else:
        # Use AdamW for embeddings, biases, norms, and other parameters.
        adamw_params.append(param)

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_params,
    adamw_params=adamw_params,
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

### 3. Training Loop

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        output = model(batch)
        loss = criterion(output)
        loss.backward()

        # ChainedOptimizer handles the step for both optimizers.
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
```

---

## Sharded Optimizers (FSDP/HSDP Integration)

FSDP gives the optimizer local parameter shards. HSDP can replicate each shard across ranks. Standalone loops can use `build_sharded_optimizer` to partition master weights and optimizer state across these replicas.

```python
import torch
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.core.optimizer import OptimizerLeaf, build_sharded_optimizer

mesh = init_device_mesh("npu", (replica_size, shard_size), mesh_dim_names=("replicate", "shard"))
model = fully_shard(model, mesh=mesh)
params = [p for p in model.parameters() if p.requires_grad]
leaf = OptimizerLeaf(torch.optim.AdamW, [{"params": params, "lr": 1e-4}])
optimizer = build_sharded_optimizer(
    model, {"adamw": leaf},
    replica_dedup={"dedup_size": {"dense": -1}, "overlap_dedup_gather": True},
)
```

### Muon HSDP replica deduplication

Standalone Muon keeps momentum for every local parameter that receives a gradient. It retains shard-axis Newton–Schulz computation and update broadcasts. Replica-axis ownership and weight broadcasts now belong to `ShardedOptimizer`. Calling `get_hyper_optimizer` alone also keeps state on every replica.

For a third-party FSDP model, supply the final parameter views and the replica process groups. Reduce the gradients before calling `step()`. Muon still needs the shard layout to reconstruct sharded matrices.

```python
from hyper_parallel.core.optimizer import Muon, OptimizerLeaf, build_sharded_optimizer

optimizer = build_sharded_optimizer(
    model, {"muon": OptimizerLeaf(Muon, muon_param_groups)},
    replica_groups=replica_groups_by_name,
    fp32_main_params=True,
)
```

Muon accepts a positive `hsdp_replica_count=N` or its alias `hsdp_replicate_count`. In Trainer YAML, use `muon_hsdp_replica_count` or `muon_hsdp_replicate_count` under `optimizer.muon_config`. When binding layouts, `ShardedOptimizer` applies this fallback to the entire chain, including AdamW. Standalone Muon ignores the setting.

---

### Shard master weights and state across HSDP replicas

Trainer enables `optimizer.replica_dedup` by default for replicated AdamW and Muon models, including mixed Muon + AdamW. Sinkhorn and other builders without replica deduplication support keep their native update paths. Trainer also keeps the original path when there is no replica axis or when using optimizer swap, persistent quantized weights or live worker recovery.

The following Trainer fragment assumes a mixed Muon and AdamW model. The optimizer partitions FP32 master weights and state across replicas of each local model shard. The model layout, gradient reduction and clipping stay unchanged.

```yaml
fsdp_config:
  mix_precision:
    reduce_dtype: float32
optimizer:
  _target_: hyper_parallel.components.optim.Muon
  fp32_main_params: true
  muon_config:
    muon_lr: 3.0e-5
    muon_overlap_shard_comm: true
  adamw_config:
    adamw_lr: 1.0e-5
  replica_dedup:
    enabled: true
    dedup_size:
      dense: -1
      expert: -1
      vocab: -1
    overlap_dedup_gather: true
    bucket_size_mib: 128
checkpoint:
  save_optimizer: true
  restore_optimizer: true
  partial_load_mode: none
  dcp_consistency_check: true
```

Override only the fields that differ from the defaults. To measure overlap, keep `dedup_size`, `bucket_size_mib` and `muon_overlap_shard_comm` fixed and set only `overlap_dedup_gather` to `false`. This preserves ownership and synchronizes weights after the optimizer chain finishes. Setting `enabled` to `false` makes each replica update its own parameters. Standalone Muon retains shard-axis computation and communication. Replica deduplication requires the outer sharded optimizer.

#### Optimizer deduplication group sizes by replica domain

FSDP partitions model weights along the shard axis. For each model shard, the optimizer groups ranks along the replica axis. Each group maintains one copy of the optimizer state and optional FP32 master weights.

All three settings default to `-1`, which puts all replicas in the domain into one group. For example, suppose an expert weight has eight model shards with four replicas each. The following configuration groups the four replicas of each shard into two pairs. The model retains its eight shards. Dense and vocabulary weights keep the default behavior.

```yaml
optimizer:
  replica_dedup:
    dedup_size:
      expert: 2
```

| Field | Weights | Replica axis |
| --- | --- | --- |
| `dedup_size.dense` | Ordinary FSDP weights | `fsdp_replicate` or a compatible dense axis |
| `dedup_size.expert` | Expert FSDP weights | `edp_replicate` |
| `dedup_size.vocab` | Weights with a dedicated vocabulary layout | `vdp_replicate` |

- Each parameter's replica axis determines its setting, even within one optimizer. Embeddings on the dense mesh follow the dense setting. Parameters without a replica axis update locally.
- The group size R counts replicas sharing one copy of optimizer state. A value other than `-1` must be a positive divisor of the replica count P. R=1 updates locally. Model sharding and gradient reduction stay unchanged.
- If cross-node weight transfers limit throughput and memory permits, try a smaller R. With P=8, `dedup_size.dense=4` creates two copies of distributed state and doubles average state and update work per rank. Post-update transfers stay local to a node only if each contiguous group of four replica ranks shares a node.
- An explicit `dedup_size` takes precedence per domain. A positive value sets R directly and an explicit `-1` uses the full axis. Omitted domains use `R = min(N, P)` when the Muon fallback is present and R=P otherwise. With N=2 and replica axes of 8, 2 and 4 ranks, the group sizes are 2, 2 and 2. Adding `dedup_size: {dense: 4, expert: 1}` changes them to 4, 1 and 2.
- DCP derives the number of copies of each optimizer interval along the HSDP axis from `P / R`. Consistency checks validate these copies. DCP writes each identical chunk once and restores according to the target layout.

Standalone loops accept the same structure, for example `build_sharded_optimizer(model, leaves, replica_dedup={"dedup_size": {"expert": 2}})`.

#### Updates and communication

- The optimizer integration determines ownership. Muon owns whole parameters and retains shard-axis matrix operations. HP and Torch AdamW and dense SGD own flat intervals. Native FP32 parameters share model storage. Disable `fp32_main_params` to partition only optimizer state.
- Each owned parameter with a gradient is updated once per step. Replica synchronization uses model precision. Flat intervals use all-gather and whole parameters use broadcast.
- `overlap_dedup_gather` defaults to true. In eager CUDA or NPU training, a separate stream synchronizes replica weights while later independent updates run in the same step. Graph parameter views, CPU and custom policies without staged execution retain synchronous updates. Muon's internal `muon_overlap_shard_comm` is independent.
- Each independent stage or leaf can submit transfers after its update. With step hooks or custom update callbacks, submission waits for the entire chain. Whole broadcasts follow the window and source order. Flat uses the planned buckets and offsets, pads uneven sends and copies back only valid intervals.
- `OptimizerPipeline` calls the native optimizer for up to four stages per leaf. Whole keeps complete windows together. Flat updates each local interval before its first transfer, even if it spans multiple buckets. All ranks submit stages in the same order, including empty stages. Stages share the logical optimizer state and advance each group once. DCP keys and LR schedulers remain independent of the stage count. Muon packing within each stage can change floating-point results. Register hooks consistently across ranks.
- Set `ShardingPolicy(..., supports_staged_step=True)` only for independent updates. The factory must preserve groups and parameter identity, support empty groups and create lazy state. Group counters must advance even for empty groups. The default is false. With third-party FSDP, supply the replica groups and reduced gradients. Transfers can overlap later stages without adding read hooks to the FSDP implementation.
- `bucket_size_mib` defaults to 128 MiB. It caps the output of each Flat all-gather on each rank, including padding for uneven splits. The extra send buffer is bounded by this limit divided by subgroup size R. With R=4 each rank sends up to 32 MiB and receives up to 128 MiB. Whole broadcasts carry up to 256 MiB each by default. Larger local shards span multiple broadcasts without changing their owner.
- Large dense weights can span multiple buckets. Each rank updates its owned interval once and transfers it in segments. Bucket size does not affect optimizer state or DCP partitioning. Host Engram tables use a separate CPU SparseAdam optimizer.
- Trainer and standalone loops both call `optimizer.step()`. Before returning, the calling stream waits for every replica write. The same stream can then read weights, update an EMA or save a checkpoint.
- In a standalone loop, initialize distributed training and apply HSDP to both models before constructing the optimizer. Use identical layouts for restart. Finish gradient synchronization, unscaling and clipping before stepping. All replicas must agree on missing gradients and skipped steps. Plain tensors update locally by default. Supply `replica_groups={name: process_group}` for local tensors or ambiguous meshes.

```python
import torch
from hyper_parallel.core import distributed_checkpoint as dcp
from hyper_parallel.core.optimizer import OptimizerLeaf, build_sharded_optimizer

def make_optimizer(model):
    params = [p for p in model.parameters() if p.requires_grad]
    leaf = OptimizerLeaf(torch.optim.AdamW, [{"params": params, "lr": 1e-4}])
    return build_sharded_optimizer(model, {"adamw": leaf}, fp32_main_params=True)

optimizer = make_optimizer(model)
optimizer.zero_grad()
loss_fn(model(inputs), targets).backward()
optimizer.step()
dcp.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint_id=path)

restored = make_optimizer(restored_model)
target = {"model": restored_model.state_dict(), "optimizer": restored.load_template()}
dcp.load(target, checkpoint_id=path)
restored_model.load_state_dict(target["model"])
restored.load_state_dict(target["optimizer"])
```

Use collective HP DCP on all ranks. The optimizer exports local views. DCP chooses one writer per logical chunk across subgroups without gathering full masters. For asynchronous saves, call `dcp.async_save` and wait on `persist_completion.result()` before exiting or using the checkpoint. Exact continuation also requires scheduler, data and RNG state. Strict restore requires complete moments and masters. For weights-only loading, call `reload_model_params()` to initialize masters from the loaded model.

Built-in and third-party optimizers use the same [`ShardingPolicy`](../api/api_reference.md#optimizerpipeline-and-shardingpolicy). Pass a `states(group)` function when state depends on group options. For example, SGD declares `momentum_buffer` only for groups with momentum enabled.

For third-party optimizers use `OptimizerLeaf(factory, groups, policy)`. The factory receives local groups and must accept empty parameter lists. Map each persistent slot in `ShardingPolicy.states` to `StateSpec.like_parameter()`, `scalar_per_parameter(dtype)` or `custom(dtype=..., allocate=..., project=...)`. A custom projector returns a tensor of the local state's shape with DCP `chunk_info`. Declare flat only for independent elementwise updates. The adapter must implement any cross-parameter statistics and special communication. Optimizer swap, persistent quantized weights, live worker recovery, strided or ragged shards and closures are currently unsupported in this path.

## gradient scaling factor + clip_grad

```python
from hyper_parallel import fully_shard, init_device_mesh

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# Set the gradient scaling factor.
model.set_gradient_scaling_factor(scale_factor=0.5)

# clip_grad enhancement: align the clip_grad_norm_ reduction with each gradient's process group.
# This ensures correct clip_grad behavior in hybrid parallelism.
```

---

## Performance Recommendations

1. **Muon parameters**: Typically assign large projection parameters to Muon and embeddings, biases, and norms to AdamW.
2. **Learning rates**: Muon's learning rate is typically larger than AdamW's, for example 0.02 versus 3e-4.
3. **Warmup**: Use warmup_steps to increase the learning rate linearly from zero to its target.
4. **Weight decay**: The recommended AdamW weight_decay is 0.1.
5. **FSDP integration**: Optimizer states are sharded automatically under FSDP, without additional configuration.

## Sinkhorn and DeepSeek-V4.1 head-wise Muon

`hyper_parallel.core.optimizer.sinkhorn.Sinkhorn` is an independent
`torch.optim.Optimizer`. It maintains FP32 momentum and balances dense 2D
updates using row/column statistics. It has no weight decay. `steps` must be
positive and odd; `correction` multiplies the configured learning rate.

For distributed parameters, Sinkhorn reduces statistics along the mesh axes
that shard the corresponding matrix dimension. Replicated axes do not
participate in these reductions. Each HSDP replica retains its own momentum;
there is no replica ownership or parameter broadcast. Gradients must already
be reduced, and all shards of a matrix must agree on gradient presence.
Sparse gradients and Partial parameter/gradient layouts are unsupported.

The existing factory accepts optional keyword-only `sinkhorn_params` and
`sinkhorn_kwargs`, alongside the existing Muon and AdamW arguments:

```python
optimizer = get_hyper_optimizer(
    model,
    muon_params=matrix_params,
    adamw_params=scalar_params,
    sinkhorn_params=embedding_params,
    sinkhorn_kwargs={"lr": 2.6e-4},
)
```

The YAML builder `hyper_parallel.components.optim.Sinkhorn` partitions
trainable parameters by identity: embeddings and output heads go to Sinkhorn,
other matrices to Muon, and remaining parameters to AdamW. Normalization
parameters use AdamW regardless of dimensionality. Each optimizer config may
supply `param_patterns` to override routing; conflicting selectors across tied
aliases are rejected. `sinkhorn_config.param_groups` supplies nonoverlapping
pattern-selected overrides, such as a different embedding learning rate.
Frozen parameters and `excluded_param_ids` are excluded. Host sparse tables
must remain excluded and managed by their existing sparse optimizer.

This new builder applies AdamW decay to normalization weights by default;
biases, ordinary scalar/vector parameters and explicitly named scales do not
decay. `no_decay_params` overrides those exclusions. Existing AdamW and Muon
builders retain their original defaults.

DeepSeek-V4.1 supplies its own callback through
`hyper_parallel.models.deepseek_v41.adapter.optim.headwise_muon.build_reshape_fn`.
It takes `attention_head_dim` and `indexer_head_dim` and returns a callable for
Muon's existing `reshape_fn` option. The callback produces shared-storage head
views for attention `q_b_proj`/`kv_proj` and indexer `q_b_proj`/`wk`; other
parameters use the original matrix shape. Widths must match the actual model,
including cropped models. No head-wise options are added to the core Muon API.

See the [text example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml)
and [VLM example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml)
for nested callback configuration and Engram parameter groups. The examples
configure optimizer hyperparameters; they do not reproduce the report's full
training schedule. Resume with the same optimizer partition and head layout.

## Optional Gram Newton-Schulz backend

Set `muon_ns_backend` to select Gram NS with Quack acceleration:

```python
optimizer = get_hyper_optimizer(
    model, muon_params, adamw_params,
    muon_ns_backend="gram_quack",
)
```

| `muon_ns_backend` | Execution |
| --- | --- |
| `native` (default) | Native Muon NS or a configured `zeropower_fn`. |
| `gram` | Upstream Torch operations on CPU and CUDA. |
| `gram_quack` | Quack on Hopper/Blackwell CUDA when eligible. Uses the `gram` path on CPU and other CUDA devices. |

Both Gram options require `gram-newton-schulz` and support CPU/CUDA inputs.
NPU inputs raise a device error. Dependency loading, compilation, and execution
errors propagate.

The factory reads effective Muon parameter groups, including defaults and
`muon_kwargs`/group overrides. It preserves `legacy`, `asym5` or `custom`
coefficients and epsilon, and binds the longest requested iteration schedule.
Groups may use different step counts if their coefficient prefixes agree;
incompatible schedules/epsilons and an explicit `zeropower_fn` raise an error.
Empty Muon routing does not load the optional dependency. The factory uses
restart `(2,)` with compilation disabled. Use the manual factory below to
customize restart, kernel selection, and compilation.

Muon accepts a callable through `zeropower_fn`, also passed via
`get_hyper_optimizer(..., muon_kwargs={"zeropower_fn": callback, ...})`.
Use `hyper_parallel.components.functional.make_gram_newton_schulz` to adapt
Dao-AILab's optional Gram NS package. See the [functional installation and example](../../hyper_parallel/components/functional/README.md#gram-newton-schulz-for-muon).

The factory binds explicit coefficients, a positive epsilon and restart locations.
Pass the same coefficients/epsilon to Muon using `ns_variant="custom"`.
Muon's callback forwards only `steps`; it does not forward group coefficients or
epsilon. All groups must share the bound schedule and epsilon, though their step
counts may differ. Create the callback only when explicitly selecting this backend;
otherwise leave `zeropower_fn=None`. Explicit backend failures propagate.

The upstream FP32 normalization/FP16 iteration differs from native Muon's usual
BF16 NS path. Validate update accuracy and training convergence for your workload,
and measure performance after warmup separately from compilation costs. Recreate
the callback with the same backend and NS settings before loading a checkpoint.
Optimizer group state restoration does not rebind the callback or restore
compiled caches.
