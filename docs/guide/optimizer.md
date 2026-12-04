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

Optimizer states are sharded automatically when used with FSDP/HSDP:

```python
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.core.optimizer import get_hyper_optimizer

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# After FSDP sharding, optimizer states are also sharded automatically.
optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_param_groups,
    adamw_params=adamw_param_groups,
    ...
)
```

### Muon HSDP replica deduplication

Within each HSDP replicate group, Muon assigns each parameter to an owner. The
owner maintains momentum, computes the update, and broadcasts the updated
parameter to the group.

Muon enables replicate group splitting when a replicate group has more ranks
than there are visible devices on the local node. With splitting enabled,
`hsdp_replica_count` specifies a positive integer subgroup size. If the value is
smaller than a replicate group, it must evenly divide that group's size. The
default `None` lets Muon infer the size from the topology.

When splitting is enabled, set `hsdp_replica_count=1` to use one-rank subgroups.
Each replica then maintains its own momentum and computes its own updates,
skipping Muon's replicate broadcasts and increasing per-replica optimizer state
and computation. Use the same value on all participating ranks.

```python
from hyper_parallel.core.optimizer.muon import Muon

optimizer = Muon(muon_param_groups, hsdp_replica_count=1)
```

When using `get_hyper_optimizer`, pass `muon_kwargs={"hsdp_replica_count": 1}`.

If all replicate groups fit within the local device count, Muon keeps the
original groups and ignores the explicit value. For example, on a single node
with eight visible devices and a `replicate=2, shard=4` mesh, each replicate group
has two ranks, so setting `hsdp_replica_count=1` leaves deduplication enabled.

---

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

## Built-in Gram Newton-Schulz

Enable Gram iteration through Muon's `ns_algorithm` setting:

```python
optimizer = get_hyper_optimizer(
    model, muon_params, adamw_params,
    muon_kwargs={"ns_algorithm": "gram"},
)
```

The default is `"standard"`. The built-in Gram path uses PyTorch operations
and reads the coefficient schedule, steps, and epsilon from each Muon group.
When enabled, non-square matrices use Gram iteration and square matrices use
the upstream standard recurrence. Both use FP32 normalization and FP16
iteration, then restore the input dtype. The built-in Gram path restarts once
after step two by default. Set `gram_newton_schulz_reset_iterations` in
`muon_kwargs` to a sequence of completed step counts such as `[1, 4]`.
An empty sequence disables restarts. Use the same algorithm and restart
settings when resuming from a checkpoint. Built-in Gram requires the default
`muon_ns_backend="native"` and `zeropower_fn=None`.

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
