# PP Pipeline Parallelism Guide

**English** | [简体中文](pipeline_parallel.zh.md)

HyperParallel provides pipeline parallelism, partitioning a model by layers into stages distributed across devices. It supports GPipe, 1F1B, and VPP schedules, with advanced features such as compute-communication overlap (overlap_b_f), PP+FSDP, and P2P prefetch.

## Core Concepts

| Schedule | Description | Bubble ratio |
|----------|------|-------------|
| GPipe | Run all micro-batch forwards before backwards | Larger |
| 1F1B | Alternate one forward and one backward | Smaller |
| VPP (Interleaved 1F1B) | Interleaved assignment with multiple virtual stages per rank | Smallest |
| MPipe (demo) | Split multimodal pipelines into encoder and LLM backbone stages, transposing encoder computation across PP ranks for parallel execution | Eliminates modality bubbles |

## API Overview

| Interface | Description |
|------|------|
| `PipelineStage` | Pipeline stage wrapper supporting dx/dw computation |
| `Schedule1F1B` | 1F1B schedule |
| `ScheduleGPipe` | GPipe schedule |
| `ScheduleInterleaved1F1B` | VPP (interleaved 1F1B) schedule |
| `ScheduleMPipeTranspose` | MPipe Transpose schedule |
| `MetaStep` / `MetaStepType` / `BatchDimSpec` | Scheduling unit abstractions |
| `CommComputeOverlap` | Two-thread compute-communication overlap coordinator |
| `HookCoordinator` / `HookRole` | COMM-first rendezvous primitives |

---

## Basic Usage

### 1. Standard 1F1B Schedule

```python
from hyper_parallel import PipelineStage, Schedule1F1B

# Wrap a partitioned module in PipelineStage.
stage = PipelineStage(split_model, stage_index, stage_num=4)

# Select the pipeline parallel schedule.
schedule = Schedule1F1B(stage, micro_batch_num=8)

# Execute.
x = DTensor.from_local(local_x, x_layout)
losses = schedule.run(x)
```

### 2. VPP (Interleaved 1F1B) Schedule

```python
from hyper_parallel import PipelineStage, ScheduleInterleaved1F1B

# Each rank owns multiple virtual stages in VPP.
schedule = ScheduleInterleaved1F1B(stages, micro_batch_num=8)
losses = schedule.run(*inputs)
```

### 3. MPipe (Transpose) Schedule

```python
from hyper_parallel import PipelineStage, ScheduleMPipeTranspose

# MPipe places an encoder or dataload-only identity on every PP rank.
stage = PipelineStage(stage_module, stage_index=rank, stage_num=pp_size)

schedule = ScheduleMPipeTranspose(
    [stage],
    micro_batch_num=8,
    preprocess_module=preprocess_module,
    num_transpose_layers=transpose_layer_num,
)

losses = schedule.run(local_batch)
```

---

## PP+FSDP/HSDP Integration

```python
from hyper_parallel import PipelineStage, ScheduleInterleaved1F1B, fully_shard, init_device_mesh

mesh = init_device_mesh(
    "npu", (pp_size, replicate_size, shard_size),
    mesh_dim_names=("pp", "replicate", "shard"),
)
parameter_mesh = mesh["replicate", "shard"]  # Use mesh["shard"] for FSDP.
stages = []
for stage_index, stage_model in local_model_chunks:
    fully_shard(stage_model, mesh=parameter_mesh)
    stage_model.set_reshard_after_forward(True)   # Release full parameters after forward.
    stage_model.set_reshard_after_backward(True)  # Release full parameters after backward.
    stage_model.set_requires_gradient_sync(True)  # ReduceScatter on each backward microbatch.
    stages.append(PipelineStage(
        stage_model, stage_index, total_stage_num, device=device,
        group=mesh["pp"].get_group(), mesh=mesh["pp"],
    ))
# The schedule synchronizes gradients across replicas on each stage's last backward.
schedule = ScheduleInterleaved1F1B(stages, micro_batch_num=8)
```

| Configuration | Reshard after forward | Reshard after backward | ReduceScatter per microbatch |
| --- | --- | --- | --- |
| ZeRO1 | `False` | `False` | `False` |
| ZeRO2 | `False` | `False` | `True` |
| ZeRO3 | `True` | `True` | `True` |
| Rebuild parameters, synchronize at the end | `True` | `True` | `False` |

PP+FSDP/HSDP support checklist

- [x] GPipe, 1F1B, and interleaved 1F1B
- [x] Full backward and split input/weight backward
- [x] Nested and grouped `fully_shard` units under a sharded stage root
- [x] Non-reentrant activation checkpointing
- [x] [HSDP gradient overlap](pipeline_parallel_overlap_b_f.md#hsdp-gradient-overlap)
- [ ] Forward-only HSDP stages
- [ ] Communication fusion (`comm_fusion=True`)
- [ ] Parameter or optimizer offload
- [x] Schedule-managed activation swap with sharded stages
- [ ] MPipe
- [ ] `torch.compile`

---

## Compute-Communication Overlap (overlap_b_f)

overlap_b_f pairs steady-state BWD and FWD into composite steps. A two-thread coordinator enables physical concurrency between EP A2A and computation:

```python
from hyper_parallel import ScheduleInterleaved1F1B, MetaStepType

# 1. Construct a schedule with B/F overlap and P2P overlap enabled.
schedule = ScheduleInterleaved1F1B(
    stages, micro_batch_num, overlap_p2p=True, overlap_b_f=True,
)

# 2. Attach hooks to every MoE layer.
overlap = CommComputeOverlap()
for i, layer in enumerate(moe_layers):
    layer.experts.dispatch = overlap.wrap_dispatch(layer.experts.dispatch)
    layer.experts.combine = overlap.wrap_combine(
        layer.experts.combine, is_last_layer=(i == len(moe_layers) - 1),
    )

# 3. Register the OVERLAP_B_F callback.
def callback(step, ctx):
    bwd_step, fwd_step = step.sub_steps
    overlap.run(fwd_fn=..., bwd_fn=...)

schedule.register_custom_function(MetaStepType.OVERLAP_B_F, callback)

# 4. Execute.
losses = schedule.run(*inputs)
```

### P2P Prefetch

`overlap_p2p=True` issues inter-stage P2P send/recv one step ahead, naturally overlapping it with computation in the current step:

```python
schedule = ScheduleInterleaved1F1B(
    stages, micro_batch_num, overlap_p2p=True, overlap_b_f=True,
)
```

### batched P2P transport

With overlap_b_f, duplex P2P (batch_isend_irecv) is enabled by default to reduce P2P communication calls:

```python
# Duplex batched P2P is enabled by default.
# forward-side P2P prefetch via batch_isend_irecv
```

---

## PP Activation Swap

With `swap=True`, the schedule transfers saved activations between the device and CPU by microbatch.
On FSDP/HSDP stages, parameter storage follows the sharding policy. On these stages, configure activation swap
through the schedule.

```python
from hyper_parallel import PipelineStage
from hyper_parallel.core.activation_memory import swap_wrapper
from hyper_parallel.core.pipeline_parallel.scheduler import ScheduleGPipe

for index, layer in enumerate(stage_model.layers):
    stage_model.layers[index] = swap_wrapper(layer)
stage = PipelineStage(stage_model, stage_index, pp_size, mesh=pp_mesh, device=device)
schedule = ScheduleGPipe([stage], micro_batch_num=8, swap=True)
```

---

## PipelineStage dx/dw Computation

PipelineStage supports independent computation of dx (input gradients) and dw (weight gradients):

```python
stage = PipelineStage(split_model, stage_index, stage_num=4)
# dx/dw are computed automatically during backward.
```

---

## variable-layer + mixed-recompute

overlap_b_f supports different layer counts across PP stages and mixed recomputation strategies:

```python
# Different stages may contain different numbers of layers.
# Mixed recomputation is handled correctly under overlap_b_f.
```

---

## Performance Recommendations

1. **micro_batch_num**: Typically set to 2×pp_size or 4×pp_size. Increasing it reduces bubbles but increases memory usage.
2. **overlap_b_f**: Enabling it for PP+EP can substantially reduce serialized compute-communication waits.
3. **overlap_p2p**: Enable it together with overlap_b_f to further reduce P2P communication latency.
4. **PP+FSDP**: Sharding parameters inside each stage with FSDP significantly reduces per-device memory usage.
5. **Batch divisibility**: The batch size must be divisible by micro_batch_num.

---

## Further Reading

- [PP overlap_b_f Design](./pipeline_parallel_overlap_b_f.md) — Detailed compute-communication overlap design
- [API Reference](../api/api_reference.md) — Detailed PP interfaces
