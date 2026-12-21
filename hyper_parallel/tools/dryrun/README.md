# HyperParallel Dry-run

`hyper_parallel.tools.dryrun` executes the configured training path with
FakeTensors and writes a PyTorch-memory-viz-compatible logical snapshot. Model
weights and activations are not allocated on an accelerator.

## Package Layout

- `config.py`: `DryRunConfig`
- `runtime.py` & `simulation.py`: worker rank identity, target/simulation device management, fake process group, and no-op stream/event simulation
- `data_adapter.py`: CPU batch probing, FakeTensor batch mocking (`DryRunBatchMocker`), and `DryRunDataAdapter`
- `memory_tracker.py`: `LogicalMemoryTracker` and atomic `write_memory_snapshot`
- `ops/`: FakeTensor operator registration (`ops/registry.py`) separated from built-in kernel implementations (`ops/fake_kernels.py`)
- `patches/`: process-local patches separated into `patches/trainer/` (model builder, distributed, optimizer, host scalars) and `patches/models/` (MoE routing, loss parallel, plus `register_model_patch` for model-specific modules)
- `runner.py` & `__main__.py`: end-to-end orchestrator (`HyperModelsDryRunRunner`) and CLI

## Run

Launch with `torchrun` for the cluster shape being simulated, exactly as a real
run is launched. Every worker resolves the same YAML, and only the rank named by
`dry_run.rank_id` (default `0`) executes; the others exit without loading the
training stack whenever the rank can be decided up front (see below):

```bash
torchrun --standalone --nproc_per_node=8 -m hyper_parallel.tools.dryrun path/to/training.yaml
```

The YAML uses the normal trainer sections plus optional dry-run settings:

```yaml
dry_run:
  rank_id: 3            # the only rank this launch simulates
memory:
  enable: true
  save_path: "outputs/dry_run"
  dump_ranks: [3]
```

Migrating an older recipe: `dry_run.ranks` is no longer accepted — a recipe
that still carries it, including the common `ranks: [0]`, fails at parse time.
Delete `ranks` and set one `rank_id`; a list of ranks becomes one launch per
rank instead of one launch covering all of them.

Cluster size is taken from the launcher, so it is not configured here:
`world_size` is what `torchrun` derives from `nnodes * nproc_per_node`. To cover
another rank, launch the same command with a different `rank_id`; every run
writes its own `<memory.save_path>/rank_{rank}/memory.pickle` when
`memory.enable` is `true` and the rank is listed in `memory.dump_ranks`, where
`rank` is the rank this process plays — the runner asserts it equals `rank_id`,
so the directory name and the configured rank cannot disagree.

`target_device` defaults to `npu` and can be omitted unless simulating GPU
(`target_device: cuda`). Step count comes from the normal `training.train_iters`
or `training.train_samples` settings.

Dry-run reuses the trainer `memory` section for snapshot persistence: when
`memory.enable` is `true` and the worker rank is listed in `memory.dump_ranks`,
a logical snapshot is written to `<memory.save_path>/rank_{rank}/memory.pickle`.
After every simulated run the logical memory summary is logged in the real-run
per-step format (`Memory usage step=N global_rank=R tp_rank=T dp_rank=D
max_memory_reserved=P max_memory_allocated=P`, where `P` is the logical peak
bytes; the logical tracker has no caching allocator, so reserved equals
allocated), so the pickle file is not required to read memory usage.
`memory.start_step`, `memory.end_step`, `memory.stacks`, and `memory.mem_info`
control the real allocator profiler and do not narrow the dry-run trace.
`rank_id` must be in `[0, world_size)`; it selects the single
worker that executes, and the runner asserts that worker really is the configured
rank. A `rank_id` outside the launched world size fails at startup instead of
letting every worker exit `0` without a snapshot.

Device ordinals are not simulated: a dry-run process never binds a card, so
model construction, optimizer staging, gradient reduction, and the dataloader
all take the ordinal from the accelerator backend's `current_device()`, which is
`0` for every rank of a simulated launch. `rank_id` only decides which rank's
shard and collective topology the process plays; it has no effect on the device,
and the snapshot records it in its metadata rather than through a device number.
On a host where the NPU backend answers `0`, a snapshot's `devices` key is
therefore `npu:0` even when `rank_id` is 7 — that key is an example, not a
contract: a CUDA launch reports `cuda:0`, and a launch that fell back to CPU
reports `cpu` without an ordinal. Read the key from `devices` rather than
assuming `npu:0`.

When `rank_id` can be read before the training stack loads — from the YAML, or
from a `--dry_run.rank_id=...` override — workers that are not the simulated
rank stop before anything imports torch, so `--nproc_per_node` does not have to
match the devices this host owns: the launch asks for one worker per simulated
rank, and only the simulated one loads the accelerator stack. Simulating rank 3
of an 8-rank job on a one-card host therefore keeps one live process on one card
and leaves the other seven as short-lived processes that never touch a device.
An opaque whole-section override (`--dry_run=...`) cannot be read that cheaply:
every worker then goes through the full parser and the skip happens after the
accelerator stack is loaded. The selected rank and the snapshot are the same;
only the saving is lost.

## Add A Custom Operator

If dry-run reports `UnsupportedOperatorException`, register a shape-only
FakeTensor kernel through `ops/registry.py` (`register_fake_op`). Do not copy
values or launch device work:

```python
# my_project/dryrun_ops.py
import torch

from hyper_parallel.tools.dryrun import register_fake_op


@register_fake_op("custom::my_forward")
def my_forward_fake(input_tensor, weight, *, scale=1.0):
    del weight, scale
    return torch.empty_like(input_tensor)
```

Import that module from the model integration code before dry-run constructs
the model.

## Model Value-Dependency Patches

FakeTensor removes runtime values, so data-dependent routing and control flow
use explicit model patches:

1. **Class-level static patches** (e.g. CSA2 or Engram lookup): register once
   at import time via `register_model_patch("my_model.component", installer)`.
2. **Instance-level patches** that depend on the built `model` and `mesh`
   (e.g. MoE routing mode): call `install_moe_replay` in the model builder:

```python
from hyper_parallel.tools.dryrun import install_moe_replay, register_model_patch

register_model_patch("my_model.custom_layer", install_custom_layer_patch)


def build_my_model(distributed_setup, **kwargs):
    model = ...  # parallelized model
    install_moe_replay(model, distributed_setup.mesh_context, "balanced")
    return model
```

Replay modes for routed experts are `balanced`, `hotspot`, and `explicit` (with
`source_expert_loads`).

The built-in DeepSeek-V4.1 example is in
`hyper_parallel/tools/dryrun/examples/deepseek_v41.yaml`.
