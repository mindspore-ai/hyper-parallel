# HyperParallel Dry-run

`hyper_parallel.tools.dryrun` executes the configured training path with
FakeTensors and writes a PyTorch-memory-viz-compatible logical snapshot. Model
weights and activations are not allocated on an accelerator.

## Package Layout

- `config.py`: `DryRunConfig` and `DryRunSnapshotConfig`
- `runtime.py` & `simulation.py`: worker rank identity, target/simulation device management, fake process group, and no-op stream/event simulation
- `data_adapter.py`: CPU batch probing, FakeTensor batch mocking (`DryRunBatchMocker`), and `DryRunDataAdapter`
- `memory_tracker.py`: `LogicalMemoryTracker` and atomic `write_memory_snapshot`
- `ops/`: FakeTensor operator registration (`ops/registry.py`) separated from built-in kernel implementations (`ops/fake_kernels.py`)
- `patches/`: process-local patches separated into `patches/trainer/` (model builder, distributed, optimizer, host scalars) and `patches/models/` (MoE routing, loss parallel, plus `register_model_patch` for model-specific modules)
- `runner.py` & `__main__.py`: end-to-end orchestrator (`HyperModelsDryRunRunner`) and `torchrun` CLI

## Run

Launch with `torchrun` matching the target `WORLD_SIZE`; each worker reads the
same YAML and only ranks listed in `dry_run.ranks` (default `[0]`) execute:

```bash
torchrun --standalone --nproc_per_node=8 -m hyper_parallel.tools.dryrun path/to/training.yaml
```

### Large-scale dry-run without a full cluster (`hyperdryrun`)

`torchrun --nnodes=1024 --nproc_per_node=8` waits for every node to rendezvous
and starts all 8192 processes even when only `dry_run.ranks: [0]` is collected.
The `hyperdryrun` console script (issue #1843) is a `torchrun`-compatible
launcher that starts **only** the target ranks on the current host:

```bash
# Simulate an 8192-rank topology but run only dry_run.ranks (e.g. [0, 7]).
hyperdryrun --nnodes=1024 --nproc_per_node=8 path/to/training.yaml

# Or set the virtual world size directly (CLI > YAML dry_run.world_size > env).
hyperdryrun --world_size=8192 path/to/training.yaml --dry_run.ranks='[0, 7]'
```

It accepts `--nnodes`, `--nproc_per_node`/`--nproc-per-node`, `--node_rank`,
`--world_size`, `--standalone` and safely ignores rendezvous-only options
(`--rdzv_backend`, `--rdzv_endpoint`, `--rdzv_id`, `--module`, ...), so existing
training launch scripts can swap `torchrun` for `hyperdryrun`. Each worker gets
`RANK`/`WORLD_SIZE`/`LOCAL_RANK` injected exactly as under `torchrun`; a single
target rank runs in-process, multiple ranks spawn one subprocess each. With
`--node_rank`, only ranks in that node's slice run, avoiding duplicate
`rank_{rank}/memory.pickle` writes across nodes. `python -m
hyper_parallel.tools.dryrun` under real `torchrun` remains unchanged.

The YAML uses the normal trainer sections plus optional dry-run settings:

```yaml
dry_run:
  ranks: [0, 7]
  world_size: 8192  # optional virtual cluster size for hyperdryrun
  snapshot:
    path: "outputs/dry_run"
    stack_depth: 64
```

`target_device` defaults to `npu` and can be omitted unless simulating GPU
(`target_device: cuda`). Step count comes from the normal `training.train_iters`
or `training.train_samples` settings.

`snapshot.path` is the output root (`rank_{rank}/memory.pickle` is created
under it automatically); setting `snapshot.path: null` keeps the snapshot in
memory without writing a pickle. `snapshot.stack_depth` controls Python
allocation stack depth (`0` disables stack capture to reduce overhead for very
large models). `ranks` must be unique, non-negative, and smaller than the
launched `WORLD_SIZE`.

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
