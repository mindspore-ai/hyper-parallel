# HyperParallel Dry-run

`hyper_parallel.tools.dryrun` runs the configured training recipe on one python
process and one card while standing for a whole simulated topology. The
`dry_run` block picks one of two levels:

- **level 1** (default): fake collectives with real compute. Kernels,
  allocator, weights and data are real; peer-dependent steps are replaced by a
  `with` block of runtime patches (`runtime_patches.py`) that is active only
  for the duration of the run, so production modules keep their normal code.
- **level 0**: fake collectives with fake compute. The existing
  `HyperModelsDryRunRunner` executes the training path on FakeTensors and
  writes a PyTorch-memory-viz-compatible logical memory snapshot; model weights
  and activations are not allocated on an accelerator.

Both levels are configured with the same block and launched the same way, with
python instead of `torchrun`.

## Package Layout

- `config.py`: level-0 `DryRunConfig` (`rank_id`, `target_device`)
- `runtime.py` & `simulation.py`: worker rank identity, target/simulation device management, fake process group, and no-op stream/event simulation
- `data_adapter.py`: CPU batch probing, FakeTensor batch mocking (`DryRunBatchMocker`), and `DryRunDataAdapter`
- `memory_tracker.py`: `LogicalMemoryTracker` and atomic `write_memory_snapshot`
- `ops/`: FakeTensor operator registration (`ops/registry.py`) separated from built-in kernel implementations (`ops/fake_kernels.py`)
- `patches/`: process-local patches separated into `patches/trainer/` (model builder, distributed, optimizer, host scalars) and `patches/models/` (MoE routing, loss parallel, plus `register_model_patch` for model-specific modules)
- `runner.py`: end-to-end level-0 orchestrator (`HyperModelsDryRunRunner`)
- `entry.py`: unified runner `run_dry_run` dispatching each simulation level (level 1 training path and level-0 bridge)
- `runtime_patches.py`: `dry_run_patches()` context manager with the level-1 replacements
- `__main__.py`: CLI entry point; delegates a unified `dry_run` block to `run_dry_run`

## Run

Start with plain python. The `dry_run` block in the YAML is the switch; an
empty block defaults to level 1, rank 0 and world size 8:

```bash
python examples/training_demo/train_text.py path/to/training.yaml
python -m scripts.train_lm path/to/training.yaml --dry_run.rank_id=3 --dry_run.world_size=8192
python -m hyper_parallel.tools.dryrun path/to/training.yaml --dry_run.level=0
```

A recipe without a `dry_run` block is a real run. The block accepts only three
fields:

```yaml
dry_run:
  level: 1               # default 1; 0 is the FakeTensor logical-memory dry run
  rank_id: 3             # default 0; the global rank this process stands for
  world_size: 8192       # default 8; rank count of the simulated world
memory:
  enable: true           # level-0 snapshot persistence, same section as a real run
  save_path: "outputs/dry_run"
  dump_ranks: [3]
```

`level`, `rank_id` and `world_size` all have defaults, so `dry_run: {}` enables
the simulation with level 1, rank 0 and world size 8. Enabling the block
upgrades whatever real backend the recipe names (`hccl`, `nccl`, `gloo`, ...)
to the fake backend; naming `training.backend: fake` without a `dry_run` block
is rejected. `rank_id` must be in `[0, world_size)`.

The launcher must be a single process. A `torchrun` launch (several processes)
is refused; start the run with `python`. The simulated identity is written to
`RANK`, `WORLD_SIZE` and `LOCAL_RANK=0` before the trainer starts, and the
checkpoint directory gets a per-rank `rank_{n}` suffix so simulations of
different ranks started against one recipe do not overwrite each other.

The codegen sidecar follows the real entry point: `scripts/train_lm.py` and
`scripts/train_vl.py` start it in a real run, so their dry-run branches call
`run_dry_run(config, ..., start_codegen_sidecar=True)`;
`examples/training_demo/train_text.py` does not start it in a real run, so its
dry run leaves it off. `python -m hyper_parallel.tools.dryrun` does not mirror
a specific entry point and leaves the sidecar off unless started through an
entry point that starts it. Level 0 never starts the sidecar.

The trainer is declared by the entry point: `run_dry_run(config,
trainer="text")` (the default) runs `TextTrainer`, and `run_dry_run(config,
trainer="vlm")` runs `VLMTrainer`. Level 1 supports both; level 0 only
supports `trainer="text"` and rejects the rest. For VLM, level 1 supports
`pp_size == 1` recipes; `encoder_parallel.enabled=true` is supported too,
because the level-1 encoder patches fill peer all-gather slots with zeros,
preserve the local receive and backward buffers, and pack each rank's own CPU
patches while retaining the real bounded TP staging allocation. Encoder
values are not a real run's, and allocator peaks still require same-rank
real-run comparison.

For leader projection, the real encoder uses a global MAX for both encoder
activity and its projector slot count. A dry run only sees the simulated
decoder parent group's batch and uses the largest bucket in that group.
If another group has images while this group has none, the dry run may skip
dummy encoder work; if another group has more images in a bucket, it may run
fewer projector calls. Representative ranks with matching batch-global
activity and slot counts should be selected for comparison. Do not treat
local tensor-shape parity as a guarantee of global memory parity.

The remaining refusals (`checkpoint.is_async`,
`dataloader.load_balance`, `checkpoint.restore_from`) are shared with text.

Level 1 keeps the real loop: only the steps whose value needs peers are
patched inside `run_dry_run`
(`hyper_parallel.tools.dryrun.runtime_patches.dry_run_patches`) and restored
afterwards, namely collectives the fake backend leaves unwritten, the index
cache download owned by a rank-0 peer, and expert-ID mapping, plus the
encoder variable all-gather, batch transport and projector call count.
Behavior the fake backend already answers (gather duplicates, no-op barriers
and broadcasts) is left untouched. For level 1, `checkpoint.is_async`,
`dataloader.load_balance` and `checkpoint.restore_from` need peers and are
rejected at configuration time; level 0 keeps its original validation in
`HyperModelsDryRunRunner`. Validation is level-scoped: level 1 never inherits
the FakeTensor runner's refusals (for example `compile`, PEFT or
`auto_offload`), and level 0 never inherits the level-1 refusals.

In level-1 eager execution, the scoped Torch `dist.all_to_all_single`
patch preserves the existing destination and native work handle for valid
receive-only fake exchanges by filling unavailable peer rows with zeros.
It also covers the synchronous autograd helper's inverse exchange. The
shared differentiable async helper needs a separate patch because it uses
functional collectives. Other traffic and real process groups use the
original collectives. These patches do not simulate numerical equivalence;
direct functional collectives in compiled/FX paths are not covered.

For level 0, `memory.enable: true` with the simulated rank in
`memory.dump_ranks` writes `<memory.save_path>/rank_{rank}/memory.pickle`, and
the logical memory summary is logged in the real-run per-step format
(`Memory usage step=N global_rank=R tp_rank=T dp_rank=D
max_memory_reserved=P max_memory_allocated=P`, where `P` is the logical peak
bytes). `memory.start_step`, `memory.end_step`, `memory.stacks`, and
`memory.mem_info` control the real allocator profiler and do not narrow the
dry-run trace.

Device ordinals are not simulated: a dry-run process never binds a card
through `rank_id`, and the level-0 snapshot's `devices` key reports the
backend's device type and ordinal (for example `npu:0`), not the simulated
rank.

The built-in DeepSeek-V4.1 level-0 example is in
`hyper_parallel/tools/dryrun/examples/deepseek_v41.yaml`.

## Add A Custom Operator

If level 0 reports `UnsupportedOperatorException`, register a shape-only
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
