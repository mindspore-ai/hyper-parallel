# VPP Example (Config-Driven Graph Pipeline Parallel)

Virtual pipeline-parallel (VPP) training with HyperParallel graph mode. A
`TrainerConfig` YAML drives `TextTrainer`; the joint forward+backward FX graph
is sliced into per-rank *virtual* stages by `PpPass` — **at graph level**, in
contrast to torchtitan, which splits the model itself (deepcopy + layer
deletion) before wrapping chunks in `PipelineStage`.

The shipped config runs **2 physical ranks × 2 chunks = 4 virtual stages**
with `ScheduleInterleaved1F1B`: rank `r` owns virtual stages
`r, r + pp_size, ...`, and the schedule interleaves forwards/backwards across
those chunks.

## Quick start

```bash
cd hyper_parallel/compile/examples/pipeline_parallel

# 2 physical ranks, 2 virtual stages each (4 virtual stages total)
bash run_2cards.sh

# or manually from the repository root:
torchrun --nproc_per_node=2 scripts/train_lm.py \
    hyper_parallel/compile/examples/pipeline_parallel/config.yaml
```

The launcher uses the shared `scripts/train_lm.py` entry, exactly like the
other graph-mode examples. `training.backend: nccl` is auto-mapped to `hccl` on
NPU and `gloo` on CPU, so the same config runs on every platform.

## Files

- `config.yaml` — the complete `TrainerConfig`: toy model, synthetic data,
  graph capture, and pipeline topology.
- `model.py` — toy causal LM plus the minimal model adapter that advertises
  its top-level `layers` container for eager/graph PP.
- `data.py` — constant synthetic batch / collator / get-batch targets.
- `run_2cards.sh` — 2-rank launcher for `scripts/train_lm.py`.

## Pipeline config

Eager and graph mode read the same YAML fields:

```yaml
accelerator:
  pp_size: 2                    # physical pipeline ranks
pipeline:
  schedule: interleaved_1f1b
  virtual_stages_per_rank: 2    # pp_size * 2 == 4 virtual stages
  split_points: [1, 2, 3]       # eager PipelineConfig.split_points
training:
  global_batch_size: 8
  micro_batch_size: 4
compile:
  enabled: true
  use_joint_graph: true
fsdp_config:
  dp_shard_size: 1              # pure PP
```

`build_pass_config_from_trainer_config` projects these onto graph-mode
`PassConfig`:

| TrainerConfig | PassConfig |
|---|---|
| `accelerator.pp_size` | `pp_enabled` / `pp_degree` |
| `pipeline.schedule` | `pp_schedule` (`mpipe` is eager-only) |
| `pipeline.virtual_stages_per_rank` | `pp_chunks` |
| `pipeline.split_points` | `pp_split_points` |
| `training.micro_batch_size` | `pp_microbatch_size` |

`split_points` are global decoder-layer indices relative to the model
adapter's `layers_fqn` (here `layers`), matching eager `partition_model`.
`PpPass` cuts the graph at the same virtual-stage boundaries, including
embedding/norm/head sibling ownership. Omit `split_points` to use the generic
automatic even-by-layers split.

## How it works

```text
TrainerConfig YAML
        │  TextTrainer (optimizer / data / train loop)
        ▼
GraphCompiler: joint fwd+bwd trace + PassConfig projection
        │  FSDPPass (off here) / PpPass
        ▼
per-virtual-stage slices: fwd_gm + bwd_gm  ── boundary act/grad via isend/irecv
        │
        ▼
ScheduleInterleaved1F1B installed as a call_module node in the graph stub
        │
        ▼
TextTrainer calls graph_module(*state, *inputs); user inputs are routed by
dataflow to every stage that consumes them (no arity constraint)
```

1. **Config projection** — the Trainer topology is projected onto
   `PassConfig`; no example-local training loop or stage plan.
2. **Node → virtual-stage attribution** — every FX node maps to a virtual
   stage via `nn_module_stack`; parameters are attributed by FQN ancestor
   walk against the stage plan.
3. **Boundary detection** — activations crossing a cut ship forward;
   gradients ship backward.
4. **Graph surgery** — each virtual stage is sliced into forward/backward
   subgraphs; forward outputs become backward placeholders.
5. **Live-model pruning** — foreign-stage submodules are removed in place, so
   `model.parameters()` / the optimizer see only this rank's virtual stages.
6. **Schedule install** — `ScheduleInterleaved1F1B` is installed as a
   `call_module` node and survives recompiles.

## Constraints

- **Pure PP by default**: `fsdp_config.dp_shard_size: 1`. The PP+DP hybrid
  reuses the Trainer's eager `MeshContext.pp_mesh` (which also enables PP+HSDP
  and PP+TP/CP); without a context it falls back to the compiler's 2-D
  `(pp, DP)` mesh, which requires `pp_size * dp_degree == world_size` and
  supports FSDP/DDP only.
- **Graph PP is eager-adapter aligned for explicit cuts**:
  `pipeline.split_points` requires the model adapter's `layers_fqn`. The toy
  model registers a minimal adapter in `model.py`; without an adapter, omit
  `split_points` and let the graph auto split run.
- **Whole optimizer step per graph call**: `TextTrainer` hands every
  microbatch of one optimizer step to
  `GraphCompiler.forward_backward_micro_batches`, matching eager
  `pipeline_forward_backward`. Each microbatch's inputs are forwarded
  verbatim (no step-batch concatenation or slicing copy); the schedule
  indexes them directly, so per-microbatch (0-dim/scalar) inputs behave as in
  eager. The graph is still traced once on the first microbatch, so every
  microbatch in a step must share its tensor shapes (a shape mismatch is
  rejected up front; dynamic tracing relaxes this); `training.micro_batch_size`
  still defines the per-microbatch sample count used for the `1f1b`
  microbatch-count check. Non-tensor inputs (Python `int`/`bool`/`str`/`None`)
  are baked into the graph as constants, so a value that drives Python control
  flow selects one branch at trace time: keep them identical across every
  microbatch and step, or a same-type change (e.g. `False` -> `True`) is
  rejected instead of silently replaying the first branch.
- **MPipe** is eager-only. `1f1b` is available for graph PP whenever one
  optimizer step yields at least `pp_size` microbatches
  (`global_batch_size // micro_batch_size`, an upper bound before the
  data-parallel split); otherwise use `gpipe` or `interleaved_1f1b`. (`vpp`
  only exists as a `PassConfig.pp_schedule` alias, not as a
  `pipeline.schedule` value.)
- **Tied input/output embeddings are rejected** for every graph PP path
  (manual plan, explicit `split_points`, auto split): the shared
  embedding/`lm_head` weight would land on different stages and the per-rank
  copies would diverge without cross-stage gradient sync. Set
  `tie_word_embeddings=False` or run without PP.
- **No decoder-loop-shared siblings**: an `nn_module_stack`-traced module that
  lives beside the layer container but feeds every layer (e.g. a
  `rotary_emb`/position-embedding sibling) is assigned to a single stage by the
  split, so its output would have to flow backwards across a cut. `PpPass`
  rejects that dataflow; recompute such a module per stage or keep it out of
  the pipeline split. Simple `embed → layers → norm/head` models are fine.
- The whole-step Trainer entry (`forward_backward_micro_batches`) has the
  loss-owning stage broadcast its per-microbatch rows, so every pipeline rank
  reports the same step loss and metrics. The single-call `forward_backward`
  entry keeps the legacy last-stage-only view (zeros elsewhere).
- The graph PP schedule returns the loss plus the traced `loss_dict` metrics
  from the last virtual stage. Metrics that are not last-stage forward values
  are dropped with a warning (the loss is still reported and normalized).
  Because the graph is traced once, every microbatch in every step must export
  the same metric key set; eager PP may vary the keys per microbatch, graph PP
  cannot.
