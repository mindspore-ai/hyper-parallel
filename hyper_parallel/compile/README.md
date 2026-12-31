# HyperParallel Graph Mode

Graph-mode architecture for automatic parallelization with FSDP.

> **Note**: The `compile/` subpackage relies on a patched autograd engine for
> joint-graph capture (see Limitations). Its `torch.*` imports — including
> `torch.fx.experimental` and `torch._guards` — are therefore intentional.

## Core Concept

**User**: Write model code + parallel configuration
**Framework**: Graph capture → DP/PP partitioning → Communication-compute overlap → Execution

## Architecture

### Layer 1: Configuration

```python
from hyper_parallel.compile import PassConfig

# Parallel configuration
pass_config = PassConfig(enable_overlap=True)
```

### Layer 2: Graph Capture

`trace_model_graph` captures forward + backward into a joint FX graph:

- Parameters/buffers are static inputs (placeholders), not `get_attr` nodes
- `torch.autograd.grad` runs inside the traced function
- Uses `FakeTensorMode` + `make_fx` for symbolic tracing
- Unused parameters have `None` gradients after replay. For each parameter, usage must remain fixed across
  replays and agree across all ranks in its gradient reduction groups. The compiler does not check this
  condition. Mismatches can discard gradients or cause deferred collectives to hang.

### Layer 3: Pass Pipeline

```text
DeadCodeElimination → CanonicalizeGraph → [AC + swap: ActivationCheckpointPass]
    → FSDPPass → [Bucketing: FsdpBucketingPass]
    → AutoOverlapPass → FsdpOverlapPass → [PP: PpPass] → [Inductor: InductorPass]
```

`PpPass` runs last among the graph-level passes so every pass still sees the
joint graph; it then replaces it with the schedule stub. `InductorPass`
(when `inductor_mode` is enabled) is TERMINAL: it lowers the graph to
TorchInductor kernels, after which the FX graph wraps the compiled callable
and no further graph-level pass may run. With PP enabled it compiles the
schedule's per-stage forward/backward subgraphs instead of the stub (see
below).
With Inductor and PP disabled, optional `ACLGraphPass` captures the final
scheduled FX regions after FSDP and communication scheduling.

**ActivationCheckpointPass** (static-graph activation checkpointing,
`PassConfig.ac_mode`):

- Runs on the plain joint graph BEFORE `FSDPPass`, following torchtitan
  graph_trainer's tag + rematerialize design: forward nodes are tagged with
  a `CheckpointPolicy`, then every tagged node the backward consumes is
  duplicated in front of its earliest backward consumer and the backward
  consumers are redirected to the duplicate. The forward original is freed
  at its last forward use (FX codegen drops dead locals), and the value is
  rebuilt during backward instead of being held across the whole step
- Reuses the dynamic-graph configuration vocabulary
  (`hyper_parallel/trainer/config` `activation_checkpoint:` section):
  `mode: off / full / selective / hybrid` maps to `ac_mode`, the full-mode
  `recompute_layer` selector becomes `ac_layer_indices`, and the selective
  `recompute` module/region targets become `ac_selective_recompute_*`, so
  graph recomputes the same modules as the eager path. `hybrid` composes the
  two: the `full.recompute_layers` blocks plus the selective targets
  recompute, while `full.exclude_region.save` modules stay saved inside the
  full-layer scope (`ac_save_regions`). Excluded layers must fall inside the
  full recompute selection, mirroring eager `FullCheckpointConfig`.
  `swap_inputs` / `allow_cache_entry_mutation` are ignored with a warning (no
  eager checkpoint cache exists in graph mode), and `selective.swap` /
  `full.exclude_region.swap` regions are not supported yet and are ignored
  with a warning
- The recompute scope and the per-layer boundary units are the discovered
  transformer blocks — the same HuggingFace-marker discovery the eager path
  requires — so a model is AC-eligible in both modes under the same
  contract. Nodes outside the blocks (embedding, head, the `train_fn` loss
  chain) always stay saved. For `full`, without a selector every discovered
  block recomputes; `ac_layer_count` / `ac_layer_indices` narrow the scope to
  the chosen blocks. For `selective`, only the declared target modules
  recompute. For `hybrid`, the selected full blocks and the selective target
  modules recompute, with `ac_save_regions` kept saved
- `"full"` recomputes every scoped node; `"selective"` recomputes every node
  inside the declared target modules and saves everything else; `"hybrid"`
  unions the selected full blocks with the selective targets and honors the
  save exclusions, matching the eager module/region wrapping semantics
- Always saved regardless of mode: RNG ops (the graph cannot replay random
  state), in-place mutations, their forward consumers, and the mutated
  tensor's forward readers, SymInt scalars, and full-block nodes read forward
  across a block boundary (their original stays alive anyway, so recomputing
  them would be pure waste). Selective-target outputs are exempt and recompute
  in backward like an eager module wrap, so `lm_head` logits / embedding
  outputs / router scores are freed at their last forward use and rebuilt
  during backward instead of spanning the whole step
- Recompute duplicates carry `autograd_backward`, so `FSDPPass` counts them
  as backward consumers and inserts the backward re-gather for them;
  `PpPass` phase classification and the overlap passes inherit the rewrite
  value-level
- Graph mode skips the eager model-build checkpoint wrapper for the same
  `activation_checkpoint` section: `ActivationCheckpointPass` owns recompute,
  so a custom factory must not also wrap its blocks eagerly

Trainer configuration (graph mode reuses the eager section):

```yaml
activation_checkpoint:
  mode: full            # off (default) / full / selective / hybrid
  full:
    recompute_layer: [0, 1, 2, 3]   # projected to ac_layer_indices
    exclude_region:
      save:
        self_attn: [1]   # projected to ac_save_regions (stays saved)
# or, matching the eager selective targets:
# mode: selective
# selective:
#   recompute:
#     mlp: [0, 1]      # layer-relative module targets -> ac_selective_recompute_regions
#     norm: [2]
# or both (disjoint full/selective layers):
# mode: hybrid
# full:
#   recompute_layer: [0-19]
# selective:
#   recompute:
#     mlp.gate: [20-39]
```

`full.recompute_layer` follows the trainer schema (integer indices and closed
ranges such as `"1-3"`); graph mode consumes the normalized indices.
`full.exclude_region.save` modules must sit inside the full recompute layers.

Or drive it directly: `PassConfig(ac_mode="full", ac_layer_count=8)` or
`PassConfig(ac_mode="selective", ac_selective_recompute_regions=[("mlp", [0, 1])])`,
or `PassConfig(ac_mode="hybrid", ac_layer_indices=[0, 1],
ac_selective_recompute_modules=["lm_head"], ac_save_regions=[("self_attn", [1])])`.
Layer selectors require the model to advertise the HuggingFace
`gradient_checkpointing` marker on a repeated block container (the same
contract as the eager path).

**Activation swap** (`ActivationCheckpointPass` + `apply_swap_offload`):

- Graph offload follows the eager `activation_checkpoint.*.swap` configuration.
  Full mode uses `full.exclude_region.swap`; selective/hybrid modes use
  `selective.swap`; swap-only selective configs are supported. Recompute,
  save-exclusion (`full.exclude_region.save`), and swap regions resolve
  through the eager `resolve_activation_plan` helper, so both modes pick the
  same modules and validate the same conflicts.
- Swap regions stay saved (never recomputed), exactly like eager
  `CheckpointExcludeWrapper(swap=True)` / `SwapWrapper`. `ac_swap` tags on
  forward nodes select candidates; in-place writes and storage aliases are
  still guarded (only the storage owner is offloaded, aliases replay onto the
  reloaded value).
- Forward inserts `cpu = ao.offload(gpu)` right after the producer and the
  group `ao.wait_tensor(cpu, keepalive=gpu, last_use_of_storage=...)` at the
  swap group's forward boundary. Backward inserts `gpu = ao.reload(cpu,
  device)` plus a wait before the group's first backward consumer and
  prefetches each reload one swap group earlier, mirroring the eager
  layer-chain H2D prefetch. The final swap group is skipped, matching eager
  `SwapManager.is_last_group`. Contiguous activations reload from the host
  tensor, so dynamic shapes add no guard and bake no `SymInt`; a non-contiguous
  static activation (e.g. `channels_last`) replays its concrete stride, while a
  symbolic non-contiguous layout stays on device.
- Runs inside the activation-checkpoint pass before `FSDPPass` (reload waits
  are ordinary backward consumers, so FSDP inserts the matching parameter
  re-gathers). `InductorPass` keeps the `ao::` transfer ops eager in both
  `regional` and `full` modes.
- `group_swap` / `cpu_pool` are eager-only tuning options: graph mode downgrades
  both to per-tensor transfers and logs a warning (copy fusion and a bounded
  pinned pool are not implemented yet), so the eager default `group_swap: true`
  still works. Pipeline parallelism is rejected when swap regions are present.
- Requires torch's `torch._functorch._activation_offloading.offload_ops`
  (private API) and pinned host memory. Enabling swap without those ops raises
  instead of silently disabling offload; validate it on the target backend
  (the UTs exercise the graph rewrite with CPU-safe stand-ins).

```yaml
activation_checkpoint:
  mode: selective
  selective:
    recompute: {self_attn: [0, 1]}   # recompute targets
    swap: {mlp: [0, 1]}              # host-offload targets
```

```python
PassConfig(
    ac_mode="selective",
    ac_selective_recompute_regions=[("self_attn", [0, 1])],
    ac_selective_swap_regions=[("mlp", [0, 1])],
)
```

**FSDPPass** (data-parallel, `PassConfig.dp_mode`):

- Identifies trainable DP parameter placeholders
- Sinks `all_gather` to each parameter's first forward use (Shard → Replicate)
- Frees the replicated parameter after its last forward read, then re-gathers
  it for the backward and rematerializes any saved forward view of it
  (`reshard_after_forward`), so peak memory tracks the forward working set
- Inserts gradient reduction on gradient outputs — `reduce_scatter`
  (Replicate → Shard) for `"fsdp"` / `"hsdp"`, `all_reduce` on the
  `dp_replicate` axis for `"ddp"` / `"hsdp"`
- Physically shards live model parameters (dim 0) so optimizer is FSDP-agnostic
  (`"ddp"` replicates instead; a non-divisible dim-0 param is pad-sharded like
  eager `fully_shard` — dim 0 zero-padded to a multiple of the degree — rather
  than erroring; a 0-dim scalar stays replicated and is `all_reduce`d)
- Falls back to DDP for a trainable parameter a partial plan leaves unmarked
  (kept replicated, gradient all-reduced over the DP group) and logs the
  fallback

Disable reshard with `PassConfig(fsdp_reshard_after_forward=False)`.

**PpPass** (pipeline-parallel, `PassConfig.pp_enabled`):

- Splits the (post-FSDP) joint graph to this rank's stage(s) at module-FQN
  boundaries, exchanging boundary activations/gradients via P2P
- Installs a self-contained GPipe / 1F1B / Interleaved-1F1B (VPP) schedule
  (`pp_schedule`) as a `call_module` stub, so the trainer needs no PP wiring
- `pp_chunks > 1` enables VPP: the model is split into
  `pp_degree * pp_chunks` virtual stages, rank `r` owns
  `r, r + pp_degree, ...`, and `pp_schedule: vpp` (alias
  `interleaved_1f1b`) pipelines them with the classic interleaved-1F1B
  warmup / steady / cooldown order
- Pure PP: `fsdp_enabled=False`, `pp_degree == world_size`. The PP+FSDP /
  PP+DDP hybrid registers the intra-stage DP group (`"fsdp"` /
  `"dp_replicate"`) and the cross-stage `"pp"` group — `FSDPPass` shards
  parameters over the intra-stage group (its collectives for foreign stages
  are never copied into the stage slices) and `PpPass` pipelines each DP
  replica with the same DP replica of the neighbouring stages. With an eager
  `MeshContext` the compiler reuses its `pp_mesh` and per-stage tile, which is
  what makes PP+HSDP and PP+TP/CP compose on the same mesh as eager; without a
  context it self-builds a 2-D `(pp, DP)` mesh (FSDP/DDP only).

**AutoOverlapPass**:

- **Placeholder no-op today**: `enable_overlap` is accepted, but the pass
  does not yet reorder `wait_tensor` nodes. Sinking waits past independent
  compute is planned.

**InductorPass** (terminal backend compilation, `PassConfig.inductor_mode`):

- `"regional"` compiles tagged compute regions with TorchInductor (kernel
  fusion, Inductor caching) while keeping `_c10d_functional` collectives,
  their waits, and side-effectful nodes (the FSDP reshard storage free) as
  eager FX nodes — the comm scheduling surface the overlap passes built stays
  observable at runtime.
- `"full"` compiles the whole joint graph as one region (c10d functional
  collectives included, functionalized by Inductor). It always sets
  `reorder_for_peak_memory=True` so AOTAutograd keeps the fwd/bwd
  interleaving.
- Both modes force `torch._inductor.config.eager_numerics.division_rounding`
  on torch builds that provide it (2.11+), so compiled code is bitwise-equal
  to eager (unit-tested loss/gradient parity), and restore the positional
  calling convention that
  `run_traced_graph` relies on (`regional_inductor` otherwise switches the
  graph to boxed codegen).
- Nodes inserted by earlier passes carry no fake metadata; the pass
  re-propagates shapes with `FakeTensorProp` on the graph's own
  `FakeTensorMode` before compiling.
- Requires `example_inputs` (the tracer's fake inputs) for the non-PP joint
  graph. With active PP, `PpPass` first replaces the joint graph with the
  schedule stub; the pass then compiles every virtual stage's forward and
  backward subgraph independently (both `regional` and `full`), deriving each
  subgraph's fake inputs from its own placeholders. The stub stays the outer
  entry point and the schedule's P2P remains outside the compiled regions —
  cross-stage fusion is impossible by construction. Stage forward subgraphs
  can export multi-result ops (e.g. `nll_loss_forward`) as saved values; their
  nested output is flattened to `getitem` leaves before compilation and
  rebuilt by a wrapper, since AOTAutograd's regional path requires flat
  outputs.
  `inductor_configs` (a `PassConfig` field) forwards
  `torch._inductor.config` overrides to the compiled regions.
- NPU compilation initializes the selected `torch_npu` Inductor backend,
  configured by the installed runtime (for example,
  `TORCHINDUCTOR_NPU_BACKEND=ascendc`).

Inductor settings live on `PassConfig` (like the PP settings), not in the
YAML-facing `compile:` section:

```python
pass_config = PassConfig(
    inductor_mode="regional",                  # or "full"
    inductor_configs={"reorder_for_peak_memory": True},  # optional overrides
)
```

The terminal pass may also use torch_npu's DVM Inductor backend. DVM graph
mode is only declared for **torch >= 2.10** and requires
`TORCHINDUCTOR_NPU_BACKEND=dvm` to be set **before** `torch`, `torch_npu`, or
`hyper_parallel` are imported:

```bash
export TORCHINDUCTOR_NPU_BACKEND=dvm
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_dvm   # optional
```

```python
pass_config = PassConfig(inductor_mode="regional", inductor_backend="dvm")
```

```yaml
compile:
  enabled: true
  use_joint_graph: true
  dvm: true            # projects to inductor_mode="regional" + backend="dvm"
```

`compile.dvm` is joint-graph only: the trainer rejects it unless
`compile.enabled` and `compile.use_joint_graph` are both true.

- `regional` is the supported pairing: collectives, the FSDP reshard storage
  free, and `ao::` offload transfers stay eager region boundaries, so DVM
  fuses compute runs without absorbing communication scheduling. `full` is
  accepted but not recommended: it also tags collectives, which DVM usually
  falls back on.
- `TORCHINDUCTOR_NPU_BACKEND=dvm` selects the backend at `torch_npu` import
  time; it cannot be switched per `GraphCompiler` after the process started.
  `GraphCompiler.compile()` validates the loaded backend before tracing or
  partitioning so a misconfigured run fails on a retry-safe state.
- DVM only fuses the operators in its own registry (pointwise, reduce,
  matmul, casts). Unsupported operators fall back to the regular NPU
  Inductor/MLIR path; fallback groups need `torch_mlir`, and collectives
  remain eager in `regional` mode.
- `standalone_compile` forces `autotune_at_compile_time=True`, but torch_npu
  registers the DVM import only in the autotune call block, which runs after
  kernel definitions. HyperParallel hoists `from torch_npu._inductor import dvm`
  into the autotune defs header so DVM builder decorators can resolve `dvm`.
  The same scope starts with torch's `AsyncCompile`, which lacks the NPU
  `import_fx` used by MLIR fallback kernels; HyperParallel rebinds it to
  torch_npu's `CustomAsyncCompile`. This workaround depends on private
  torch_npu modules: if they or `CustomAsyncCompile` are missing,
  HyperParallel logs a warning and leaves that part of the codegen unpatched.
- On torch 2.7 / 2.9, graph-mode DVM is unavailable because
  `torch.fx.passes.regional_inductor` does not exist. Use eager DVM instead
  (`TORCH_NPU_LAZY_FUSION=True`, with `inductor_mode="off"`), or upgrade to
  torch >= 2.10.
- Dynamic joint graphs are supported by the same constraints as Inductor
  compilation; symbolic matmul/reduce shapes are subject to DVM's own
  per-operator rules and must be validated on the target SoC.

**ACLGraphPass** (NPU joint-graph capture, opt-in):

```python
pass_config = PassConfig(aclgraph_mode="static")
compiler = GraphCompiler(model, train_fn, pass_config=pass_config)
try:
    loss, loss_dict = compiler.forward_backward(**batch)
finally:
    compiler.close()  # before destroying distributed process groups
```

The pass runs after FSDP, bucketing and communication scheduling. It splits the
final FX graph into contiguous device regions and eager host regions. CPU tensor
operations, scalar reads and unknown Python helpers remain eager. A known FSDP
storage release can stay inside a region when its allocation and all aliases are
private to that region, with no escaping storage or later reader. Allocation
ownership is established from native clone or functional all-gather and explicit
wait/view aliases. Missing metadata, external storage and boundary mutations keep
the release eager, except for native `copy_`, `add_` and `logical_and_` writes unrelated to the released
storage; those use the existing static-state input handling. Rejected releases split the graph again until the ownership
proof is stable; releases are never deleted. Each device region executes one warmup call, records on its second call,
and then replays with current inputs and live model parameters. Lifted state and
mutated inputs keep their storage; ordinary contiguous user inputs are copied to
persistent buffers. Escaping outputs are copied so a later replay cannot overwrite
an earlier loss or gradient.
Dynamic Tensor leaves inside lists or dictionaries are staged recursively;
non-overlapping slices retain their original strides. Explicitly static state
containers retain their storage and address guards.
Captured consumers of the same read-only native producer share one staging
buffer per layout and recording generation. This reuse excludes storage aliases
written anywhere in the scheduled graph, escaping outputs, and unknown Python
helper results. Each shared consumer still copies its current input before
replay. Completed partition calls release their interpreter environment
so returned gradients remain live only as long as their caller needs them.

Routed-expert dispatch, expert computation and combine stay eager, including
their recompute and backward operations. The EP entry points annotate this
scope, and module metadata with an exact `experts` or `routed_experts` path
component is also excluded. Fixed-layout router and shared-expert work can
still be captured. No expert capacity padding or cached routing splits are
introduced: each batch retains its actual token counts and All-to-All splits.
Nodes whose tensor layouts or scalar metadata contain unbacked, data-dependent
symbols, and their direct consumers, also stay eager. Ordinary symbolic input
dimensions do not by themselves prevent capture.

`compile.aclgraph_max_capture_regions` limits native graph resource use when
host boundaries produce many small regions. Its default `0` captures every
eligible region. A positive value retains the regions with the most FX nodes,
breaking ties in trace order; the remaining regions run eagerly and adjacent
eager regions are combined. The budget selects complete regions after the storage
ownership checks. It never moves dynamic EP or unproven host work into capture.
`graph_module.meta["aclgraph_partition_stats"]` records strict candidates,
regions after private-release merging, budget selection and rejected proofs.

`aclgraph_mode` accepts `off` (default), `static`, or `dynamic`. Static replay
checks shapes, strides, dtype, device, Python constants, and state addresses.
Before each region executes, static mode uses a Gloo CPU reduction so every rank
rejects an incompatible input before any peer enters captured HCCL work. This
coordination also runs when the inputs are unchanged. Dynamic mode uses the same
CPU group to coordinate recapture. All ranks must enable the same
mode and execute the same region order. To change tensor shapes across calls,
mark the varying input dimensions with `torch._dynamo.mark_dynamic` before
capture. ACLGraph retains the tracer's input guards. Dynamic mode re-records graphs; it does not
update recorded kernel dimensions or collective splits in place.

The YAML-driven Trainer exposes the same option:

```yaml
compile:
  enabled: true
  use_joint_graph: true
  aclgraph_mode: static
```

The Trainer projects this setting onto `PassConfig` and releases captures before
its distributed teardown. Standalone `GraphCompiler` callers
must call `close()` before destroying process groups. Capture requires `torch_npu`
and task queue mode 0 or 1; mode 2 is switched to 1 using the runtime API when
available. CPU-only graphs keep normal FX execution without loading this backend.
ACLGraph requires `inductor_mode="off"` and `pp_enabled=False`. Enabling capture
with either regional or full Inductor compilation, or with PP, raises `ValueError`.
The YAML settings `compile.dvm: true` and `compile.aclgraph_mode: static` or
`dynamic` are therefore mutually exclusive.

CPU contracts live in [test_aclgraph_pass.py](../../tests/ut/compile/test_aclgraph_pass.py).
Native replay, state updates, and two-card FSDP/shape-recapture checks live in
[test_aclgraph.py](../../tests/torch/compile/test_aclgraph.py).
Activate a matching CANN compiler/runtime environment before running:

```bash
TASK_QUEUE_ENABLE=1 python -m pytest tests/torch/compile/test_aclgraph.py -q
```

**FsdpOverlapPass** (independent FSDP graph controls):

- `fsdp_allgather_prefetch=True` prefetches tagged parameter all-gathers in
  forward/backward and delays their wait/view DAGs.
- `fsdp_overlap_grad_reduce=True` independently advances tagged gradient
  reduce-scatter launches and delays their wait/view DAGs.
- Both switches default to `True`, independently of the legacy `enable_overlap`
  flag. The legacy flag keeps selecting `AutoOverlapPass`.
- `PpPass` runs last, so this pass always sees the FSDP collectives before
  the split; after the split they live inside the schedule's per-stage
  submodules where a graph-level pass could no longer reach them. The
  reordering is value-level and dataflow-preserving, so the stage slices
  inherit it unchanged.
- `max_in_flight_gb=0.25` retains the previous 256 MiB speculative AG limit.
  The name and binary-unit conversion follow PyTorch's overlap scheduler;
  this pass accounts for early AG replicas until first use in each phase,
  not total device memory or gradient communication buffers. A zero limit
  disables early AG launches while retaining AG wait/view sinking.
- Consumer-group lookahead and collective reordering are internal policies.
  Input, effect, phase,
  and parameter storage-release constraints still apply. Other collective
  launch nodes retain their relative order; participating ranks must execute
  compatible static graphs and configuration.
- Eager `fsdp_config.forward_prefetch_depth` / `backward_prefetch_depth` still
  count module prefetch targets. They no longer configure graph consumer groups.

Trainer configuration:

```yaml
compile:
  enabled: true
  use_joint_graph: true
  fsdp_allgather_prefetch: true
  fsdp_overlap_grad_reduce: true
  max_in_flight_gb: 0.25
```

To disable both FSDP scheduling passes, set both FSDP switches to `false`.
Migrate `compile.enable_overlap` to the independent switches above and convert
`fsdp_prefetch_budget_bytes` to `max_in_flight_gb` by dividing by `1024**3`.
The graph-only depth and collective-reordering fields have been removed from
YAML and `PassConfig`. Lookahead depths remain mutable variables inside
`passes/overlap/overlap_param_gather.py`, both defaulting to `1`. Change their
source values or patch the module before compilation:

```python
from hyper_parallel.compile.passes.overlap import overlap_param_gather as prefetch_pass

prefetch_pass.fsdp_forward_prefetch_depth = 5
prefetch_pass.fsdp_backward_prefetch_depth = 2
```

Use identical values on every participating rank. Patching affects subsequent
pass runs, not graphs already compiled. Depth counts preceding parameter-consumer
groups, not eager modules; attention-interval anchors may select earlier compute.
Zero disables early all-gathers for that phase, including attention-interval
prefetch, while retaining wait/view sinking. All depths remain subject to the
same memory budget and dependency constraints.

### Layer 4: Execution

```python
import torch

from hyper_parallel.compile import GraphCompiler

compiler = GraphCompiler(
    model=model,
    train_fn=train_fn,
    pass_config=pass_config,
)

# Compile on first batch, then run forward + backward + optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
for batch in dataloader:
    loss, _ = compiler.forward_backward(**batch)
    optimizer.step()
    optimizer.zero_grad()
```

The compiled graph is a `GraphModule` that:

- Takes sharded parameters as inputs
- Gathers them via AllGather at each step
- Computes forward + backward
- Scatters gradients via ReduceScatter
- Outputs loss + grads

### Gradient accumulation in the FSDP joint graph

With `compile.enabled` and `compile.use_joint_graph` set to `true`, the Trainer
selects the accumulation path automatically for eligible FSDP steps. It derives
the microbatch count from the global batch size, microbatch size and data
parallel degree. A single microbatch uses the original joint graph. There is
no separate `compile.gradient_accumulation` block or enable flag.

Eager and Graph use the same FSDP settings for reduction timing and precision.

| `fsdp_config.requires_grad_sync` | When ReduceScatter runs | What persists between microbatches |
|---|---|---|
| `true` (default) | Every microbatch | Reduced gradient shards |
| `false` on eligible meshes | Last microbatch | Full local gradients and, optionally, gathered parameters |

#### Configure the schedule

The [eight-NPU Muon example](examples/dsv41_graph/train_demo_graph_muon.yaml)
uses TP 2, EP 2 and DP 4. A global batch of 8 with one sample per device
gives two microbatches per step. Merge these settings into that example
to use delayed reduction with FP32 accumulation.

```yaml
training:
  global_batch_size: 8
  micro_batch_size: 1
fsdp_config:
  dp_shard_size: 4
  edp_shard_size: 4
  requires_grad_sync: false
  mix_precision:
    reduce_dtype: float32
compile:
  enabled: true
  use_joint_graph: true
  dynamic: true
  fsdp_allgather_prefetch: false
  fsdp_overlap_grad_reduce: false
  fuse_wgrad_accumulation: false
  aclgraph_max_tensor_mib: 0
```

Set `requires_grad_sync: true` to reduce every microbatch. Omit
`fsdp_config.mix_precision.reduce_dtype` to keep each gradient's native dtype.
Both modes honor per-parameter overrides in `fsdp_config.mix_precision.custom_params`.
For an Eager reference, set `compile.enabled` and `compile.use_joint_graph`
to `false` and keep the same FSDP settings. Compare runs with the same
reduction order and dtype. In BF16, even a deterministic run can round
`R(g0) + R(g1)` and `R(g0 + g1)` differently, where `R` denotes the
FSDP reduction chain.

#### Per-microbatch reduction

An eligible FX graph reuses the first reduced shard as `param.grad` when its
final wait is exclusive and the shard owns storage with the exact parameter
layout. Otherwise it copies the result. Clear gradients with `set_to_none=True`
to allow reuse on the next step. Later microbatches add into the existing
shard in FX. With a gradient-only dtype cast, each reduced shard is converted
to the parameter's storage dtype before addition, matching Eager.

Pipeline parallelism, Inductor, ACLGraph, replica synchronization, compute
parameter casts and separate FP32 `main_grad` buffers retain their existing
writeback paths for this schedule.

#### Delayed reduction

The first graph retains full local gradients. It can reuse privately owned
storage, including full transpose views, and copies shared or unproven storage.
If a custom backward writes through a view, accumulation waits for the last
write to that storage. Other backward consumers still see the current
microbatch's values. Intermediate graphs update the buffers. Only the last
graph reduces the sum and publishes gradients, preserving scaling, padding,
ReduceScatter and any source-layout reductions.

- Each contribution is converted to the reduction dtype before addition.
  With exactly two microbatches, the graph can keep the first FP16 or BF16
  gradient in its original dtype until the FP32 addition. It then reduces
  each promoted pair promptly to limit peak memory. Longer steps accumulate
  in the reduction dtype from the first microbatch.
- Full gradients need more memory than shards. By default the graph gathers
  parameters again for each microbatch. To retain them too, set both
  `fsdp_config.reshard_after_forward` and `fsdp_config.reshard_after_backward`
  to `false`. Disabling only backward resharding is unsupported.
- Delayed reduction requires a dense shard degree above one, explicit
  unbucketed FSDP gathers and reductions, and no pipeline parallelism or
  Inductor. It supports module input/output casts and gradient casts.
  Use per-microbatch reduction for compute parameter casts or a separate
  FP32 `main_grad`.
- With dense or expert replicas, the Trainer warns and keeps per-microbatch
  shard reduction, the existing replica synchronization schedule and the
  original initialization order. It rejects WGrad fusion in this case.

#### Graph options and custom training loops

- `compile.fuse_wgrad_accumulation` defaults to `false` and requires delayed
  reduction. It combines eligible single-use, same-dtype weight-gradient
  products and additions into `addmm_`. Fusion skips reads that would cross
  an FSDP release of either input. Leave it off for bitwise checks because
  fusion can change rounding.
- `compile.fsdp_overlap_grad_reduce` also schedules reductions in the last
  graph, including the two-microbatch FP32 path.
- `compile.aclgraph_max_tensor_mib` applies whenever ACLGraph capture is enabled.
  Zero disables the size filter. A positive limit keeps producers and direct
  consumers of larger, statically sized tensors in FX. Delayed graphs share
  the `compile.aclgraph_max_capture_regions` budget in construction order.
  With a budget of one, only the first eligible graph captures a region.
  State transfers and writes to step buffers stay outside capture.
- The Trainer preserves microbatch callbacks and handles step boundaries.
  In delayed mode it reads loss scalars together at the end of the step.
  A custom loop using delayed reduction must call
  `compiler.set_microbatch(index, count)` before each `forward_backward`,
  using the same zero-based order on all ranks.
  Clip gradients and update the optimizer after the final call. If the loop
  drops a partial step, call `compiler.discard_step()` before checkpointing.
  TextTrainer and VLMTrainer release this state on data exhaustion and keep
  the cached graphs.

## Usage

```python
import torch

from hyper_parallel.compile import GraphCompiler, PassConfig

# 1. Model
model = Llama3Model(config)

# 2. Compiler
compiler = GraphCompiler(
    model=model,
    train_fn=lambda m, x, y: ((m(x) - y) ** 2).mean(),
    pass_config=PassConfig(enable_overlap=True),
)

# 3. Training
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
for batch in dataloader:
    loss, _ = compiler.forward_backward(**batch)
    optimizer.step()
    optimizer.zero_grad()
```

## Dynamic input shapes

By default, inputs have static shapes. With `dynamic=True`, the joint tracer
only symbolizes dimensions marked with `torch._dynamo.mark_dynamic`. Mark the
final tensors after device transfers, slicing and padding, before capture.

```python
compiler = GraphCompiler(
    model=model,
    train_fn=lambda m, x, y: ((m(x) - y) ** 2).mean(),
    dynamic=True,
)
# x and y have shape [batch, sequence, features].
torch._dynamo.mark_dynamic(x, [0, 1])
torch._dynamo.mark_dynamic(y, [0, 1])
loss, loss_dict = compiler.forward_backward(x=x, y=y)
```

The first call captures one forward/backward graph. Later batches can reuse it
with compatible batch and sequence lengths. The original marks and min/max
bounds apply even if replay tensors have no marks. See the
[CPU regression tests](../../tests/ut/compile/test_dynamic_shapes.py).

For BaseTrainer, enable the joint tracer in YAML and mark varying dimensions
in the input producer or the model adapter's `prepare_graph_inputs` hook.

```yaml
compile:
  enabled: true
  use_joint_graph: true
  dynamic: true
```

- Mark each independently allocated input that varies, including loss targets.
  The tracer reads marks on tensor leaves of the prepared input pytree.
  An explicit mark also enables symbolic tracing when `dynamic=False`.
- With Indexed packing and supported native attention, the DSV4.1 adapter
  marks document block counts automatically when `dynamic: true` and CP is 1.
  A fixed token length can coexist with a variable number of blocks.
- Model parameters and buffers keep static shapes. Runtime guards reject
  incompatible shapes, metadata and Python constants without recompiling.
- Static and dynamic graphs check the input structure, tensor metadata,
  object and storage sharing between inputs, and Python constants. Static
  graphs also require matching sizes and strides. Pipeline schedules check
  inputs against the traced microbatch before communication.
- Keep training computations independent of tensor mutation history and
  backing allocations. Python branches on `_version`, `.grad`, `is_leaf`,
  view identity, storage offsets, allocation sizes or exact Python tensor
  types can be frozen during tracing and silently give incorrect results.
  Pass any required base tensor or scalar as an explicit input and use it
  directly in the computation. Reading data through `x._base` is unsupported.
- Use a representative first batch with dynamic dimensions **greater than 1**;
  sizes 0/1 and shape-dependent Python branches may specialize the graph.
- Dynamic shapes support joint forward/backward graphs, gradient accumulation
  and optimizer updates. Pipeline parallel and data-dependent output shapes
  are not supported.

The approach follows MagiCompiler's separation of dynamic and static dimensions
and reuse of a general symbolic graph, adapted to HyperParallel's joint-graph
tracer. It adds no runtime dependency on the separate MagiCompiler checkout.

## Key Design Decisions

1. **Static Inputs**: Parameters are graph inputs, not `get_attr`. This allows passes to split the graph by reshaping placeholders.

2. **Joint Graph**: Forward + backward captured together via `torch.autograd.grad` inside the traced function.

3. **FSDP-Agnostic Optimizer**: FSDPPass shards the live model's parameters in place. `model.parameters()` returns shards, so optimizer needs no FSDP awareness.

## Parallelism support

| Axis | Status | Notes |
|------|--------|-------|
| FSDP / DDP / HSDP | Implemented | `FSDPPass`; `PassConfig.dp_mode` selects the mode |
| PP | Implemented | `PpPass` + `pp_schedule` (`gpipe` / `1f1b` / `interleaved_1f1b` / `vpp`), including VPP via `pp_chunks > 1`; pure PP and the PP+FSDP / PP+DDP hybrid (eager `MeshContext.pp_mesh`, or the self-built 2-D `(pp, DP)` fallback without a context) |
| TP (+ SP / LP) | Via `mesh_context` | TP collectives are baked into automodel boundary forwards; graph mode reuses the mesh |
| Activation checkpoint | Implemented | `ActivationCheckpointPass` (`ac_mode: full` / `selective` / `hybrid`); reuses the eager `activation_checkpoint` config (full-mode layer selector, selective recompute targets, `full.exclude_region.save` exclusions) |
| Activation offload | Implemented | Graph swap follows the eager `activation_checkpoint.*.swap` targets; emitted by `ActivationCheckpointPass` as the `ao::` offload/reload chain; `group_swap` / `cpu_pool` are not implemented yet |
| PP + HSDP / PP + TP / PP + CP / PP + EP | Via `MeshContext` | Reuses the eager mesh: `mesh_context.pp_mesh` becomes the cross-stage `"pp"` group and FSDP/HSDP/TP/CP/EP take their per-stage tile (HSDP uses the per-stage 3-D tile). Without a context the self-built 2-D `(pp, DP)` fallback supports FSDP/DDP only |
| EP | Implemented (limited) | Expert parameters shard over the `edp_shard` axis and optionally gradient-reduce over `edp_replicate`; requires a `MeshContext` with `fsdp_moe_mesh` and `fsdp_enabled=True`. CP is supported (it joins the expert data-parallel domain); dense HSDP may compose with expert EDP replication |

## Limitations

- **Non-divisible parameters are pad-sharded, not errors**: a parameter whose
  dim 0 is not divisible by the DP shard degree is zero-padded to a multiple of
  the degree and sharded like any other (mirrors eager `fully_shard`): the graph
  narrows the gathered padded full tensor back to the real size, and the
  backward pads the gradient back before `reduce_scatter`. A 0-dim scalar cannot
  be padded (eager `fully_shard` rejects scalars too); it stays replicated and
  its gradient is `all_reduce`d over the shard axis (and the `dp_replicate` axis
  for HSDP), so replicas stay synchronized instead of silently diverging.
- **PP pure / hybrid split**: pure PP without a context runs with
  `fsdp_enabled=False` and `pp_degree == world_size`. The PP+FSDP / PP+DDP
  hybrid has two paths:
  - **Eager-mesh reuse** (preferred): supply a `MeshContext` (built by
    `MeshContext.build_meshs`) and the compiler registers its `pp_mesh` as the
    cross-stage `"pp"` group, then wires FSDP/HSDP/TP/CP from the per-stage
    `fsdp_non_moe_mesh` tile. This keeps graph PP on the same device mesh as
    eager, including PP+HSDP and PP+TP/CP.
  - **Self-built 2-D fallback** (no context): set `fsdp_enabled=True`,
    `pp_enabled=True` and `pp_degree` plus `fsdp_degree` (or
    `dp_replicate_degree` for DDP) with `pp_degree * dp_degree == world_size`;
    the compiler builds the 2-D `(pp, DP)` mesh and registers the intra-stage
    DP group. This path supports FSDP/DDP only (HSDP needs the eager mesh).
  - With the eager-mesh path, a `dp_replicate_size > 1` topology and sharding
    disabled (`dp_shard_size == 1`) is promoted to `dp_mode="ddp"`: the
    parameters stay whole and `FSDPPass` all-reduces their gradients over the
    per-stage `dp_replicate` group, matching eager `fully_shard`, so replicas
    stay synchronized instead of silently diverging. The same promotion applies
    without PP: a non-PP mesh with `dp_shard_size == 1` and
    `dp_replicate_size > 1` runs as effective DDP instead of leaving its
    replicas unsynchronized. A mesh that shards (`dp_shard_size > 1`) while
    `fsdp_enabled=False` is a conflict and is rejected on both the PP and non-PP
    paths (sharded parameters would otherwise be left unsynchronized).
  Without a pp group (direct `PpPass` use), `fsdp_enabled=True` is rejected.
- **PP + FSDP mixed precision** supports `FSDP2Config.mix_precision` with
  `fsdp_enabled=True`, `cp_size=1`, `requires_grad_sync=True` and an empty
  `replicate_params` list. Each virtual stage casts reduced parameter gradients
  to the parameter storage dtype before accumulating microbatches, or to FP32
  when `optimizer.fp32_main_params=True` selects `main_grad`. Boundary gradients
  retain their traced dtype. The PP + EP tests cover BF16 compute with FP32
  reduction and storage, with and without full activation recomputation.
- **Graph EP topology**: expert parameters require a `MeshContext` whose
  `fsdp_moe_mesh` has an `edp_shard` axis. `edp_replicate>1` is supported: each
  rank shards on `edp_shard` and then all-reduces the local gradient on the
  separate `edp_replicate` group (`fsdp_expert_replicate`); with
  `edp_shard_size == 1` the expert weights stay full and only the replicate
  axis is reduced. Dense `dp_mode="fsdp"` / `"hsdp"` / `"ddp"` may compose with
  expert EDP with `fsdp_enabled=True`. For PP + EP, enable `pp_enabled`
  and build the mesh with `MeshContext.build_meshs`. Each stage uses its own
  EP and EDP groups. For example, eight ranks with `pp_size=2`, `dp_size=4`,
  `dp_shard_size=4`, `ep_size=2` and `edp_shard_size=2` give each stage
  four ranks. The regression tests cover GPipe and 1F1B with a single
  expert copy, two EDP shards or two EDP replicas. Run them with
  `pytest -q tests/torch/compile/test_ragged_graph_ep.py -k pipeline`.
  CP is supported: `MeshContext.build_meshs` folds the CP axis into
  the dense `fsdp_shard` and the expert data-parallel domain, and the expert
  gradient normalization divides by `dp_size * cp_size` exactly like eager.
  A missing expert mesh, an unbound expert model, or `fsdp_enabled=False`
  fails fast instead of leaving experts silently unsharded.
- **VPP stage plan**: with `pp_chunks > 1`, auto split distributes layers
  evenly across the `pp_degree * pp_chunks` virtual stages. The interleaved
  schedule ships boundary values between adjacent virtual stages, including
  the last-stage -> rank-0 wrap edge.
- **`AutoOverlapPass` is a placeholder no-op** — see the pass note above.
- **Activation swap follows the eager config**: graph offload uses the
  `activation_checkpoint.full.exclude_region.swap` /
  `activation_checkpoint.selective.swap` targets, so it can compose with
  full/selective/hybrid recompute. Swap regions stay saved, the final swap
  group is skipped, and `group_swap` / `cpu_pool` are downgraded to per-tensor
  transfers with a warning (eager-only optimizations not ported yet).
  Pipeline parallelism is rejected only when swap regions are configured. Host
  transfers are opaque
  `ao::` ops; regional/full Inductor leaves them eager, so they remain
  observable but are not fused. The transfer ops live in torch's private
  `_functorch._activation_offloading` module and use pinned host memory, so the
  feature is gated on that torch build and must be validated on the target
  backend (Ascend/Nvidia).
- **Activation checkpointing shares the eager contract**: the recompute scope
  is the discovered HuggingFace-marker transformer blocks, so a model without
  the `gradient_checkpointing` marker + repeated block container is rejected
  (the eager path raises the same way) whenever full-layer or hybrid-layer
  selection is active. `hybrid` and `full.exclude_region.save` are supported
  (`ac_save_regions`); only `exclude_region.swap` / `selective.swap` remain
  unsupported and are ignored with a warning. `swap_inputs` and
  `allow_cache_entry_mutation` from the eager `activation_checkpoint` section
  are ignored in graph mode (with a warning / info log). RNG ops inside the
  recompute scope are always saved (the graph cannot replay random state),
  so a block whose dropout must be recomputed is out of scope for the static
  path — eager full AC replays them by forking the RNG state instead.
- **`InductorPass` supports PP**: `regional` /
  `full` backend compilation runs after `PpPass` and compiles each virtual
  stage's forward/backward subgraph through the schedule's
  `map_stage_graphs` hook; the schedule stub itself is never compiled and its
  P2P stays eager. Both modes require a torch build that ships
  `torch.fx.passes.regional_inductor` (newer than 2.9; the supported 2.6 /
  2.7 / 2.9 builds do not). On older builds the pass logs a warning, leaves
  the graph untouched and records `inductor_compiled="unavailable"` instead of
  raising. This is also why graph-mode DVM is declared only for torch >= 2.10:
  a requested DVM backend raises on older builds instead of silently using
  eager fallback. Compiled regions are keyed to the traced static input shapes —
  exactly like stock
  `torch.compile` static tracing; dynamic-shape graphs keep working (Inductor
  compiles the symbolic graph with its own guards), but the combination is
  validated on CPU only, and `dynamic` plus PP remains rejected by
  `GraphCompiler` (independent of Inductor).
- **Compilation is not idempotent**: the partitioning passes mutate the live
  model in place, so `GraphCompiler.compile` may only be called once — a
  second call raises instead of silently re-tracing the already-partitioned
  model.
- **Requires torch with a patched autograd engine** for joint-graph capture.
  On stock torch the backward half is annotated structurally instead (see
  `_annotate_autograd_backward` in `tracer/graph_tracer.py`).
