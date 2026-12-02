# Graph Compiler

GraphCompiler captures model forward, loss, backward, and their collectives in one FX graph.
It exposes dependencies between parameter gathers, activation lifetimes, waits, and backward consumers.
Trainer owns data, token normalization, clipping, optimizer updates, and checkpoints. [Compiler README]

The source RFC describes the compiler and Trainer at `2bb61d75` and indexes all 21 original diagrams.
[Source RFC #1785] · [Source revision]

## Entry points and configuration

- **TextTrainer** selects joint capture with `compile.enabled=true` and `compile.use_joint_graph=true`.
  Model assembly applies TP, EP, and CP plans and retains `_source_shard_info`. The graph path skips eager
  FSDP and its checkpoint wrappers. BaseTrainer passes `model_inputs`, `labels`, and `current_token_counts`
  to the graph and uses the shared `postforward` loss. Decoder layer compilation stays in the model builder.
  [CompileConfig] · [BaseTrainer entry point]
- **Standalone** callers construct `GraphCompiler` with `PassConfig` and an optional
  `GraphParallelPlan` for FSDP module fully qualified names (FQNs) or globs and exact PP stage FQN lists.
  `GraphTrainer` binds its optimizer after sharding and uses local Torch clipping.
  [GraphCompiler API] · [GraphTrainer API]

TextTrainer projects FSDP, recomputation, dynamic shapes, FSDP overlap, and DVM settings.
It enables FSDP when the dense or expert shard degree exceeds one. Replica-only DP, PP, bucketing,
attention offload, and general backend modes use standalone configuration. Trainer projects
`offload_budget_gb` and `offload_prefetch_n_layers` without enabling offload. [Trainer configuration projection]

## Joint capture and pass order

`trace_model_graph()` flattens the input pytree and records placeholder FQNs, state kinds, and order.
It temporarily rebinds parameters and buffers and runs `train_fn` with `torch.autograd.grad` inside
`make_fx`. The graph returns `[loss, grads..., loss_dict values...]` and replays against live state.
Capture records aliases and frozen parameters, retains FakeTensor examples, and skips inner compilation
wrappers. It uses zeros for unused slots to fix output arity. Matching eager `grad=None` behavior for
conditional execution, weight decay, and moment creation remains open. [Joint tracer]

Call `compile()` explicitly or capture lazily via `forward_backward()`. After live parameter
mutation starts, the instance rejects recompilation. Passes rewrite the retained `GraphModule`
in place. Patched Torch autograd supplies backward and module tags, with structural inference
as the stock Torch fallback. Recomputation exposes its backward consumers before FSDP inserts
regathers. PP splits the optimized graph ahead of terminal lowering. [GraphCompiler API] · [Pass order]

```mermaid
flowchart TD
    State["Flatten model state and batch"] --> Capture["Capture train_fn and autograd.grad in make_fx"]
    Capture --> Clean["Eliminate dead code and canonicalize FX"]
    Clean --> Activation["Optional activation recomputation or CPU offload"]
    Activation --> FSDP["Insert FSDP sharding and collectives when enabled"]
    FSDP --> Comm["Apply enabled bucketing and overlap passes"]
    Comm --> PP["Partition into pipeline stages when enabled"]
    PP --> Lower["Lower to the configured backend"]
    Lower --> Replay["Execute with live state and return loss and gradients"]
```

`compile.dynamic=true` symbolizes user tensor dimensions. `dynamic_arg_dims` takes precedence and
selects axes by dotted path and dimension index, including negative indices. Capture with sizes greater
than one on those axes. In dynamic mode, `InputGuards` checks the pytree, metadata, aliases, static
dimensions, and symbolic constraints. A mismatch raises an error. Recapture is pending. State shapes
stay static. Even fixed-input capture uses `ShapeEnv` and deferred runtime assertions for routing
symbols. Dynamic-input PP is rejected. [Joint tracer] · [Input guards] · [Dynamic input design #1156]

The packed-input adapter aligns documents to the compression ratio and passes compressed-key metadata
as tensors at capture. The target runtime must provide the fused operators and gradients. PAD masking
for Indexer KL, router auxiliary loss, and load statistics remains open. [Packed input adapter] · [PAD tracking #1524]

## Parallel layouts and gradient reduction

`FSDP2Manager.parameter_mesh_bindings` supplies module ownership. The graph selects innermost
owners first and resolves aliases by parameter identity. `FsdpPlan` and `FsdpParamSpec` carry the
dense or expert group, degree, and strategy into `FSDPPass`. The pass pads dimension 0 to
equalize shards and trims gathers to valid shape. With `dp_mode=ddp`, weights stay whole and
gradients all-reduce. Scalars and supported unmarked parameters can use replicated reduction.
[Parameter mesh binding] · [FSDP plan] · [Parallel layout implementation #1421]

```mermaid
flowchart TD
    Local["Local parameter shard"] --> Gather["Forward all-gather, wait, and trim"]
    Gather --> Fwd["Forward consumers"]
    Fwd -->|Reshard| Free["Release full parameter storage"]
    Free --> Regather["Regather and restore views before backward use"]
    Fwd -->|Keep resident| Bwd["Backward consumers"]
    Regather --> Bwd
    Bwd --> RS["Pad gradients, reduce-scatter, and wait"]
    RS -->|FSDP| Grad["Local gradient"]
    RS -->|HSDP| AR["All-reduce on the replica group"]
    AR --> Grad
```

**EP and expert data parallelism (EDP).** The graph captures synchronous expert parallelism
using the shared router, expert ownership, grouped GEMM, and weighted combine. Count exchange
determines each rank's receive lengths, which may be symbolic and can be zero. Functional
all-to-all exposes waits and dependencies to FX. [Variable-length EP collectives] · [EP design #1112]

```mermaid
flowchart TD
    Router["Route tokens and count rows by expert"] --> Counts["Exchange counts and infer splits"]
    Router --> Pack["Pack tokens in destination order"]
    Counts --> Dispatch["Functional payload all-to-all and wait"]
    Pack --> Dispatch
    Dispatch --> GEMM["Run grouped GEMM on received expert rows"]
    GEMM --> Return["Return expert outputs by all-to-all and wait"]
    Return --> Combine["Restore token order and combine with router weights"]
```

Within a stage, `MeshContext` derives EDP as `(DP × CP × TP) / EP` and divides it into
shard and replica groups using `edp_shard_size`. An expert shard degree of one keeps full
expert weights, and expert replicas still all-reduce gradients. Expert FSDP requires
`fsdp_enabled=True`, `fsdp_moe_mesh.edp_shard`, bound expert weights, and `PP=1`.
Arbitrary expert shard axes and graph EP overlap remain open. Dynamic splits can still require
host reads. [Expert mesh] · [Expert topology checks] · [Hybrid parallel evidence #1462]

**TP, sequence parallelism, and context parallelism.** Capture consumes the source-local
placements from model assembly and traces the wrappers' functional collectives. A TP
`Shard` keeps its local gradient. A replicated source axis that needs synchronization adds
a SUM after the FSDP reductions. CP runs in the model and attention adapters. The mesh
includes CP in the dense FSDP domain and the EDP calculation. CP operator and stream
coverage depends on the model and backend.
[Source layout reductions] · [TP and SP design #1110] · [CP design #1113]

Source-layout gradients scale by `1 / (DP × CP × loss_replicas)` before SUM reductions.
`loss_replicas` equals TP with `loss_parallel=false` and one with loss parallelism enabled.
This is independent of group size. For example, at `TP=CP=1` the expert gradient is
`SUM_EDP(g) / DP`, even for a singleton EDP group. End-to-end loss parallelism with EP or
mixed precision remains unverified. The graph rejects external parameter owners. Explicit
parameter replication, delayed synchronization, and parameter or gradient CPU offload
remain integration gaps.
[Source layout reductions] · [Hybrid parallel evidence #1462]

## Pipeline partitioning and scheduling

Standalone `PpPass` partitions the optimized FX graph by `nn_module_stack`, module FQNs,
and dataflow. It supports automatic layer splits and explicit stage lists, generates stage
forward and backward subgraphs, removes nonlocal live parameters, and installs a `call_module`
schedule entry. Capture uses microbatch shapes, and the final stage produces the loss.
[Graph pipeline design #1336] · [PpPass]

```mermaid
flowchart TD
    FX["Optimized joint graph"] --> Split["Assign nodes to stage owners"]
    Split --> StageFX["Build stage-local forward and backward FX"]
    StageFX --> Schedule["Install the microbatch schedule entry"]
    Schedule --> Forward["Execute a stage forward"]
    Forward -->|Send activations| Next["Run the downstream stage"]
    Next -->|Return gradients| Backward["Execute the stage backward"]
```

GPipe runs all microbatch forwards before backward. 1F1B alternates in steady state.
VPP maps `pp_degree × pp_chunks` stages to physical ranks, so rank `r` owns stages `r`,
`r + pp_degree`, and so on. PP+FSDP and PP+DDP use an internal `(pp, DP)` mesh with
stage-local DP and point-to-point traffic between matching replica coordinates. The schedule
runs P2P eagerly. TextTrainer integration, external-mesh PP+FSDP, PP+HSDP/TP/EP/CP,
mixed-precision PP, and valid-token normalization across stages remain open.
[Two-device VPP example] · [Companion eager pipeline design](../parallel/pipeline-parallel-training.md)

## Precision and activation memory

**Mixed precision.** `FSDP2Manager.mixed_precision_bindings` and `resolve_param_dtypes` share
the eager policy by parameter identity. An omitted per-parameter override inherits the
default. Explicit `None` uses the storage dtype for parameters or the incoming gradient
dtype for reduction. Graph capture inserts parameter, module I/O, and gradient casts while
persistent weights retain their storage dtype. With FP32 storage, BF16 compute and FP32
reduction, forward and backward gathers carry BF16 shards, and gradients cast to FP32
before reduction or single-device writeback.
[Mixed-precision design #1560] · [Graph mixed precision]

Actual parameter or gradient casts require DP and EDP replica degrees of one and `CP=1`.
They are incompatible with PP, deferred gradient sync, and explicit `replicate_params`.
Module I/O casts alone keep the existing schedule. [Mixed-precision implementation #1777]

**Recomputation.** Full mode covers selected repeated blocks, while selective mode targets
layer regions or explicit modules. The pass tags FX nodes by module scope, clones eligible
values before their first backward consumer, and marks clones with `autograd_backward`.
It saves values affected by RNG, unsafe mutation or aliasing, `SymInt` dependencies, or
liveness across units. By default, `ac_save_forward_all_gather=True` keeps relevant original
all-gather results. FSDP gathers inserted later follow the sharding policy. Hybrid mode is
rejected. Swap regions, full exclusions, and eager cache options lack equivalent graph actions.
[Recomputation design #1114] · [Recomputation configuration #1723] · [Hybrid tracking #1770]

**Activation offload.** Standalone `PassConfig(activation_swap="attention")` selects saved
`self_attn` activations. `CpuOffloadPass` groups storage aliases and selects eligible values
in descending byte order under a per-rank budget of 64 GiB by default (`0` is unlimited).
It skips tensors under 1 MiB, noncontiguous tensors, communication values, DTensors, unsafe mutations,
and shapes without a trace-time size hint. Reload uses runtime shape.

FX schedules `ao::` copies and waits according to liveness. The pass requires Torch's private
offload ops, pinned host memory, and target device support. It rejects PP and recomputation
in the same graph. The budget counts selected bytes. Peak pinned host bytes are measured separately.
`hyper_offload` remains eager-only. [CpuOffloadPass] · [Activation offload scope #1115]

## Communication scheduling and backend lowering

`PassConfig.fsdp_bucketing` enables module-scoped all-gather (AG) and reduce-scatter (RS)
bucketing for effective multi-rank `dp_mode=fsdp`. `fsdp_bucket_modules` limits module scope.
Each `BucketPlan` matches group, phase, dtype, device, and reduction semantics and checks readiness,
first use, and barriers. Ranks compare plan digests. The pass rebuilds the plan after each rewrite.
AG unpacks into independent storages for separate release. RS packs destination-rank slices
and can return views where permitted. [Bucket planning and rank validation]

`fsdp_allgather_prefetch` looks one consumer group ahead by default in each phase.
`max_in_flight_gb=0.25` caps copies awaiting first use at 256 MiB per phase. Setting it to
`0` stops early launches and still sinks waits and views. `fsdp_overlap_grad_reduce`
independently advances RS after gradient and layout preparation. Both switches default on.
The scheduler preserves per-group collective order, dependencies, and storage lifetimes.
Legacy `enable_overlap` selects the placeholder `AutoOverlapPass`. General TP, CP, EP, and P2P
scheduling remains open. [FSDP overlap schedule] · [Prefetch tracking #1248] · [Overlap tracking #1116]

```mermaid
flowchart LR
    Shard["Local shard is ready"] --> AG["Prefetch all-gather within budget"]
    AG --> AGWait["Wait and restore views before first use"]
    Grad["Gradient and input layout are ready"] --> RS["Launch reduce-scatter early"]
    RS --> RSWait["Delay wait and views until needed"]
```

Standalone `inductor_mode` selects `off` for FX execution, `regional` for contiguous
compute regions bounded by collectives, waits and side effects, or `full` to include
more eligible nodes and enable peak-memory reordering by default. Side effects such as
storage release and offload retain eager boundaries. PP lowers each stage's forward
and backward FX with the schedule and P2P outside compiled regions.

On NPU, `compile.dvm: true` with both joint switches selects `regional + dvm`.
Explicit DVM requires Torch 2.10 or later with `regional_inductor`, a matching loaded
`torch_npu` backend, and `TORCHINDUCTOR_NPU_BACKEND=dvm` set before import. Validation
runs before model mutation. Unsupported DVM operator groups fall back to the regular
NPU backend, where MLIR fallback may require `torch_mlir`. With the default backend and
missing regional support, FX continues with `inductor_compiled=unavailable`.
[Backend validation] · [DVM device test]

## Optimizer state and checkpointing

Graph gradients accumulate on live parameters by FQN. The ordinary `grad` path casts each
microbatch gradient to parameter storage dtype before accumulation. The FP32-main
`main_grad` path accumulates in reduction dtype. BaseTrainer then normalizes by valid
tokens over DP × CP, performs shared global `clip_grad_norm_`, and runs the optimizer
and LR scheduler. Reconstructed `parameter_layouts` describe source TP/EP placements,
physical FSDP shards, padding, and `StridedShard` order so clipping counts replicated
values once. [Gradient accumulation] · [Optimizer layouts]

AdamW and Muon use the existing optimizer implementations. Deferred Muon binding uses
`optimizer_parameter_layouts` and logical views with valid row counts. Separate FP32
master weights update the model shard and clear padding on copy-back. Parameter identity,
storage, and layout must stay stable after binding. Deferred binding rejects optimizer
swap, and Trainer restricts Muon and FP32-main resume to weights-only loading.
[Optimizer layouts] · [Muon integration #1630]

DCP reads model weights and mappable ordinary optimizer state against pre-compile
`source_parameter_layouts`. After the first compile, `post_compile_hook` re-shards
parameter-shaped state using the padded dimension-0 geometry and preserves scalar step
slots. Save and HF export use final layouts, valid rows, and logical chunk offsets.
Tied parameters are mapped by identity. State mapping is most complete for one contiguous
dimension-0 shard. Strided, off-axis, multi-axis, and factored state and cross-topology
resume have narrower or pending coverage.
[Checkpoint design #1732] · [Checkpoint implementation #1731] · [Optimizer state resharding]

```mermaid
flowchart LR
    Load["Load with source TP and EP layouts"] --> Compile["First compile materializes physical shards"]
    Compile --> Map["Remap matching optimizer state and keep scalar steps"]
    Map --> Train["Resume updates with final layouts"]
    Train --> Save["Save logical chunks using valid rows"]
```

## Validation scope

- Four-device Qwen3-0.6B, FSDP2+TP2/SP, with full recomputation reports ten steps
  using fixed indexed input and six using dynamic online packing. This example has
  loss parallelism disabled. [Fixed and dynamic examples PR #1735]
- The eight-device Qwen3-MoE comparisons cover hybrid FSDP, EP, and TP layouts and
  account for gradient reductions and clipping. [Hybrid parallel evidence #1462]
- Mixed-precision evidence covers single-device, dense FSDP, FSDP+EP, and FSDP+TP+EP
  configurations on the source revisions cited in the respective issues.
  [Mixed-precision design #1560] · [FSDP+TP+EP mixed-precision evidence #1776]
- The eight-device BF16 FSDP4+TP2/SP+EP2 recipe uses EDP4, 2,304 packed tokens, full
  recomputation and Muon. The reduced DeepSeek V4.1 example has four layers, 16 routed experts,
  random weights by default, `CP=PP=1`, and loss parallelism disabled. [Reduced expert-training recipe]
- FSDP prefetch has focused unit tests and multi-rank comparisons. Its performance criteria are
  exposed communication, peak memory, and step time. DVM coverage checks `inductor_compiled`,
  `inductor_backend`, and actual device kernels separately from FX execution.
  [Prefetch validation PR #1197] · [DVM device test]

A full device-matrix rerun remained pending in the RFC. Training parity compares loss, gradients,
parameters, and optimizer state by step and rank. Resume includes the next update and data cursor.
The RFC tracks FX execution, backend lowering, numerical parity, performance, and CI independently.
[Source RFC #1785] · [Compiler unit tests] · [Ascend compiler system tests]

[Source RFC #1785]: https://github.com/mindspore-ai/hyper-parallel/issues/1785
[Source revision]: https://github.com/mindspore-ai/hyper-parallel/commit/2bb61d755a47be7b08a994e7e0568760f6507743
[Compiler README]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/README.md
[CompileConfig]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/models/build_options.py#L120
[BaseTrainer entry point]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/trainer/base.py#L751
[GraphCompiler API]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L72
[GraphTrainer API]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/trainer.py#L45
[Trainer configuration projection]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/pass_config.py#L738
[Joint tracer]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/graph_tracer.py#L527
[Pass order]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/pipeline.py#L97
[Input guards]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/dynamic_shapes.py#L68
[Dynamic input design #1156]: https://github.com/mindspore-ai/hyper-parallel/issues/1156
[Packed input adapter]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/models/deepseek_v41/adapter/data/runtime.py#L67
[PAD tracking #1524]: https://github.com/mindspore-ai/hyper-parallel/issues/1524
[Parameter mesh binding]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L643
[FSDP plan]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/parallel/fsdp_pass.py#L85
[Parallel layout implementation #1421]: https://github.com/mindspore-ai/hyper-parallel/pull/1421
[Variable-length EP collectives]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/distributed/expert_parallel/collectives.py#L90
[EP design #1112]: https://github.com/mindspore-ai/hyper-parallel/issues/1112
[Expert mesh]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/distributed/mesh.py#L363
[Expert topology checks]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L750
[Hybrid parallel evidence #1462]: https://github.com/mindspore-ai/hyper-parallel/issues/1462
[Source layout reductions]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L1107
[TP and SP design #1110]: https://github.com/mindspore-ai/hyper-parallel/issues/1110
[CP design #1113]: https://github.com/mindspore-ai/hyper-parallel/issues/1113
[Graph pipeline design #1336]: https://github.com/mindspore-ai/hyper-parallel/issues/1336
[PpPass]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/parallel/pp_pass.py#L315
[Two-device VPP example]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/pipeline_parallel/README.md
[Mixed-precision design #1560]: https://github.com/mindspore-ai/hyper-parallel/issues/1560
[Graph mixed precision]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/mixed_precision.py#L45
[Mixed-precision implementation #1777]: https://github.com/mindspore-ai/hyper-parallel/pull/1777
[Recomputation design #1114]: https://github.com/mindspore-ai/hyper-parallel/issues/1114
[Recomputation configuration #1723]: https://github.com/mindspore-ai/hyper-parallel/issues/1723
[Hybrid tracking #1770]: https://github.com/mindspore-ai/hyper-parallel/issues/1770
[CpuOffloadPass]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/cpu_offload.py#L843
[Activation offload scope #1115]: https://github.com/mindspore-ai/hyper-parallel/issues/1115
[Bucket planning and rank validation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/bucketing/bucketing_pass.py#L255
[FSDP overlap schedule]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/overlap/schedule.py#L100
[Prefetch tracking #1248]: https://github.com/mindspore-ai/hyper-parallel/issues/1248
[Overlap tracking #1116]: https://github.com/mindspore-ai/hyper-parallel/issues/1116
[Backend validation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/inductor_pass.py#L229
[DVM device test]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/tests/torch/compile/_test_dvm_graph.py
[Gradient accumulation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L1160
[Optimizer layouts]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L204
[Muon integration #1630]: https://github.com/mindspore-ai/hyper-parallel/issues/1630
[Checkpoint design #1732]: https://github.com/mindspore-ai/hyper-parallel/issues/1732
[Checkpoint implementation #1731]: https://github.com/mindspore-ai/hyper-parallel/pull/1731
[Optimizer state resharding]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/optimizer_state.py#L102
[Fixed and dynamic examples PR #1735]: https://github.com/mindspore-ai/hyper-parallel/pull/1735
[FSDP+TP+EP mixed-precision evidence #1776]: https://github.com/mindspore-ai/hyper-parallel/issues/1776
[Reduced expert-training recipe]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/dsv41_graph/README.md
[Prefetch validation PR #1197]: https://github.com/mindspore-ai/hyper-parallel/pull/1197
[Compiler unit tests]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/tests/ut/compile
[Ascend compiler system tests]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/tests/torch/compile
