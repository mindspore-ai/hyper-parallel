# MoonEP execution

`MoonEPGroupedExperts` owns the Parameters and calls `MoonEPContext.execute_experts`
with original tokens and router outputs. `execution_backend` selects the unchanged
`collective_autograd` default, `collective_managed`, `megamoe_managed`, or a `module:factory`
path. VeOmni exposes `nonfused`, `megamoe` and `megakernel`. The `megamoe` variant uses
the upstream BF16 push executor with an HP-owned replica plan and requires
`moonep_token_dedup=False`. The existing factory
`hyper_multicore.routed_experts:create_expert_backend` remains available through
`megakernel` for dense and grouped execution in builds that provide it.

## Read the execution path

The managed path enters through `MoonEPExecutionService.execute_experts`. It
retains one plan and selects one implementation per collective layer. Optional
collective paths are loaded during the EP configuration handshake.

| Location | Responsibility |
| --- | --- |
| `runtime.py`, `lifecycle.py` | Binding, invocation IDs, retained plans, leases, prefetch candidates and execution selection |
| `fsdp.py` | Parameter ownership checks and gradient delivery to the module's FSDP hooks |
| `collective.py`, `moonep_collective.py` | Shared collective order and default managed NF implementation |
| `dedup/dedup_collective.py`, `chunk/chunk_execution.py` | Peer/token-grouped forward and interleaved per-round execution |
| `expert_parameters.py` | Shared collective prepare-W, lease, gradient-return and home accumulation |
| `megamoe_execution.py` | Upstream MegaMoE physical slot mapping and HP W/G binding |
| `external_execution.py` | Factory-based execution and route lowering for the existing routed backend |

NF dispatches token selections, waits for W at the first expert compute, saves
activations, releases the original-forward lease and returns choice outputs.
`combine_selection_outputs` applies scores in the outer graph. Dedup shares the
collective backward order and retains its score-aware packet layout. Chunk borrows
W in its first compute round and submits dW at its complete-gradient producer.
Removing both optional package directories leaves the default managed NF import
and execution available. Replay retains the last lease for real backward.

`executors[layer]` is a stable binding. `executions[key] = (binding, plan)` retains one
original invocation's routing until its true backward completes. `weight_leases[key]`
is a shorter-lived physical weight borrow. Returning a lease does not retire a plan.
Service resolves these registries before passing concrete binding/plan/lease data to
Resources. The external backend receives EP geometry, tensors, options and the shared
statistics counter. It owns physical lowering and workspaces. The shared
`RoutingPlacement` provides counts and destination quotas to each lowering.
NF builds its execution plan in `routing/collective_execution_plan.py`.

## Preparation and update boundaries

Bind the existing EP mesh before FSDP. Call `prepare_module_runtimes(model)` after
FSDP wrapping and materialization. Compatible expert units borrow one service;
separate models remain isolated by that preparation call. Parameters, state-dict
keys and optimizer ownership remain with the original modules. Expert TP is
unsupported and EP=1 keeps the family's local fallback.

Managed execution requires output weighting, static top-k, supported SwiGLU and
`overlap_shared_expert=False`. Both paths use ordinary `loss.backward()` and call
`service.finish_step()` after
gradient delivery and before `optimizer.step()`. `close_module_runtimes(model)` closes
each service through its fixed owner; repeated close is harmless. Incompatible
Megakernel service groups and invalid local schedules fail explicitly. Every rank
must execute the same model schedule; local failures terminate the distributed job.

## FSDP hooks

The MoonEP hook implementations live in `MoonEPGroupedExperts`. FSDP discovers
module lifecycle hooks through weak references; applications do not register them.

| Hook | Caller and purpose |
| --- | --- |
| `fsdp_pre_forward(state, args, kwargs)` | Scheduler, after input casting: capture this invocation before home restoration |
| `fsdp_prefetch_submitted(state, direction)` | Target scheduler, after native backward prefetch submission: record a candidate for the active backward window |
| `fsdp_post_unshard(state)` | Whole-unit completion: prepare replicas using ready home parameters |
| `fsdp_pre_reduce(state)` | Before normal FSDP reduction: join producer/remote gradients and install or merge the home contribution |

For the non-pipeline GLM schedule, the true backward EP exit may install the
immediate successor's already-prefetched home parameters on the same compute
stream. The post-unshard hook copies the data needed by replica preparation
before the replica stream can read it. Other invocations prepare their replicas
at their demand boundary. The first replica reader joins the weight-ready event.

Both paths publish gradients for `fsdp_pre_reduce`. The contribution may carry
a backend completion callback and a stream for compatible FSDP reductions.
The result consumer waits the recorded event even when EFS has size one.
For delayed reduction, FSDP also consumes pending gradients before its root fallback.

FSDP gathers each expert parameter using its configured dtype before notifying
MoonEP through `fsdp_post_unshard`. `MixedPrecisionPolicy.custom_params` can
override the dtype of individual parameters in the same unit.

## Whole-region checkpoint replay

`wrap_moonep_checkpoint` installs non-reentrant eager checkpoint with `early_stop=False`
before FSDP wrapping. A region can contain multiple independent expert modules. For two MoT experts U/G,
original F and replay R both run U→G; true B completes G→U. This removes the need to
split the decoder checkpoint, allowing QKV and projected activations to be released
at the original whole-layer boundary. U/G remain two independent FSDP units.
`checkpoint_replay.py` records original `expert_calls` and `route_calls` in separate
ordered lists; replay uses independent cursors and reuses each original key/plan.
Only routing IDs are cached; scores remain differentiable.

Replay entry calls `Service.begin_checkpoint_replay` with each service's last
original call in the region. An ordered backend may restore parked storage
at this boundary or at the first expert output-gradient hook. Admission at
either boundary preserves the original trace until its true backward. At the next expert bind, the previous replay
lease is returned through the backend's last-reader protocol. True backward still
completes keys in reverse original order. FSDP restores intermediate released leases
with a fresh home-ready fence; `replay_released` must drain before the next step.

Standalone NF supports repeated bindings/routers in one region. Reusing the same
FSDP expert module for multiple live original calls remains rejected. A backend
that declares an ordered window requires the registered forward order and
validates reverse order at the common autograd boundary.
VeOmni's separate router cache retains its same-router-repeat limitation; HP's ordered
route helper does not change that adapter's contract.

## Allocation and physical providers

`routing.placement.select_expert_allocation(counts, capacity, implementation=...)`
is the managed placement entry. `counts[source_rank, expert]` counts original selected
token rows; `capacity` bounds the number of distinct remote experts received per rank.
The returned `allocation[expert, compute_rank]` counts rows that rank will execute.
Status `[7]` contains validity and migration/copy diagnostics plus fallback selection.

NF's standard device/table-graph path and its CPU fallback use `tensor`. NF's NPU
dedup/selection-v1 eager descriptor path and Megakernel's admitted host descriptor
path use `host`. The choice is explicit,
not inferred from where a tensor happens to reside: tensor operations must remain
traceable, while the host path already needs CPU descriptors and preserves its
NumPy planning policy. Both implementations preserve the same managed allocation
policy and return INT64 allocation `[expert, rank]` plus status `[7]`.
Tensor execution defers data-dependent validity to the existing control boundary.
The default collective-autograd planner keeps its original separate policy.

Plain NF does not require HyperMulticore. Device FD resolves optional transport
primitives lazily through `external_execution.py`. The managed factory independently
owns Megakernel execution and uses the same routed payload, manifest, matching
Torch schemas and private SHMEM libraries. HP passes native implementations
only borrowed local views, physical gradient targets and a collective stream.

`execution_options` carries the `token_dedup` switch, gradient accumulation fusion and
backend-specific options. `chunk_rows` selects the NF token pipeline and cannot be
combined with Megakernel or dedup execution.

For `megamoe_managed`, HP uses the same placement for collective W/G and for the
virtual expert IDs supplied to MegaMoE. Its FSDP post-unshard can submit the W
lease before native execution. The native backward consumes that lease and
delivers physical dW to HP when its fused kernel has been submitted. HP queues
guest G on the EP stream, publishes the home contribution and passes the packet
to the original pre-reduce hook. G overlap is limited by the completion of the
fused kernel, and requires independent work after that boundary.

## Control communication

Managed execution creates no auxiliary Gloo groups and performs no object-based
startup, backward-entry or W-slot validation collectives. Local shape, ownership,
provider and execution-order checks remain; rank-local failure requires terminating
the distributed job rather than converging diagnostic results before each phase.

Routing counts and token/W/G payloads still use the EP device group. Host placement
also consumes local D2H metadata; that copy is not inter-rank CPU communication.
SHMEM bootstrap IDs and final lifecycle results remain necessary, and use device
tensor control frames on HCCL. Symmetric window initialization/free barriers retain
their HCCL device transport and host completion requirement.
