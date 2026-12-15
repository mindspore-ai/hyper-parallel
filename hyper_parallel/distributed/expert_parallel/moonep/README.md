# MoonEP execution

`MoonEPGroupedExperts` owns the Parameters and calls `MoonEPContext.execute_experts`
with original tokens and router outputs. `execution_backend` selects the
`collective_autograd` default or `collective_managed`. Both route per Top-K choice.

## Read the execution path

The managed path enters through `MoonEPExecutionService.execute_experts`. It
retains one plan per invocation. The EP configuration handshake admits the
collective execution.

| Location | Responsibility |
| --- | --- |
| `runtime.py`, `lifecycle.py` | Binding, invocation IDs, retained plans, leases, prefetch candidates and execution selection |
| `fsdp.py` | Gradient delivery to the module's FSDP hooks |
| `moonep_collective.py` | Dense managed NF and its collective forward and backward |
| `expert_parameters.py` | Shared collective prepare-W, lease, gradient-return and home accumulation |

NF dispatches token selections, waits for W at the first expert compute, saves
activations, releases the original-forward lease and returns choice outputs.
`combine_selection_outputs` applies scores in the outer graph. Replay retains
the last lease for real backward.

`executors[layer]` is a stable binding. `executions[key] = (binding, plan)` retains one
original invocation's routing until its true backward completes. `weight_leases[key]`
is a shorter-lived physical weight borrow. Returning a lease does not retire a plan.
Service resolves these registries before passing concrete binding/plan/lease data to
the shared parameter resources. `RoutingPlacement` provides counts and destination
quotas to each lowering. NF builds its execution plan in `routing/plan.py`.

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
each service through its fixed owner. Every rank must execute the same model
schedule, and local failures terminate the distributed job.

## FSDP hooks

The MoonEP hook implementations live in `MoonEPGroupedExperts`. FSDP discovers
module lifecycle hooks through weak references; applications do not register them.

| Hook | Caller and purpose |
| --- | --- |
| `fsdp_pre_forward(state, args, kwargs)` | Scheduler, after input casting: capture this invocation before home restoration |
| `fsdp_prefetch_submitted(state, direction)` | Target scheduler, after native backward prefetch submission: record a candidate for the active backward window |
| `fsdp_post_unshard(state)` | Whole-unit completion: prepare replicas using ready home parameters |
| `fsdp_reduce_gradients(state)` | At FSDP's reduction boundary: return and merge replica gradients over EP, then submit the expert ReduceScatter over EFS |

For the non-pipeline GLM schedule, the true backward EP exit may install the
immediate successor's already-prefetched home parameters on the same compute
stream. The post-unshard hook copies the data needed by replica preparation
before the replica stream can read it. Other invocations prepare their replicas
at their demand boundary. The first replica reader joins the weight-ready event.

Managed NF publishes the local and replica weight gradients and the
forward routing plan. The FSDP hook packs both replica matrices into one
AllToAllV over the existing EP group. For FP32 accumulation with evenly sized
EFS shards that preserve the expert axis, it packs local gradients while EP
communication is in flight. After waiting, it adds the received rows directly
to the packed slices. The hook then submits one ReduceScatter per reduction
dtype over the existing EFS group. EFS=1 needs only the local result, and HSDP
can continue with its native replica-group AllReduce, reusing the RS output
when its layout matches the replica buffer. A no-sync backward still
returns and merges the replicas before saving local gradients for the next
synchronized ReduceScatter.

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
original call in the region. Admission preserves the original trace until true
backward. At the next expert bind, the previous replay lease is returned after
its last reader. True backward completes keys in reverse original order. FSDP
restores intermediate released leases with a fresh home-ready fence.
`replay_released` must drain before the next step.

Standalone NF supports repeated bindings/routers in one region. Reusing the same
FSDP expert module for multiple live original calls remains rejected.
VeOmni's separate router cache retains its same-router-repeat limitation; HP's ordered
route helper does not change that adapter's contract.

## Allocation and physical providers

`routing.placement.select_expert_allocation(counts, capacity, implementation=...)`
is the managed placement entry. `counts[source_rank, expert]` counts original selected
token rows; `capacity` bounds the number of distinct remote experts received per rank.
The returned `allocation[expert, compute_rank]` counts rows that rank will execute.
The tensor planner returns two flags for placement validity and replica presence.
Both flags are consumed at the existing host control boundary.

NF uses the tensor planner on the routing device. The default
collective-autograd planner keeps its original policy. Managed execution
options control prefetch and gradient accumulation.

The FSDP root's `set_reduce_comm_interval()` controls when the non-fused
scheduler consumes RS results. VeOmni exposes this as
`VEOMNI_FSDP_REDUCE_INTERVAL`. The interval is measured in FSDP units, and a
larger value keeps more RS buffers outstanding and can defer HSDP replica
AllReduce.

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
