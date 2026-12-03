# MoonEP execution

`MoonEPGroupedExperts` owns the Parameters and calls `MoonEPContext.execute_experts`
with original tokens and router outputs. `execution_backend` selects the unchanged
`collective_autograd` default, `collective_managed`, or `megamoe_managed`.
VeOmni exposes `nonfused` and `megamoe`. Both route per top-k choice. The
`megamoe` variant uses the upstream BF16 push executor with an HP-owned replica plan.

## Read the execution path

The managed path enters through `MoonEPExecutionService.execute_experts`. It
retains one plan per invocation. The EP configuration handshake admits the
collective execution or loads the upstream MegaMoE executor.

| Location | Responsibility |
| --- | --- |
| `runtime.py`, `lifecycle.py` | Binding, invocation IDs, retained plans, leases, prefetch candidates and execution selection |
| `fsdp.py` | Gradient delivery to the module's FSDP hooks |
| `moonep_collective.py` | Dense managed NF and its collective forward and backward |
| `expert_parameters.py` | Shared collective prepare-W, lease, gradient-return and home accumulation |
| `megamoe_execution.py` | Upstream MegaMoE physical slot mapping and HP W/G binding |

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
| `fsdp_pre_reduce(state)` | Before normal FSDP reduction: join producer/remote gradients and install or merge the home contribution |

For the non-pipeline GLM schedule, the true backward EP exit may install the
immediate successor's already-prefetched home parameters on the same compute
stream. The post-unshard hook copies the data needed by replica preparation
before the replica stream can read it. Other invocations prepare their replicas
at their demand boundary. The first replica reader joins the weight-ready event.

Managed paths publish the home contribution and any replica return packet for
`fsdp_pre_reduce`. The hook joins the producer fence and EP gradient return, then
merges the home gradient before normal FSDP ReduceScatter. For delayed reduction,
the root fallback also delivers pending gradients before reducing.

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
Status `[7]` contains validity and migration/copy diagnostics plus fallback selection.

NF's standard device/table-graph path and its CPU fallback use `tensor`. The
eager MegaMoE Plan uses `host` because the upstream executor consumes CPU physical
counts. Both implementations preserve the same managed allocation policy and
return INT64 allocation `[expert, rank]` plus status `[7]`.
Tensor execution defers data-dependent validity to the existing control boundary.
The default collective-autograd planner keeps its original separate policy.

NF uses collective token transport. Only `megamoe_managed` loads the
upstream HyperMulticore MegaMoE executor.

`execution_options` configures managed prefetch and gradient accumulation.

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
