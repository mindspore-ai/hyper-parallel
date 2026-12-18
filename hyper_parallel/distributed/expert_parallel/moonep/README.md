# MoonEP execution

`MoonEPGroupedExperts` owns the Parameters and calls `MoonEPContext.execute_experts`
with original tokens and router outputs. `execution_backend` selects the
`collective_autograd` default, `collective_managed`, or `megamoe_managed`.
VeOmni exposes `nonfused` and `megamoe`. Both route per top-k choice. The
`megamoe` variant uses the upstream BF16 or indexed MXFP8 Push executor with an HP-owned replica plan.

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
| `fsdp_prefetch_submitted(state, direction)` | Target scheduler after forward or backward prefetch submission. MoonEP records only backward candidates. |
| `fsdp_post_unshard(state)` | Whole-unit completion: prepare replicas using ready home parameters |
| `fsdp_reduce_gradients(state)` | Consume the pending gradient delivery and issue the selected expert gradient exchange |

Forward submission signals neither a ready home tensor nor a valid token route.
Managed MXFP8 MegaMoE waits for the actual module's post-unshard hook. After
route admission, MoonEP stages its home parameters and submits the col data
and scale exchange on the EP stream. The consumer waits on its completion
event. This works without a forward prefetch notification or a particular
expert shard size. Replay follows the retained backward lease.

Backward replica prefetch is enabled by default for managed NF and MegaMoE.
For layers A then B, configure FSDP to prefetch A during B's backward with
`B.set_modules_to_backward_prefetch([A])`. After FSDP submits A's parameter
AllGather, A's hook records a candidate. On B's true backward exit, MoonEP
joins that prefetch and starts preparing A's replica table if A is next in
reverse order, the stream and version match, and A has no live lease.
A's first reader waits on the ready event. Without a matching prefetch or
when gradient finalization is deferred, preparation remains demand-driven.

Managed NF and MegaMoE publish the local and replica weight gradients and the
forward routing plan. On the two-stage fallback, the FSDP hook packs both replica matrices into one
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

NF uses the tensor planner on the routing device. On supported A3 devices,
the optional HyperParallel extension builds the MegaMoE device route and
collective splits. MegaMoE receives the device count table and host capacity
summary. The Host Plan uses the same placement policy when the extension
is unavailable or does not support the geometry. The default
collective-autograd planner keeps its original policy.

NF uses collective token transport. Only `megamoe_managed` loads the
upstream HyperMulticore MegaMoE executor.

`execution_options` configures managed prefetch and gradient accumulation.
For managed MegaMoE, MXFP8 uses bounded indexed Push. Set
`device_route_token_bound` to a common upper bound on **local input tokens**
after partitioning and padding. For example, 4096 tokens and Top-6 reserve
24576 receive rows. Without a fixed limit, all peers use the largest source
length in the admitted plan. The placement must balance physical loads.
The executor rejects source or receive overflow before publishing records.
The external planner supplies the counts and no second count vote is needed.

BF16 Push (including A3) retains exact execution. Leave `device_route_token_bound`
unset. Both precisions accept `initial_token_capacity` and
`initial_receive_capacity` to reserve workspace at first bind. Reservations
are rounded up to 128 rows and can grow. Use identical settings on every EP
rank. VeOmni exposes `VEOMNI_MOONEP_INITIAL_TOKEN_CAPACITY` and
`VEOMNI_MOONEP_INITIAL_RECEIVE_CAPACITY`.

### Optional indexed Push optimizations

For MXFP8 on A5, `early_prepare: true` requires a fixed source bound. It
prepares the bound plan and private buffers during the existing control copy
once the workspace has been bound. The original forward consumes the buffers
once. Recompute uses fresh buffers. There is no new FSDP hook.

The EP8 Host compiler for 16 experts, two guest slots and a single EP
gradient plane supports `compact_ids: true` and `placement_policy`:

- `balanced` (default) keeps the original equal-load allocation.
- `traffic` compares feasible equal-load placements using the busiest
  source/destination pair, aggregate remote rows and full expert copies.
- `selective` also considers returning small copies to their owners within
  `device_route_token_bound * top_k`. This may increase peak receive rows.
  Enlarging the bound increases activation and workspace reservations.

Use the same options and compiled library on every rank. Rebuild the EP8
host library when changing placement policy. Unsupported routes retain the
standard balanced fallback. BF16 Push on A3 keeps exact metadata.

The FSDP root's `set_reduce_comm_interval()` controls when the non-fused
scheduler consumes RS results. VeOmni exposes this as
`VEOMNI_FSDP_REDUCE_INTERVAL`. The interval is measured in FSDP units, and a
larger value keeps more RS buffers outstanding and can defer HSDP replica
AllReduce.

For `megamoe_managed`, HP uses the same placement for collective W/G and for the
virtual expert IDs supplied to MegaMoE. Its FSDP post-unshard can submit the W
lease before native execution. The native backward consumes that lease and
delivers physical dW to HP when its fused kernel has been submitted. The FSDP
hook waits for dW readiness before submitting the gradient exchange. This
exchange does not rely on spare compute time inside the MegaMoE kernel.

## Expert gradient exchange

Both managed backends default to one EP × EFS AllToAllV per synchronized
expert unit when EP > 1, replica capacity is positive and EFS = 2. Both
parameters must be trainable, reduce in FP32 and shard evenly along a
non-expert axis. The direct path accumulates home gradients in FP32, sends
replicas and home slices to their final shards, and sums locally. FSDP still
handles averaging and HSDP replica AllReduce.

Set `execution_options={"direct_gradient_exchange": False}` on every rank to
keep separate EP replica return and EFS ReduceScatter. Explicitly disabling
`gradient_accumulation_fusion` or using an unsupported layout also keeps the
previous path. No-sync microsteps return replicas within EP and defer EFS
reduction. An explicitly supplied exchange takes precedence over automatic
selection.

## Control communication

Managed execution creates no auxiliary Gloo groups and performs no object-based
startup, backward-entry or W-slot validation collectives. Local shape, ownership,
provider and execution-order checks remain; rank-local failure requires terminating
the distributed job rather than converging diagnostic results before each phase.

Direct exchange checks the EP and EFS rank lists with two device AllGathers
once per group pair per service. Layers share the plane group and exchange
stream. Forward routing counts use the full plane to prepare backward splits.
Tokens and replica weights stay within EP. Host placement consumes local D2H metadata.
SHMEM bootstrap IDs and final lifecycle results remain necessary, and use device
tensor control frames on HCCL. Symmetric window initialization/free barriers retain
their HCCL device transport and host completion requirement.
