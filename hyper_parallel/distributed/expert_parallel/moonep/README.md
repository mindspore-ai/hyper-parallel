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
quotas to each lowering. NF builds balanced plans in `routing/plan.py` and
bounded plans in `routing/bounded.py`.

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

## MoonEPDevicePlanner for BF16 and MXFP8 MegaMoE

Select `replica_planner: moonep` and `placement_policy: bounded` on every
managed FSDP expert. Weight transport is independent of placement. Use
`weight_transport: hccl` on A3 BF16. The planner sees logical experts and
current counts. One host readback per layer supplies the HCCL splits and
the source and receive summary for exact BF16 Push. Push compiles offsets directly
from the compact device INT32 quotas used to render the physical IDs.
Contiguous sends reuse a slice of local slot indices created at admission.
Repeated or reordered sends upload the exact index sequence in wire order.
The host validates conservation and receive capacity before weight exchange. The initial receive
reservation uses the configured bound and factor, rounded to 128 rows.
An unavailable device planner or failed placement stops the run. There is no
fallback to the balanced HP planner. BF16 does not use MXFP8 axis caches.

```yaml
execution_backend: megamoe_managed
execution_options:
  precision: bf16
  placement_policy: bounded
  replica_planner: moonep
  weight_transport: hccl
  device_route_token_bound: 4096
  device_route_receive_factor: 1.3
```

For BF16 managed MegaMoE, `defer_replica_gradients` defaults to true.
With unsharded, unreplicated expert parameters, MoonEP queues the reverse
exchange and ordered merge on a separate stream. The final microbatch uses
the FSDP completion event. Earlier microbatches join before backward returns.
Set the option to false for a synchronous comparison. Sharded final deliveries
still use the configured gradient exchange.

BF16 releases the physical table after use. Replay and backward restore
home weights and fetch the required guest rows again. The device-planned
MXFP8 examples also use `cache_backward_weights: false`. Forward quantizes
only the column axis. With peer weights, a microbatch manifest supplies the sparse
splits for rebuilding weights from FSDP and returning gradients. Replay
reuses routing metadata. No forward guest payload survives for backward.

The old `k64` and `k64_peer` values remain aliases for `moonep` with
`hccl` and `peer` respectively. NF stays on the HyperParallel planner.

## Bounded placement on A5

The MegaMoE example `training_config_moonep_8p_bounded.yaml` uses managed FSDP
with EFS1, EP8, 16 experts, Top-6 and `moonep_replica_capacity: 2`.
Configure the same values on every participating layer and rank.

```yaml
execution_options:
  precision: mxfp8
  placement_policy: bounded
  device_route_token_bound: 4096
  device_route_receive_factor: 1.3
  cache_backward_weights: false
```

Each original forward gathers the current expert counts and a validity field
from each rank. The hard per-rank limit counts routed Top-K entries,
`ceil(global_entries * device_route_receive_factor / ep_size)`. The factor
must be in [1, 4]. For the EP8 Top-6 example with 4096 tokens per rank, 1.3 admits 31,949 entries.
The fused MegaMoE route reserves 32,000 rows after alignment. The extra
space is unavailable for routing. Other training allocations are independent.

The default host planner moves only excess rows. The following alternatives
use the same FSDP weight and gradient path. Choose at most one.

* `balance_target: 1.10` pairs the busiest and lightest available ranks
  and keeps the shortest sequence achieving its best peak. Cuts use 64-row
  boundaries. This soft target can spend more copies to reduce compute tails.
  If the result exceeds the hard cap, the original bounded planner takes over.
* `replica_planner: moonep` with `weight_transport: hccl` uses `MoonEPDevicePlanner.bind_device` from HyperMulticore
  for managed MegaMoE. It accepts
  different EP sizes and Top-K values. Expert ownership must divide evenly.
  Each rank may host between one and num_experts / ep_size guest slots.
  The native planner still checks UB space, INT32 offsets and receive capacity.
  The factor must
  be representable as an integer percentage. Native K64 capacity repair may
  fail for very small limits or uneven traffic. One control read per original
  layer provides variable HCCL splits. The planner returns only counts and
  guest identities. FSDP owns the weight leases and both replica transfers.
  MegaMoE receives physical IDs and an external weight binding. Its fused
  metadata option covers token routing only. Empty slots are compacted into source
  rank order, keeping each logical expert's per-source quotas. Physical
  ordering and reduction groups may differ from fused HotReplica.

* `weight_transport: peer` selects automatic peer access for managed
  MXFP8 MegaMoE. Both device options require `megamoe_managed`.

### FSDP peer weights on Ascend 950

Use `training_config_moonep_8p_peer.yaml` for EP8 or
`training_config_moonep_8p_ep4_efs2.yaml` for EP4 and two EFS shards.
Every layer in a service must have the same geometry, EP membership, EFS
layout and forward order. EP coordinates follow process group order.

At startup the trusted EP ranks exchange server names and CANN superpod IDs.
As in the SHMEM heap, only same-server or matching valid superpod IDs are
candidates for direct access. The runtime requests Fabric V2 when eligible
cross-server peers exist, keeping PID validation enabled. A failed V2 setup
retries server-local IPC. Each reader reports its actual mapping results.
An unsupported storage adapter or a plane without any mappings selects HCCL.
Runtime errors after publication are fatal. No collective is retried in flight.

A fully mapped EP uses device-only forward indexing. In a mixed EP, all ranks
read the compact guest matrix once per original layer, start sparse A2AV for
unmapped edges only and merge direct and wire rows in logical expert order.
An all-HCCL EP uses the same guest control. The exact variable splits of
torch.distributed.all_to_all_single require host lists. Asynchronous payload
submission does not remove that dependency. The weights and gradients never
enter MegaMoE's SHMEM heap. The mapping and the two publication banks belong
to FSDP and are collectively drained at shutdown.

After stream initialization, K64 peer lookahead joins the FSDP AllGather on
the weight stream and quantizes only the forward column axis when caching is off. It may fill the inactive
column bank early. Only an actual forward advances the bank. A different
layer at demand overwrites the speculative bytes on the same ordered stream.
The EP count AllGather waits for each local write and retires previous readers
before bank reuse. This replaces the separate publication AllReduce. The
source token order is sorted while the counts are in flight.
Only selected experts are read remotely. Empty guest slots read a local row
and have zero token quota. MegaMoE receives ordinary local physical weights
and device-generated physical IDs. It owns no replica communication.

The two banks consume 2 × home_count × aligned_expert_bytes of physical
HBM per rank outside the PyTorch allocator. Virtual address reservations
multiply that amount by EP size. The token limit does not bound these
allocations. Fully mapped reads use a cached block permutation to gather
the local and selected guest rows directly into contiguous data and scale
fields. The block divides every field and the mapped pitch. A small common
divisor or oversized index falls back to per-row assembly. Padding slots
read local bytes only. On mixed mappings the final fields concatenate
mapped and received slices in manifest order.

For a multi-server K64 peer group, routing/replica_links.py compares the
original placement with pairwise receiver swaps. It minimizes the largest
number of equal-size replica payloads sent or received off-server by any
one server. Total cross-server copies break ties, followed by stable
candidate order. A remote destination remains eligible. The search bounds
its candidate table, keeps the original maximum token load and the bound
on load plus longest expert, and preserves each source's K64 cut. Experts
with several guest destinations keep their original order. A wide repair
with several active slots on one rank bypasses swaps. The decisions use
device tensors and introduce no new collective or per-layer host read.
This cost model assumes equal link rates and uses EP replica edges. It
does not estimate congestion or include EFS shard traffic.

The peer examples release forward payloads after use. Checkpoint replay
rebuilds column data and backward rebuilds row data from restored FSDP
weights. The final original forward starts a pinned
copy of the compact guest manifest (8 layers × 8 ranks × 2 slots × 4 bytes).
For direct EFS2 reduction the two shards exchange their independent manifests
on a separate stream before this copy. Each shard receives the full pair
once per synchronized microbatch. No-sync microbatches need only local EP
information. The first restore joins the manifest. The host reuses sorted slots for weight packing and gradient return without an index
upload. Incomplete layer sets submit their
manifest on demand. Weight reconstruction and FP32 gradient returns reuse the same
ordered sparse splits. The first exchange can incur a cold wait.

With the default host planner, ranks within the limit keep their local experts. Overloaded ranks move
only the excess, preferring one guest for each overloaded source. If
guest slots run out, the planner retries with the balanced allocation.
It checks row conservation, non-negativity, slot count and the receive
limit before dispatch. The policy never drops a token to meet the limit.

Bounded placement uses PyTorch and HCCL without a separate MoonEP kernel
build. The default planner downloads an 8 × 17 INT32 count packet per original layer while
the device sorts its local choices. The host computes the same guest list
on all ranks. MegaMoE builds the token metadata on device from physical
IDs. NF uses exact source and destination splits without padding.

With the optional host dual cache the FSDP prefetch hook quantizes
both axes of local weights. As soon as
guest identities are known, the weight stream sends only requested rows
and the compute stream renders physical IDs. Checkpoint replay reuses
the original placement and quantized weights. The first transfer on a
dedicated HCCL group retains its cold-start fences.

The owner receives gate/up and down gradients in the original dtype and
peer order. Empty participants join the packed exchange. Each exported row accumulates
its contributions in FP32 in peer order with a single final cast. This
avoids unordered BF16 reductions for repeated expert indices.

### Overlapping the gate and pricing optional replicas

The experimental A5 configuration is `training_config_moonep_8p_overlap.yaml`.
The following independent settings belong in the managed expert's
`execution_options`. Both are disabled by default.

```yaml
overlap_router: true
replica_cost_rows: [1024, 256, 768]
```

Enable `overlap_router` only when the same module's `gate` feeds its
`experts` directly. The final selection after forced balancing triggers
the callback. The auxiliary loss can select different experts and never
triggers a second vote. The weight stream waits for TopK, publishes the
FSDP-prefetched home, votes on the replica group, plans, reads the mapped
weights and renders physical IDs. The consumer checks the original IDs and
joins the completion event. This requires MXFP8 peer transport and disabled
backward caching. Missing prefetch, cold initialization and mixed links
follow demand scheduling. Checkpoint replay consumes the retained route.

`replica_cost_rows` works with MoonEPDevicePlanner for BF16 and MXFP8.
The three nonnegative integer prices describe exposed forward weight read,
backward reload and gradient return per replica. The example is an experiment,
not a calibration. For each phase divide exposed microseconds per replica
by the measured microseconds per unit of the compute estimate. Set a fully
hidden phase to zero. Use identical prices across ranks.

For each rank the planner estimates compute work as assigned rows plus
the longest expert slice. It adds the price of the busiest transfer direction
at that rank in each phase. The reverse gradient exchanges swap senders
and receivers. All ranks use the maximum resulting cost as their common
budget. The planner can restore an isolated donor and recipient to their
home layouts when both meet that budget and the receive cap. A fully local
plan must satisfy both checks on every rank. Shared edges remain intact
unless the whole plan goes local. The model assumes full duplex transfers
and does not estimate per-link queue times or search all placements.
All decisions use current counts on device, preserving source order, the
failure marker and the existing inter-server tie breaking.

### Shared replica placement and weight caching

The A5 configurations in the repository root use the original SuperFlickr
data path and disable checkpoint writes.

| Configuration | Placement and transport |
| --- | --- |
| `training_config_moonep_8p_peer.yaml` | Peer forward column reads and on-demand HCCL restoration |
| `training_config_moonep_8p_k64.yaml` | MoonEPDevicePlanner with on-demand HCCL transfers |
| `training_config_moonep_8p_bounded.yaml` | Bounded MegaMoE with device token metadata |
| `training_config_moonep_8p_nf_dual.yaml` | Balanced NF with on-demand weights and deferred gradients |

Both managed paths use `ReplicaPlan` for W/G ownership and use separate token
plans for physical IDs or NF permutations. The two MXFP8 layouts differ.
MegaMoE uses column payloads for forward/replay, row payloads for backward
and fixed-capacity tables. NF transposes the home weights and consumes row
payloads for forward/replay and column payloads for backward. Host-planned NF uses only
active slots in grouped matmuls. With dual caching enabled, HCCL MegaMoE sends column data and scales first. It records a forward
event before sending the backward row payload on the same FSDP weight
stream. Both transfers use identical sparse peer order, including zero-byte
participants. Other dual exchanges pack both axes in one message. A cached lease belongs to
one execution key and one parameter version. It expires after true backward.

### NF baseline without HyperMulticore

Use `training_config_moonep_8p_nf_dual.yaml` for eight ranks with EFS1.
It uses HyperParallel balanced routing, HCCL token exchange and the ordinary
shifted mHC implementation with native Sinkhorn and mHC Post. The NF benchmark
uses only the outer NPU profiler.
Omit `replica_planner` to use the built-in planner. The baseline has no
MegaMoE receive reservation or device planner dependency.

```yaml
execution_backend: collective_managed
moonep_replica_capacity: 2
execution_options:
  precision: mxfp8
  placement_policy: balanced
  cache_backward_weights: false
  defer_replica_gradients: true
```

The NF planner uses current counts and strict balance. Checkpoint replay
reuses placement metadata. Each phase requests the weight axis it consumes
and sends the rows selected by that placement. Returned replicas for each exported expert are
summed in wire order in FP32 before rounding back to the home gradient dtype.
The token dX stream remains on the original EP group. On A5 each dedicated
replica group drains its W stream immediately before and after its first real
MXFP8 weight exchange, including peers with no rows. The cold path prevents
stale guest payloads. It does not copy tensors to the host. Later layers,
replays and step boundaries do not repeat these two host waits. Deferred merging uses
the existing FSDP completion event for EFS1. BF16 contributions retain their
original dtype and accumulation order. Deferred finalization bypasses this
fast path. For sharded parameters only no-sync FP32 accumulation on the
K64 peer path can defer the EP return.

## FSDP hooks

The MoonEP hook implementations live in `MoonEPGroupedExperts`. FSDP discovers
module lifecycle hooks through weak references; applications do not register them.

| Hook | Caller and purpose |
| --- | --- |
| `fsdp_pre_forward(state, args, kwargs)` | Scheduler, after input casting: capture this invocation before home restoration |
| `fsdp_prefetch_submitted(state, direction)` | Target scheduler after forward or backward prefetch submission. Bounded placement also quantizes local weights. |
| `fsdp_post_unshard(state)` | Whole-unit completion: prepare replicas using ready home parameters |
| `fsdp_reduce_gradients(state)` | Consume the pending gradient delivery and issue the selected expert gradient exchange |

Forward submission signals neither a ready home tensor nor a valid token route.
By default managed MXFP8 MegaMoE waits for the actual module's post-unshard hook. After
route admission, MoonEP stages its home parameters and submits the col data
and scale exchange on the replica stream. The consumer waits on its completion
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
forward routing plan. Bounded EFS1 returns both matrices in one AllToAllV at the FSDP hook. On the two-stage fallback, the FSDP hook packs both replica matrices into one
AllToAllV over the assigned weight group. For FP32 accumulation with evenly sized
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

Balanced NF uses the tensor planner on the routing device. On supported A3 devices,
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
after partitioning and padding. At 4096 tokens and Top-6 the balanced path
reserves 24576 receive rows. Without a fixed limit, all peers use the largest
source length in the admitted plan. The external balanced planner supplies
the counts. Predictive placement instead reserves 82176 rows and uses the
fused route prologue to compute counts from the current physical IDs.
MXFP8 uses dense per-expert lowering. The BF16 scheduler option
`nominal_schedule` cannot be enabled for MXFP8.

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
hook waits for dW readiness before consuming the gradient exchange. This
exchange does not rely on spare compute time inside the MegaMoE kernel.

## Expert gradient exchange

Both managed backends default to one EP × EFS AllToAllV per synchronized
expert unit when EP > 1, replica capacity is positive and EFS = 2. Both
parameters must be trainable, reduce in FP32 and shard evenly along a
non-expert axis. The K64 peer path additionally accepts two regular expert-axis
shards. It sends each whole guest row only to its owning shard, using the
logical IDs retained in the manifest. The direct path accumulates home gradients in FP32, sends
replicas and home slices to their final shards, and sums locally. FSDP still
handles averaging and HSDP replica AllReduce.

Set `execution_options={"direct_gradient_exchange": False}` on every rank to
keep separate EP replica return and EFS ReduceScatter. Explicitly disabling
`gradient_accumulation_fusion` or using an unsupported layout also keeps the
previous path. No-sync microsteps return replicas within EP and defer EFS
reduction. With K64 peer routing and full FP32 accumulation buffers, this
return runs on the merge stream. An autograd completion callback inserts
the consumer dependency before the next microbatch can reuse the buffers.
The synchronized microbatch keeps the fused EP × EFS exchange. An explicitly
supplied exchange takes precedence over automatic selection.

## Control communication

Managed execution creates no auxiliary Gloo groups. K64 discovers topology
once at startup. Peer setup also exchanges trusted mapping handles and status
at startup. There are no per-layer object collectives. Local shape, ownership,
provider and execution-order checks remain; rank-local failure requires terminating
the distributed job rather than converging diagnostic results before each phase.

Direct exchange checks the EP and EFS rank lists with two device AllGathers
once per group pair per service. Layers share the plane group and exchange
stream. Host routing uses full-plane counts. K64 peer routing gathers counts within
EP and exchanges the compact guest manifest across EFS.
Tokens and replica weights stay within EP. Host placement consumes local D2H metadata.
SHMEM bootstrap IDs and final lifecycle results remain necessary, and use device
tensor control frames on HCCL. Symmetric window initialization/free barriers retain
their HCCL device transport and host completion requirement.

### Experimental MegaMoE readiness controls

All options are off by default. A working example is
`training_config_moonep_8p_readiness.yaml` at the repository root.

* `readiness_planner: true` selects HyperMulticore's dedicated
  `MoonEPReadinessPlanner` for `replica_planner: moonep`. It uses the current
  vote, the same receive factor and physical slots. The legacy pricing pass
  is skipped. The three `replica_cost_rows` entries price the forward read,
  backward reload and reverse gradient separately. `gradient_overlap_rows`
  subtracts a measured hiding budget from the gradient cost and defaults
  to zero. The row model is a heuristic. Validate real step times.
* `async_router: true` needs `overlap_router: true` and uncached MXFP8 peer
  weights. One worker submits the vote, placement, reads and physical IDs.
  The caller owns the bank and joins the worker at expert demand. Cold or
  mixed transports continue to use demand binding.
* `prioritize_replay: true` submits the next live checkpoint's column weights
  before deferred gradient return. Row weights follow the return submission.
  A separate EP group keeps gradient order independent of local lookahead.
  Direct EP × EFS gradient exchange keeps its existing plane.

The ranking policy also supports BF16 device placement without either
MXFP8 switch. NF does not load the HyperMulticore planner.

### Checking entry skew in the SuperFlickr benchmark

The readiness YAML uses the existing `IsolatedSuperFlickrLoader` on Linux.
The extra CPU process packs samples and sends each batch with its matching
cursor. This keeps Python packing off the interpreter that submits expert
work. Use the same loader in the HotReplica comparison and keep the seed,
worker count, sample order, packing policy and CPU affinity identical.
Verify data order and total step time as well as the forward intervals.

For a single profiled microbatch with aligned clocks, run
`python scripts/analyze_moonep_entry.py <result-dir>/profile --ranks 0 1 2 3 4 5 6 7`.
Select the actual members of one EP group. The CSV reports device task start
spread and its decomposition for the same two endpoint ranks. Host delta
is the difference between their ACL API start times. Queue delta includes
everything between API start and device task start. Either component can
be negative. The sum equals entry skew. This comparison requires one
ordered trace per rank and a common time base. A spread of kernel durations
alone cannot establish entry skew.
