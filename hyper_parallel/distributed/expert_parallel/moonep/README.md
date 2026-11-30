# MoonEP execution

`MoonEPGroupedExperts` owns the Parameters and calls `MoonEPContext.execute_experts`
with original tokens and router outputs. `execution_backend` selects the unchanged
`collective_autograd` default, `collective_managed`, or `megakernel_managed`.
The constructor accepts `native_routed` as a compatibility spelling and immediately
normalizes it to `megakernel_managed`.

## Read the execution path

This reading path describes managed execution. The default backend branches in
`MoonEPContext.execute_experts` to `_execute_collective_autograd` and bypasses Service
and the four managed Functions. Start with these objects and leave transport/kernel
internals until the second pass:

| Object | Responsibility | Implementation |
| --- | --- | --- |
| Module | Parameter identity, forward entry, five FSDP hook implementations and gradient delivery | `components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py` |
| Binding | Borrow the module's current weight views and static EP geometry | `expert_binding.py` |
| Service | Invocation keys, retained plans, lease registry, backend selection and local schedule validation | `context_execution_service.py`, `execution_lifecycle.py`, `execution_policy.py` |
| Function | One explicit forward/backward sequence and its saved tensors | `expert_autograd_functions.py` |
| Resources | Physical tables, slots, streams, events, domains and scratch | `backends/collective/expert_parameter_resources.py`, `backends/megakernel/megakernel_execution_resources.py` |
| Stages | Token movement and expert mathematics at the Function's actual call sites | The corresponding backend's `stage_operations.py` |

Read `Service.execute_experts` and `_execute_expert_graph` first. The selector calls
one of `DenseExpertFunction`, `DedupExpertFunction`, `ChunkExpertFunction`, or
`MegakernelExpertFunction`; weighting outside the custom Function remains explicit.
Then read the selected Function's `forward` and `backward` together. There is no Flow,
codec, stage protocol, or order enum between the Function and its stages.

NF dense forward executes: prepare operands, dispatch tokens, acquire weights,
compute experts, save tensors, release the original-forward lease, return expert
outputs, and call its stage combine (currently an identity return for dense).
Service then applies the final score weighting and per-token sum in
`combine_selection_outputs`. Replay retains its last lease for backward. Megakernel acquires
before operand preparation, waits for readiness inside expert computation, and
releases after source combine. Chunk keeps its explicit chunk pipeline and last-chunk
weight-gradient producer boundary.

`executors[layer]` is a stable binding. `executions[key] = (binding, plan)` retains one
original invocation's routing until its true backward completes. `weight_leases[key]`
is a shorter-lived physical weight borrow. Returning a lease does not retire a plan.
Service resolves these registries before passing concrete binding/plan/lease data to
Resources. Resources borrow the bindings and the same statistics Counter; they do not
receive a Service argument or call back into its registries.

## Preparation and update boundaries

Bind the existing EP mesh before FSDP. Call `prepare_module_runtimes(model)` after
FSDP wrapping and materialization. Compatible expert units borrow one service;
separate models remain isolated by that preparation call. Parameters, state-dict
keys and optimizer ownership remain with the original modules. Expert TP is
unsupported and EP=1 keeps the family's local fallback.

Managed execution requires output weighting, static top-k, supported SwiGLU and
`overlap_shared_expert=False`. Megakernel training calls `service.backward(loss)`
once per loss. NF uses ordinary backward. Both call `service.finish_step()` after
gradient delivery and before `optimizer.step()`. `close_module_runtimes(model)` closes
each service through its fixed owner; repeated close is harmless. Incompatible
Megakernel service groups and invalid local schedules fail explicitly. Every rank
must execute the same model schedule; local failures terminate the distributed job.

## FSDP hooks

All five MoonEP hook implementations live in `MoonEPGroupedExperts`. FSDP discovers
module lifecycle hooks through weak references; applications do not register them.

| Hook | Caller and purpose |
| --- | --- |
| `fsdp_pre_forward(state, args, kwargs)` | Scheduler, after input casting: capture this invocation before home restoration |
| `fsdp_post_unshard(state)` | Whole-unit completion: prepare replicas using ready home parameters |
| `fsdp_pre_reduce(state)` | Before normal FSDP reduction: join producer/remote gradients and install or merge the home contribution |
| `fsdp_pre_all_gather(mesh, outer_size, outer_stride, module, mp_policy, *, param_name, local_tensor, gather_info)` | HP module parameter adaptation: return physical payloads and opaque metadata |
| `fsdp_post_all_gather(outputs, metadata, param_dtype, *, out=None, param_name, local_tensor)` | HP module parameter adaptation: reconstruct first output or update its stable `out` |

The remote-gradient join differs by backend: NF waits in `fsdp_pre_reduce` through
`wait_home_gradients`; Megakernel joins earlier inside Function backward through
`TransferDomain.complete_gradients`, then publishes completed home gradients. A short
CPU hook duration alone does not establish whether device communication was hidden.

The last two methods are explicitly selected per parameter with
`fsdp_all_gather_hook_params`; the default is empty, so ordinary BF16 uses the existing
fast path. A selected module pair takes precedence over a Tensor pair. Without module
selection, FSDP calls the actual local Tensor's Torch-style hooks: pre accepts the
canonical five positional arguments (or legacy mesh only), and post accepts
`(outputs, metadata, param_dtype, *, out=None)`. First post returns `(tensor, inner_tensors)`;
reuse receives the same Parameter as `out` and its return value is ignored.

Each request runs pre once, retains ND local storage and opaque metadata, and passes
all payloads through the same physical packer in fused and nonfused execution. Mixed
dtypes are packed as bytes. Post runs only after every payload is ready. FSDP owns
output/inner storage retirement; the module hook does not clear gradients. Forward
and backward request phases are frozen at submission. A forward-only representation
is refreshed for backward, including unused prefetch and replay demand.

Extensions currently require even dim-0 sharding. Manual reset before first forward
refreshes dtype facts. Changing a previously reconstructed stable Parameter's target
compute dtype requires rebuilding its FSDP unit and fails explicitly. Existing core
registration APIs remain available for independent legacy callers, mutually exclusive
with automatic module discovery.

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
original call in the region. Megakernel restores parked storage without reading
homes or advancing the backward token. At the next expert bind, the previous replay
lease is returned through the backend's last-reader protocol. True backward still
completes keys in reverse original order. FSDP restores intermediate released leases
with a fresh home-ready fence; `replay_released` must drain before the next step.

Standalone NF supports repeated bindings/routers in one region. Reusing the same
FSDP expert module for multiple live original calls remains rejected. Megakernel
still requires the fixed registered original-forward order and controlled backward.
VeOmni's separate router cache retains its same-router-repeat limitation; HP's ordered
route helper does not change that adapter's contract.

## Allocation and physical providers

`routing.expert_placement.select_expert_allocation(counts, capacity, implementation=...)`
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

`routed_experts_provider.py` is the sole physical-provider portal and lazily resolves
`hyper_multicore.routed_experts`. Plain NF does not require HyperMulticore. Megakernel
and device-FD require the independent routed payload, manifest, matching Torch schemas
and private SHMEM libraries. Shared FD/route/communicator helpers are outside the
Megakernel backend. No kernel implementation or schema registration is embedded here.

`execution_options` carries dedup protocol/ratios, gradient accumulation fusion and
Megakernel reuse options. `chunk_rows` selects the NF token pipeline and cannot be
combined with Megakernel or dedup execution.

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
