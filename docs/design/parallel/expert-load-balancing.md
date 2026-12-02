# Expert Load Balancing

Training-time expert load balancing (EPLB) spreads hot experts' work across expert-parallel (EP) ranks
with temporary replicas. It addresses the slow rank within a single MoE invocation.
[Generic EP RFC #1129](https://github.com/mindspore-ai/hyper-parallel/issues/1129) · [Collective MoonEP RFC #1128](https://github.com/mindspore-ai/hyper-parallel/issues/1128)

## Execution contract

Build a plan from retained route counts by source rank and logical expert. Each assignment executes
once at its home expert or at a replica. Return the result to its source token and apply the original
routing weight at the model's configured point in the expert computation.
[Router load balancing](router-load-balancing.md)

```mermaid
sequenceDiagram
    participant S as Source rank
    participant P as EPLB planner
    participant X as Execution rank
    participant H as Home expert
    S->>P: Retained routes counted by source and expert
    P->>S: Per-call quotas, slots, and splits
    H->>X: Materialized expert weights for replicas
    S->>X: Token dispatch
    X-->>S: Return results for weighted combine
    X->>H: Return replica gradients in backward
    H->>H: Sum gradients before FSDP reduction
```

The registered home parameters own the optimizer state and checkpoint layout. Read their current
weights inside the expert FSDP unshard boundary. The exchange adjoint adds each replica gradient
to the matching home gradient before FSDP hooks run. Empty ranks still participate in the selected
collectives and follow the same ordering. [HSDP scheduler](../../../hyper_parallel/core/fully_shard/hsdp_scheduler.py) · [HSDP reduction state](../../../hyper_parallel/core/fully_shard/hsdp_state.py)

## Generic EP proposal

The proposal adds an optional `eplb` mapping to `qwen3moe_ep_compute_fn` under `plan_overrides`.
At the archive baseline `e1b3c06c`, the Qwen3-MoE factory exposes ordinary EP.
[Factory](../../../hyper_parallel/models/qwen3_moe/adapter/distributed/expert_parallel.py) · [EP recipe helpers](../../../hyper_parallel/distributed/expert_parallel/recipes.py) · [Dispatch and combine](../../../hyper_parallel/distributed/expert_parallel/experts.py)

| Proposed option | Default | Contract |
| --- | --- | --- |
| `eplb` | `null` | Omit the mapping or use `null` for ordinary EP. Reject unknown fields at recipe construction. |
| `eplb.enabled` | `false` | Requires EP greater than one and a supported model, dispatcher, and layout. |
| `eplb.max_replicas_per_rank` | `1` | Positive integer when enabled. Caps extra slots per layer per rank. |

- **Placement.** After logical capacity and validity filtering, gather the source-by-expert histogram.
  A deterministic greedy planner assigns spare slots to hot experts on the busiest rank and allocates
  integer quotas by source. Break ties by logical expert ID, group rank, and slot. One rank can
  build and broadcast the plan initially.
- **Slots.** With `L` home slots and a cap of `C` replica slots, use a physical ID stride `S = L + C`.
  Dispatch to `physical_id // S` and group by `physical_id % S`. Empty slots have zero group counts.
  Use logical IDs for router objectives and capacity filtering. Bypass `static_splits` for dynamic routes.
- **Replay.** An invocation-local `RoutePlan` carries physical routes, slots, and weight and gradient
  exchange metadata. Accumulation may keep several plans live. Enable activation checkpointing only
  with paired replay that reuses the original plan. Each call reads the current home weights.
  [FSDPTurbo training EPLB reference](https://gitcode.com/Ascend/FSDPTurbo/blob/759a348419f440cbc2cda008a87ef106d407f596/docs/zh/features/expert_parallel.md)
- **Profitability.** Estimate slowest-rank savings against counting, planning, weight and gradient
  exchanges, and added token traffic. The entire group uses ordinary EP when a valid plan offers
  insufficient benefit. Training failures follow the job's recovery path.

The initial proposal uses synchronous BF16 grouped SwiGLU and ordinary AllToAll on intra-node
HCCL at EP=2 or 4, followed by one expert FSDP layout with accumulation. NCCL, multi-node and fused
dispatch, graph capture, and additional parallel combinations require separate qualification.
Persistent expert migration requires a state migration and checkpoint contract. Rollout replicas
require their own actor weight publishing and layout versioning.

## Collective MoonEP

### Capacity-bounded planner

For `E` logical experts and `R` EP ranks, require `E` divisible by `R` and expert tensor parallelism
of one. Balance `N` retained assignments to `floor(N/R)` or `ceil(N/R)` per rank. With `S` tokens
per source and constant top-k `K` in dropless routing, each rank executes `S × K` assignments.
Track grouped-GEMM padding separately from these real row counts.

```mermaid
flowchart TD
    IDS["Retained logical top-k IDs"] --> COUNT["Device histogram per source"]
    COUNT --> GATHER["EP AllGather of counts"]
    GATHER --> PLAN["CPU allocation and peer splits"]
    PLAN --> ROWS["Token permutations and inverse maps"]
    PLAN --> EXPERTS["Expert lists for weight and gradient exchange"]
```

1. Match surplus and deficit ranks by moving `min(surplus, deficit)` rows at a time. Keep the partial-fill
   plan if it meets the rank targets, moves only the unavoidable surplus rows, and fits the replica cap.
2. Otherwise, try whole-deficit fills. Validate nonnegative allocations, conserved per-expert totals,
   exact rank targets, and the replica cap. Raise an error when neither candidate fits.
3. Compile variable AllToAllV splits and source and receive permutations from the allocation and source
   counts. Exchange one weight copy per `(logical expert, execution rank)`.
   [Planner](../../../hyper_parallel/distributed/expert_parallel/moonep_planner.py) · [EP context](../../../hyper_parallel/distributed/expert_parallel/moonep_context.py)

### Grouped-experts configuration

The merged PyTorch collective path targets Ascend/HCCL. Set `moonep: true` on `GroupedExperts`
or `replace_deepseek_v41_grouped_experts`. The RFC's compute-factory switch was `use_moonep`.
[Implementation PR #1644](https://github.com/mindspore-ai/hyper-parallel/pull/1644) · [Grouped-experts guide](../../../hyper_parallel/components/modules/moe/README.md) · [Model replacement](../../../hyper_parallel/models/deepseek_v41/adapter/distributed/moe_engram_expert_parallel.py)

```yaml
plan_overrides:
  - match: "model.layers.*.mlp.experts"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        megakernel: false
        moonep: true
        moonep_replica_capacity: null
```

MoonEP defaults to off. The replica cap counts distinct remote experts per execution rank and
defaults to `E/R`. Zero permits home experts only. EP=1 falls back to ordinary grouped experts.
Select at most one of MoonEP and the MegaMoE megakernel. At `e1b3c06c`, the collective member
builds its compute table from local and requested remote weights and reuses the grouped-expert
compute and combine path. Checkpoint replay deterministically rebuilds the plan from route counts,
and ordinary autograd may retain replica weights for backward.
[MoonEP grouped experts](../../../hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py) · [MegaMoE expert execution](megamoe-expert-execution.md)

### Reference exchange schedule

The RFC reference branch uses explicit backward on one EP domain for weight (W), token (T), and
gradient (G) transfers. It prepares the first token permutation while W is in flight and retires
forward replicas after their last read and stream dependencies complete.
[Reference branch](https://github.com/yaoyifanx/hyper-parallel/tree/e5aa1483533d0254306ec88418172f77c3c8cae9) · [Reference planner](https://github.com/yaoyifanx/hyper-parallel/blob/e5aa1483533d0254306ec88418172f77c3c8cae9/hyper_parallel/distributed/expert_parallel/moonep/planning.py#L120-L238)

```mermaid
sequenceDiagram
    participant X as Expert module
    participant C as EP collectives
    X->>X: Pack FSDP-unsharded home weights
    X->>C: Submit W AllToAllV
    X->>X: P1 permute routes by destination
    X->>C: Queue T dispatch after W
    C-->>X: Receive tokens
    X->>X: P2 permute rows by expert
    X->>X: Wait for W and T, then GMM1 → SwiGLU → GMM2
    X->>C: Invert P2 and return results to source
    C-->>X: Source results
    X->>X: Invert P1 and combine
```

```mermaid
sequenceDiagram
    participant X as Expert module
    participant C as EP collectives
    participant F as FSDP
    X->>C: Reverse result return with dY
    C-->>X: dY on forward execution ranks
    X->>X: Apply P2 to dY
    F->>X: Restore the forward version of home weights
    X->>C: Rematerialize W from the forward plan
    C-->>X: Replica weights
    X->>X: Compute expert gradients through dW
    X->>C: Submit G to return replica dW
    X->>X: Queue final dX GMM
    X->>C: Reverse token dispatch with dX
    C-->>X: dW contributions on owner ranks
    X->>F: Sum owner dW before FSDP reduction
```

## Acceptance and evidence

Compare ordinary EP and balanced execution with the same inputs, logical routes, expert weights, and
dtype. Check outputs, input and router gradients, owner gradients, and optimizer updates. Include
empty splits, nonconsecutive EP subgroups, deterministic replay, expert FSDP with accumulation,
and save and resume. Report
slowest-rank step P50/P95, throughput, real and padded work, moved rows, weight and gradient traffic,
and peak memory under both uniform and skewed loads.

| Route | RFC acceptance criteria |
| --- | --- |
| Generic EP proposal | At least 5% lower step P95 on stable hotspots and at most 2% higher P95 on uniform loads. Set switching-hotspot and memory limits after collecting the baseline. Check AdamW state and restore across both switch settings. |
| Collective MoonEP | Verify exact row balance and per-rank memory. Check bitwise training loss and grad norm alongside same-dtype tolerances, accounting for changes in gradient reduction order. For sequence length ≥8K and EP≥16 early in from-scratch training, look for a modest gain or limited regression. Set numerical performance limits from hardware baselines. |

The collective reference branch reported **22 CPU tests and 15 subtests** passing for planning, slot
and weight lifetime, explicit backward, and FSDP ordering. HCCL training and measured peak-memory
benefits remain hardware acceptance items in the RFC. The generic EP RFC proposes collecting its
ordinary EP baseline and hotspot replays.
[Reference lifecycle tests](https://github.com/yaoyifanx/hyper-parallel/blob/e5aa1483533d0254306ec88418172f77c3c8cae9/tests/ut/auto_models/distributed/test_moonep_lifecycle.py) · [Weight retirement tests](https://github.com/yaoyifanx/hyper-parallel/blob/e5aa1483533d0254306ec88418172f77c3c8cae9/tests/ut/distributed/expert_parallel/moonep/test_weight_retirement.py) · [Merged planner tests](../../../tests/ut/distributed/expert_parallel/test_moonep_context.py) · [Distributed family tests](../../../tests/torch/expert_parallel/test_moonep_family.py)
