# MoonEP

MoonEP balances routed tokens across expert-parallel (EP) ranks for one forward pass.
The router keeps its original expert IDs and routing probabilities. A busy expert can
run some of its rows on another rank using a temporary copy of its weights. Its parameters,
optimizer state and checkpoint entries stay on its home rank.

[MoonEP RFC #1128](https://github.com/mindspore-ai/hyper-parallel/issues/1128) · [Implementation PR #1644](https://github.com/mindspore-ai/hyper-parallel/pull/1644)

## Capacity-bounded planner

Each rank counts assignments by logical expert after the first token permutation.
An AllGather gives every rank the same integer histogram. The [planner](../../../hyper_parallel/distributed/expert_parallel/moonep_planner.py)
runs on the CPU. Only the counts move to the host. Token activations and expert weights stay on device.

```mermaid
flowchart TD
    IDs["Logical<br/>expert IDs"] --> Count["Count routes per expert"]
    Count --> Gather["AllGather across EP ranks"]
    Gather --> Plan["Balance rows<br/>across ranks"]
    Plan --> Tokens["Token splits and<br/>permutations"]
    Plan --> Weights["Replica IDs and<br/>weight splits"]
```

With `E` experts on `R` ranks, each rank owns `E/R` experts. The expert count must be divisible
by the EP degree. For `N` assignments, each rank receives `floor(N/R)` rows and the first
`N mod R` ranks receive one extra row each. These counts exclude grouped GEMM padding.

1. Match a surplus rank to a deficit rank and move the smaller of the surplus and the deficit.
   Keep this allocation if it reaches the targets with the minimum number of moved rows and
   fits the replica limit on every rank.
2. Otherwise, try filling whole deficits. Check that allocations are nonnegative, each expert
   keeps its total row count and every rank meets its target within its replica limit.
   If this fails, the planner raises `RuntimeError` before dispatch.
3. Compile the allocation and source counts into AllToAllV splits, permutations and inverse
   maps. A destination needs only one copy of a remote expert, regardless of how many rows
   it runs for that expert.

For example, two ranks own experts 0–1 and 2–3 respectively. With eight assignments and
expert counts `[6, 1, 1, 0]`, the home ranks would process seven rows and one row. Rank 1
can run three rows for expert 0 using one replica.

| Execution rank | Expert 0 | Expert 1 | Expert 2 | Expert 3 | Total rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank 0 | 3 | 1 | 0 | 0 | 4 |
| Rank 1 | 3 | 0 | 1 | 0 | 4 |

## Grouped-experts configuration

Set `moonep: true` on [GroupedExperts](../../../hyper_parallel/components/modules/moe/grouped_experts/grouped_experts_family.py)
for an EP group with more than one rank. The [grouped-experts guide](../../../hyper_parallel/components/modules/moe/README.md)
describes the collective implementation on Ascend/HCCL.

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

`moonep_replica_capacity` limits the number of distinct remote experts on each execution rank.
The default (`null`) allows `E/R` replicas. A limit of zero allows only home experts, so the
example above would fail. At EP=1 the family warns and selects local grouped experts.
MoonEP and [MegaMoE](megamoe-expert-execution.md) are mutually exclusive.

## Execution and gradients

[MoonEPGroupedExperts](../../../hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py)
uses [MoonEPContext](../../../hyper_parallel/distributed/expert_parallel/moonep_context.py)
to exchange only the requested gate/up and down matrices. It appends the replicas to the
local weight table, dispatches tokens to their execution ranks and groups received rows by
expert. After computation, it reverses both permutations and returns the results to the
source tokens. Each routing weight applies once at the point selected by the model.

The weight exchange is differentiable. Backward sends replica gradients to their home ranks,
where they add to the original parameter gradients before FSDP reduction. The copies are
ordinary tensors that autograd can retain for backward. No replica persists as a model
parameter. Checkpoint replay rebuilds the plan deterministically from the same route counts.

The [planner and autograd tests](../../../tests/ut/distributed/expert_parallel/test_moonep_context.py)
cover row conservation, capacity failures, inverse permutations and gradient accumulation.
The [distributed tests](../../../tests/torch/expert_parallel/test_moonep_family.py) exercise the
module across EP ranks.

## Reference exchange schedule

The RFC reference branch uses an explicit backward schedule. It releases forward replicas
after their last use and reconstructs them in backward. The diagrams show this reference
schedule for weights (W), tokens (T) and gradients (G). The collective implementation above
relies on autograd for tensor lifetime.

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
