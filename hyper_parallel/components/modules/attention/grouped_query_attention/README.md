# GQA

`GroupedQueryAttention` exposes one GQA family with separate context-parallel
domains. Configure CP controls on the attention-family replacement; the product
of the domain sizes must equal `accelerator.cp_size`. The family copies module
options to the attention config consumed by its CP member.

```yaml
accelerator:
  cp_size: 16

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedQueryAttention
        ulysses_cp_size: 8
        ulysses_cp_strategy: alltoall
        kv_cp_size: 2
        cp_comm_overlap: true
```

The public controls follow the CP factorization:

| Option | Default | GQA behavior |
| --- | --- | --- |
| `ulysses_cp_size` | `1` | Number of ranks exchanging sequence for heads. Must divide TP-local Q heads. KV heads are minimally replicated when needed. |
| `ulysses_cp_strategy` | `alltoall` | Currently only `alltoall` is supported. |
| `kv_cp_size` | `1` | Number of ranks in the original KV AllGather domain. |
| `kv_cp_strategy` | `allgather` | GQA currently supports only `allgather`. |
| `ring_cp_size` | `1` | Number of ranks in the Ring domain. May combine with Ulysses, but not with multi-rank KV AllGather. |
| `ring_cp_strategy` | `p2p` | Currently only `p2p` is supported. |
| `ring_cp_load_balance` | `false` | `zigzag` balances query work in the Ring domain. |
| `cp_comm_overlap` | `false` | Enables supported asynchronous Ulysses, KV AllGather and Ring communication. |
| `prune_documents` | `true` | Preserves the packed-document pruning option; it applies to TND Ring execution. |

When `U = ulysses_cp_size` does not divide the TP-local KV head count `Hkv`,
CP repeats each K/V head `U / gcd(U, Hkv)` times before sequence-to-head AllToAll.
The transmitted head count is `lcm(U, Hkv)`, preserving contiguous Q-to-KV groups
without expanding KV to every Q head. For Q=32, KV=2 and U=8, K/V each send 8
heads rather than 32. If U already divides Hkv, no replication or copy is added.

This activation-only expansion is shared by GQA and gated GQA, synchronous and
overlap execution, pure Ulysses, Ulysses+KV AllGather and Ulysses+Ring. Replica
gradients sum back into the original K/V heads. Parameters and checkpoints do
not change. Pure KV AllGather and pure Ring (`U=1`) do not replicate heads.
TP still requires both Q and KV heads to divide evenly; this does not add TP KV
replication. No extra configuration is required.

## Attention masks

Local GQA and the Ulysses/KV AllGather members accept query-key visibility masks
with shape `[Q, K]`, `[B, Q, K]` or `[B, 1, Q, K]`. Use
`attention_mask_kind="qk"` to interpret a two-dimensional mask as visibility
explicitly; it must match the query and key lengths and is expanded to
`[1, 1, Q, K]`. For local cached attention, these lengths are checked after the
cache update. Boolean visibility and additive masks retain their existing values.

The default `attention_mask_kind="auto"` preserves each member's existing
interpretation when shape alone is ambiguous:

- Local GQA treats `[B, K]` and broadcast `[1, K]` masks as padding, including
  `B == Q` and single-token decode. Other two-dimensional `[Q, K]` masks are
  recognized as visibility. Use `"qk"` or a four-dimensional mask to request
  visibility in the ambiguous cases; existing padding callers need no changes.
- Ulysses/KV AllGather CP retains its global `[S, S]` visibility priority.
  Use `attention_mask_kind="padding"` for a square `[B, S]` padding mask when
  `B == S`; this also preserves the local query validity during output restoration.

`attention_mask_kind="padding"` explicitly retains a two-dimensional mask.
The shared attention interface still treats two-dimensional masks as padding;
GQA normalizes visibility masks at its own boundary.

## Supported layouts

The CP mesh rank order is `[ring, kv, ulysses]`, with Ulysses ranks adjacent.
The original Ulysses/KV-AllGather path uses the KV axis; the Ring extension uses
the Ring axis. Only one of those two axes may have a size greater than one.

```yaml
# Pure Ulysses, CP=8
ulysses_cp_size: 8

# Pure KV AllGather, CP=8
kv_cp_size: 8

# Ulysses + KV AllGather, CP=16
ulysses_cp_size: 8
kv_cp_size: 2

# Pure Ring, CP=8
ring_cp_size: 8
ring_cp_load_balance: zigzag

# Ulysses + Ring, CP=16
ulysses_cp_size: 8
ring_cp_size: 2
ring_cp_load_balance: zigzag
```

GQA keeps the original Ulysses, KV AllGather and Ulysses + KV AllGather paths.
The Ring extension adds pure Ring and Ulysses + Ring. KV AllGather + Ring and
KV P2P are rejected; the plan does not provide other communication compositions.

For TND, pass identical global cumulative document boundaries on all ranks.
Packed Ring execution accepts document pruning and Zigzag with pure Ring or
Ulysses + Ring. Explicit masks, KV cache, training dropout, sliding-window
attention, custom attention scaling, and returning attention weights are not
supported by Ring GQA and fail fast.

The CP member reads and validates controls from the attention config after the
family applies module-level overrides. Unspecified controls use the defaults in
the table above.

See [Ring attention](../../../../distributed/context_parallel/ring_attention.py)
for the Ring kernel, task planner, document pruning and transport details.
