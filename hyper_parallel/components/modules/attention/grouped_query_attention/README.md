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
| `ulysses_cp_size` | `1` | Number of ranks exchanging sequence for heads. Must divide TP-local Q heads. KV heads are replicated minimally when needed. |
| `ulysses_cp_strategy` | `alltoall` | Currently only `alltoall` is supported. |
| `kv_cp_size` | `1` | Number of ranks in the original KV AllGather domain. |
| `kv_cp_strategy` | `allgather` | GQA currently supports only `allgather`. |
| `ring_cp_size` | `1` | Number of ranks in the Ring domain. May combine with Ulysses, but not with multi-rank KV AllGather. |
| `ring_cp_strategy` | `p2p` | Currently only `p2p` is supported. |
| `ring_cp_load_balance` | `false` | `zigzag` balances query work in the Ring domain. |
| `cp_comm_overlap` | `false` | Enables supported asynchronous Ulysses, KV AllGather and Ring communication. |
| `prune_documents` | `true` | Preserves the packed-document pruning option; it applies to TND Ring execution. |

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

## Source math and local attention

`use_fused_ops` defaults to true and selects the shared fused RoPE implementation.
Source Q/K Norm modules are retained, including their parameters, dtype and rounding.
New members use the public fused `RMSNorm`; `qk_norm_scale_kind: offset` selects
`OffsetRMSNorm`, which stores an offset and applies `1 + weight` in FP32.
CP promotion keeps the same Norm objects. Norm replacement is configured separately
through the public RMSNorm/OffsetRMSNorm families.

An explicit `attention_interface` takes precedence. Otherwise,
`_attn_implementation: eager` selects the dense reference, supporting padding,
causal and sliding-window masks but not packed documents. Other configurations
retain NPU FA; input device does not trigger an automatic backend fallback.
Ulysses/KV AllGather support packed cumulative boundaries or non-packed masks;
Ring retains its restrictions listed above.

## KV heads and Ulysses

For `K` TP-local KV heads and `U=ulysses_cp_size`, each KV head is repeated
contiguously `U/gcd(K,U)` times before Ulysses communication, giving `lcm(K,U)`
payload heads. No replication occurs when K is divisible by U. For Q32/KV2,
TP1/U4 sends KV4, so each rank receives Q8/KV1; it does not expand KV to Q32.
Backward sums gradients into the original KV heads. Parameters and checkpoints
are unchanged, and there is no new configuration switch.

Plain/gated, synchronous/overlap, Ulysses+KV AllGather and Ulysses+Ring use the
same replication rule. TP still requires KV heads divisible by TP degree; this
does not add TP KV replication. Extra KV traffic and residency should be compared
with using fewer Ulysses ranks and more KV-AllGather or Ring ranks.
