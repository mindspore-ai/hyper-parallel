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
| `kv_cp_size` | `1` | Number of ranks exchanging K/V within the sequence domain. |
| `kv_cp_strategy` | `allgather` | `allgather`, `window_a2av` or `window_p2p`. |
| `ring_cp_size` | `1` | Number of ranks in the Ring domain. May combine with Ulysses, but not with multi-rank KV AllGather. |
| `ring_cp_strategy` | `p2p` | Currently only `p2p` is supported. |
| `ring_cp_load_balance` | `false` | `zigzag` balances query work in the Ring domain. |
| `cp_comm_overlap` | `false` | Enables overlap on supported Ulysses, KV, neighbor and Ring paths. |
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

## Neighbor sliding windows

For GQA and gated GQA, select only causal sliding layers with a positive model
`sliding_window`, zero dropout and no KV cache. For example, the replacement
options for one such layer at CP8 are

```yaml
ulysses_cp_size: 1
ring_cp_size: 1
kv_cp_size: 8
kv_cp_strategy: window_a2av
cp_comm_overlap: true
```

`window_p2p` uses the same rows and gradient ownership as `window_a2av`.
The width W includes the current token. Each rank keeps local Q and output.
It receives at most W−1 K/V rows per batch row from its immediate predecessor.
Other peers have zero splits, including the local rank. A document reset at
a shard boundary removes that edge. If any document needs an earlier rank,
all ranks reject the plan before exchange. Select a same-window full KV path
for those batches. P2P requires eager execution.

For `window_a2av`, set `config.swa_a2av_native = True` on every CP rank to
use `torch.distributed.all_to_all_single(async_op=True)` in eager mode. This
uses the same neighbor splits and reverses them for gradients. Only the wait
mechanism changes. The default and compiled paths use functional collectives.
All ranks must agree on this choice, even workers with zero rows in both
directions. With `cp_comm_overlap=True` the forward exchange starts after K/V
are ready, before Q projection (or Q normalization and RoPE for fused QKV).
Backward has no explicit schedule to overlap remote gradients with Q backward.

On Ascend, `config.swa_align_kv = True` enables an optional local alignment
experiment. It applies to a single full query segment with B=1, both the
local length and W divisible by 128, and all W−1 history rows present.
One zero row is prepended to K/V outside the right-aligned causal window.
The communication splits stay unchanged. The default is off.

Provide the same global document ends to every rank. For packed batches, pass
`cu_seq_lens_q` and `cu_seq_lens_k` with a leading zero, including every physical
row end. Optional `window_valid_ranges=((2, 30), (0, 32))` describes two rows
of width 32 with contiguous valid intervals [2, 30) and [0, 32). With no
packed lengths, a global Boolean `[B, S]` padding mask also works (True means
valid). Interior holes, pairwise masks and additive biases are unsupported.
The attention output is restored to the physical layout before the output
projection. Exclude padding positions from the loss even if the layer has a bias.

See the [shared planner](../../../../distributed/context_parallel/window_attention.py).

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
The Ring extension adds pure Ring and Ulysses + Ring. Neighbor exchange
uses only the KV domain. KV AllGather and Ring cannot both span multiple ranks.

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
