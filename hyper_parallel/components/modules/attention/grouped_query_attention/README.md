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

## Packed input balancing for KV AllGather and Ulysses

The [Qwen3 training example](../../../../../examples/training_demo/qwen3/train_packed_cp.yaml)
defaults to one packed record per microbatch, full causal attention without
dropout, TP=PP=1 and `kv_cp_size=accelerator.cp_size`. Supply equal-length full
records with explicit document offsets. Pre-shift labels within each document
and mask its last target with `-100`. An ignored target may have a real input
token. With multiple records, the adapter flattens the rows before CP and
preserves the row boundaries and logical batch size. The combined token count
must divide evenly across CP ranks.

Set the policy on the batch adapter. The example uses a smaller block for
its 1024-token smoke run. For longer contexts, a starting configuration is

```yaml
dataloader:
  get_batch:
    _target_: hyper_parallel.data.batching.TextParallelBatch
    source_type: packed_text
    attention_mode: compressed
    reset_position_ids: true
    runtime_input_adapter:
      _target_: hyper_parallel.data.batching.runtime_input.PackedAttentionRuntime
      cp_load_balance: hybrid
      block_size: 2048
```

- `none` (default) keeps the contiguous fast path. Omit the block and threshold.
- `zigzag` pairs mirrored chunks per document and evenly distributes the leading
  remainders. Omit the block and threshold.
- `greedy` assigns equal-width blocks by causal work and divides the final
  incomplete round into equal real row counts. The default block has 2048 rows.
- `hybrid` pairs documents of at least `zigzag_min_length` tokens and sends the
  unpaired rows to the same greedy pool. The default cutoff is twice the
  product of the KV degree and block size. A pair needs at least two rows per KV group.
- `adaptive` is an experimental packed causal GQA mode. It starts with the
  default hybrid threshold and may halve the block width if the heaviest
  residual document tail exceeds one worker's average causal work. It builds
  at most one additional plan. The finer plan must lower the peak pair count,
  stay within a materialized row limit and limit the increase in segment count.
  These limits do not guarantee a device memory budget or a speedup. Omit
  `zigzag_min_length` in this mode.

For mixed CP, set the same `ulysses_cp_size` on the runtime adapter and every
GQA module. For example, with `accelerator.cp_size: 8`, set `ulysses_cp_size: 2`
on both and `kv_cp_size: 4` on GQA. The planner assigns four logical query
groups, then divides each group into two adjacent physical input strips.
The Ulysses exchange restores group query order for each head shard. The Q head
count must divide evenly by U. The KV replication rule above still applies.
Packed balancing assumes
adjacent Ulysses peers in [KV, Ulysses] order and does not support Ring CP.
With pure Ulysses, each head shard already holds the full packed sequence.
Prefer `cp_load_balance: none` there to skip planning.

Each rank selects aligned rows before embedding. Hidden states, local RoPE
tables, targets and residuals retain this order through every layer. Each
layer with a KV degree above one gathers K and V and uses the batch's shared indices to assemble the
document prefixes for a single causal TND call. The same prefix may occur
more than once. Backward sums those contributions before ReduceScatter.
With deterministic NPU training, unique addresses allow direct indexed writes.
For each document with `m` query intervals on this rank, the backward pass
needs `m * (m - 1) / 2` partial interval additions. If the sum across documents
is at most 36, it sums shared rows in FP32 in a fixed order before writing
each destination once. Above this limit it uses native indexed backward.
The limit bounds the number of additions. It does not bound the width of
each interval or reduce forward KV materialization.
For a fixed mesh, the full KV gather volume is unchanged. With pure KV
AllGather and fused QKV, `cp_comm_overlap`
allows the local Q normalization and RoPE to run during the gathers.

The optional `PackedCausalAttentionCostModel` scores each pack by summing
`length * (length + 1) / 2` over its independent documents. Set
`repack_sequences: false` to keep each record intact. Within an accumulation
window, the planner groups packs of similar cost in the same DP round.
For DP=2, costs [36, 12, 29, 20] become [36, 29, 20, 12]. The sum of
round maxima falls from 65 to 56. This proxy omits communication, I/O
and kernel efficiency. With one record per DP rank, regrouping requires
multiple rounds. With more records per rank, the planner can also change
which records share a rank within one round.
The [distributed loader guide](../../../../data/distributed/README.md)
describes metadata-only planning and online exchange.

The two controls are independent.

- For CP alone, omit both `dataloader.cost_model` and `dataloader.load_balance`.
- For DP alone, keep the loader options, set `cp_load_balance: none` and
  omit `block_size` and `zigzag_min_length`. This keeps the original CP
  input order. Use the model's normal batch adapter for other attention families.

Use eager execution and a model whose other layers preserve token order.
The recipe uses the registered packed NPU backend to keep HF from building
a dense mask. Before sharding inputs, TextTrainer checks every decoder
attention layer for the same packed layout and CP mesh. Mixed attention
stacks, Ring, and unadapted modules must keep their original input order.
Call `PackedAttentionRuntime.validate_model(model, parallel_context)` when
using the batch adapter outside TextTrainer. Custom layers that mix tokens
must also be checked by the caller.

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
