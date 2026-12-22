# MLA Context Parallelism

Context parallelism (CP) for multi-head latent attention (MLA) keeps each rank's input and output token shard local while
redistributing attention by heads, query ranges, or both. Exchange expanded K/V or exchange the shared KV latent and
expand it after receipt. Both paths run the same fused attention (FA) on expanded Q, K, and V.
[Design RFC #1382](https://github.com/mindspore-ai/hyper-parallel/issues/1382),
[original experiments #951](https://github.com/mindspore-ai/hyper-parallel/issues/951),
[GitCode #426](https://gitcode.com/mindspore/hyper-parallel/issues/426),
[implementation PR #1134](https://github.com/mindspore-ai/hyper-parallel/pull/1134).

## Configuration

Use the `MultiLatentAttention` module family via `replace.kind: module`. The family selects local execution at CP1 and
the CP member above CP1. This fragment configures two query groups of two ranks at TP1.
[Family guide](../../../hyper_parallel/components/modules/attention/multi_latent_attention/README.md),
[training recipe](../../../hyper_parallel/models/deepseek_v3/recipes/mla_ulysses.yaml).

```yaml
accelerator:
  tp_size: 1
  cp_size: 4
  sequence_parallel: false

plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.MultiLatentAttention
        strategy: latent_kv_head
        ulysses_degree: 2
        overlap: true
        kv_exchange: all_gather
```

Let `P` be CP degree, `U` be the Ulysses group size, and `A=P/U` be the number of query groups.

| Option | Default | Contract |
| --- | --- | --- |
| `strategy` | `expanded_ulysses` | Expand Q/K/V before exchange. `latent_kv_head` keeps Q expanded and exchanges the KV latent. |
| `ulysses_degree` | `null` (`U=P`) | `U=P` selects pure Ulysses, `U=1` selects pure KV AllGather, and `1<U<P` selects a hybrid. `U` must divide `P`, and `TP × U` must divide the head count. |
| `overlap` | `false` | Enables the forward and backward overlap schedules supported by the topology. |
| `kv_exchange` | `all_gather` | `all_to_all_v` sends KV slices based on causal query dependencies and requires `A>1`. |

Pure Ulysses supports TP and TP sequence parallelism. Pure KV AllGather and the hybrid require TP1. CP takes an
equal-length contiguous `[B,L,D]` input shard in common batch order and returns the same shard layout. Use zero
dropout, standard linear up projections, local RoPE positions, and training with caching and implicit sliding windows
disabled. Ascend NPU provides the fused kernels for BF16 and FP16. CPU math serves as a reference.

## Attention and communication

The diagrams show logical shapes at TP1. Let `S` be global sequence length, `L=S/P` the local length, `H` the number
of heads, `Dqk` and `Dv` the Q/K and V head widths, and `Dr` the rotary width. Each rank computes `Qc=U×L` queries
on `Hc=H/U` heads, using the `T` KV tokens required by its query group.

### Shared MLA computation

`project_latent_inputs()` exposes normalized Q and KV latents and the shared rotary key from the fused down projection.
Apply rotary position embedding (RoPE) to Q's rotary part per head and to the shared key once before replicating it.
The shared FA preserves the source module's attention scale, including YaRN scaling if configured. The fused down
projection supports reversible checkpoint weight conversion.
[MLA computation and conversion](../../../hyper_parallel/components/modules/attention/multi_latent_attention/multi_latent_attention.py).

```mermaid
flowchart TD
    X["Input X<br/>[B,S,D]"] --> DOWN["Fused down projection"]
    DOWN --> CQ["Q latent + RMSNorm<br/>C_Q"]
    DOWN --> CKV["KV latent + RMSNorm<br/>C_KV"]
    DOWN --> KR["Shared rotary key + RoPE<br/>K_R"]
    CQ --> QU["Q up projection and RoPE<br/>Q: [B,S,H,Dqk]"]
    CKV --> KVU["KV up projection"]
    KVU --> KN["K content"]
    KVU --> V["V: [B,S,H,Dv]"]
    KN --> K["Concatenate K content and shared K_R<br/>K: [B,S,H,Dqk]"]
    KR --> K
    QU --> FA["Fused attention<br/>[B,S,H,Dv]"]
    K --> FA
    V --> FA
    FA --> OUT["Merge heads and output projection<br/>[B,S,D]"]
```

### Expanded KV

Expand Q/K/V for local tokens. U-group sequence-to-head AllToAll (A2A) selects this rank's heads for its query
range. The default synchronous path packs Q/K/V together at their native widths. At `A>1`, exchange matching head
shards of KV with the other query groups, then select the key interval. At `U=1`, Q and O stay local. For example,
CP4/U2 has CP-local U groups `{0,1}` and `{2,3}`, and its expanded KV exchange uses A groups `{0,2}` and `{1,3}`.

```mermaid
flowchart TD
    E0["Local input<br/>[B,L,D]"]
    E1["Project Q, K, and V with RoPE"]
    E2["U-group sequence-to-head A2A"]
    EQ["Local query range and heads<br/>Q: [B,Qc,Hc,Dqk]"]
    EK["Exchange KV across matching head owners<br/>Keep required T tokens"]
    EF["Fused attention<br/>O: [B,Qc,Hc,Dv]"]
    EO["U-group head-to-sequence A2A<br/>[B,L,H,Dv]"]
    EY["Output projection<br/>[B,L,D]"]
    E0 --> E1 --> E2
    E2 --> EQ --> EF
    E2 --> EK --> EF
    EF --> EO --> EY
```

### Latent KV

Concatenate the normalized KV latent `C_KV` with the rotated shared key `K_R`. By default, gather this payload
across the full CP group. Crop to the query group's key interval before expanding only the receiving rank's heads.
Pure Ulysses needs every token's KV latent because each rank has the full query sequence. The managed KV up
projection selects contiguous head rows within its original forward, preserving Parameter objects and letting FSDP
pre-hooks materialize the weights. Autograd scatters gradients into those rows before existing parameter-gradient sync.
[CP runtime and projections](../../../hyper_parallel/components/modules/attention/multi_latent_attention/cp_multi_latent_attention.py).

```mermaid
flowchart TD
    L0["Local input<br/>[B,L,D]"]
    L1["Down projection and normalization"]
    LQ["Q up projection and RoPE"]
    LQA["U-group Q A2A<br/>[B,Qc,Hc,Dqk]"]
    LP["Pack C_KV and rotated K_R<br/>[B,L,Rkv + Dr]"]
    LAG["Full CP group AllGather"]
    LC["Select required T tokens before projection"]
    LU["Expand this rank's KV heads<br/>K: [B,T,Hc,Dqk]<br/>V: [B,T,Hc,Dv]"]
    LF["Fused attention<br/>[B,Qc,Hc,Dv]"]
    LO["U-group inverse O A2A<br/>[B,L,H,Dv]"]
    LY["Output projection<br/>[B,L,D]"]
    L0 --> L1
    L1 --> LQ --> LQA --> LF
    L1 --> LP --> LAG --> LC --> LU --> LF
    LF --> LO --> LY
```

## Causal and selective KV exchange

For contiguous queries `[q_begin,q_end)`, the required causal KV runs from the start of the first intersecting
document through the exclusive `q_end`. Under AllGather, a contiguous view selects this interval without concatenating
per-document slices. FA receives separate cumulative query and key lengths for right-aligned causality. For document
ends `(5,18,32)` and queries `[16,24)`, the needed document prefixes are `[5,18)` and `[18,24)`, giving cumulative
Q lengths `(2,8)` and KV lengths `(13,19)`.

Regular inputs support B>1 with batch-major lengths. Packed inputs use B1 and global cumulative document ends in
`actual_seq_len`. KV AllGather and hybrid CP require causal attention with the implicit mask. The NPU TND path uses a
fixed compressed `2048×2048` causal template. Pure Ulysses also supports noncausal attention. On unpacked input,
it accepts a caller-supplied global boolean mask where `True` permits attention.

Selective AllToAllV sends the intersection of each source token interval and each destination's needed KV interval.
Expanded routing runs inside each A group with width `Hc × (Dqk+Dv)`. Latent routing uses the full CP group with
width `Rkv+Dr`, where `Rkv` is the KV latent rank. Cache host route metadata, receive in source-rank order, and
restore batch-major order for B>1. Zero-length peers still participate, and the group skips exchange only when all
dependencies are local. Query ownership stays fixed, so the last query group of one long causal document has the
most attention work. [Routing and mask design](https://github.com/mindspore-ai/hyper-parallel/issues/1382).

## Overlap and gradient semantics

| Path | Forward overlap |
| --- | --- |
| Expanded | Start KV exchange before Q projection and RoPE. In the hybrid, the A-group exchange depends on the U-group KV result. Pure Ulysses can submit V and K separately so V transfer overlaps key assembly. |
| Latent | Start shared payload exchange before Q projection and RoPE. Wait for the latent payload, submit Q A2A, then crop and expand KV while Q is in flight. |

Wait for input collectives before FA and for the inverse output exchange before the output projection. A2A backward
inverts the layout exchange. Both KV transports sum contributions to the original source shards. AllGather's adjoint
is SUM ReduceScatter, and AllToAllV reverses the exchange and sums gradients for slices sent more than once.
CP introduces no averaging of these gradients.

In the current module family, pure Ulysses at TP1 supports paired input and output backward schedules. In hybrid
TP1, input backward uses native collective adjoints and output backward can overlap the dO exchange with output
projection weight gradients.
[Backward implementation](../../../hyper_parallel/components/modules/attention/multi_latent_attention/cp_mla_backward_overlap.py),
[original forward timelines](https://github.com/mindspore-ai/hyper-parallel/issues/1382).

## Communication cost

At TP1, with `m=B×L×element_bytes`, count logical forward bytes sent per rank to peers for `P>1`. The estimates
assume AllGather and exclude self copies, receive traffic, and protocol overhead.

```text
Expanded KV = m × H × (Dqk + Dv) × (P − 1) / U
Latent KV   = m × (Rkv + Dr) × (P − 1)
KV ratio    = U × (Rkv + Dr) / (H × (Dqk + Dv))
```

For CP8/U8 with B1, BF16, local 8K, H128, QK192/V128, and a 576-wide shared payload, the estimated KV traffic
drops from 560 to 63 MiB per rank. Q and O exchanges add 560 MiB in both cases, so total logical sends drop from
1120 to 623 MiB. This advantage depends on `U`. Hybrid latent CP can repeat KV projection across query groups.
For a single long document, cropping gives about `(A+1)/2` times the average work of projecting local KV alone.
