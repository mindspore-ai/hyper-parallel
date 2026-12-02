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
projection weight gradients. The historical timings below measure the forward schedules with ordinary backward.
[Backward implementation](../../../hyper_parallel/components/modules/attention/multi_latent_attention/cp_mla_backward_overlap.py),
[original forward timelines](https://github.com/mindspore-ai/hyper-parallel/issues/1382).

## Communication cost

At TP1, with `m=B×L×element_bytes`, count logical forward bytes sent per rank to peers for `P>1`. The following
uses default AllGather, excluding self copies, receive traffic, and protocol overhead.

```text
Expanded KV = m × H × (Dqk + Dv) × (P − 1) / U
Latent KV   = m × (Rkv + Dr) × (P − 1)
KV ratio    = U × (Rkv + Dr) / (H × (Dqk + Dv))
```

For CP8/U8 with B1, BF16, local 8K, H128, QK192/V128, and a 576-wide shared payload, the estimated KV traffic
drops from 560 to 63 MiB per rank. Q and O exchanges add 560 MiB in both cases, so total logical sends drop from
1120 to 623 MiB. This advantage depends on `U`. Hybrid latent CP can repeat KV projection across query groups.
For a single long document, cropping gives about `(A+1)/2` times the average work of projecting local KV alone.

## Validation

The results come from the RFC's validation rounds for PR #1134. The test entry points are pinned to the merge at
[`1e9e7cb9`](https://github.com/mindspore-ai/hyper-parallel/commit/1e9e7cb9a88e120ae7f0673bcb1d73b701bfba3d),
where the same four options were configured through `MLAAttention` and `mla_cp_wrapper`.
[Pinned recipe](https://github.com/mindspore-ai/hyper-parallel/blob/1e9e7cb9a88e120ae7f0673bcb1d73b701bfba3d/hyper_parallel/models/deepseek_v3/recipes/mla_ulysses.yaml).

### Single-layer performance

The runs used Ascend 910B3, CANN 9.1.0-beta.3, PyTorch and torch_npu 2.10, and a full-width MLA layer with fixed
random activations, B1, BF16, D7168, H128, Q rank 1536, KV rank 512, and QK192/V128. Timings cover MLA forward
and backward, excluding optimizer, other layers, and extra parameter-gradient sync. Use three warmups and seven
samples per case, then repeat in reverse case order. For each sample take the slowest rank, compute each round's
median, and average the two medians. [Measurement record](https://github.com/mindspore-ai/hyper-parallel/issues/1382).

| Topology and document layout | Local / global tokens | Expanded AG → selective (ms) | Latent AG → selective (ms) |
| --- | --- | --- | --- |
| CP4/U2, packed within query groups | 8K / 32K | 336.49 → 228.43 | 190.60 → 190.41 |
| CP4/U2, one long document | 8K / 32K | 795.47 → 778.31 | 674.09 → 674.81 |
| CP8/U4, packed across query groups | 4K / 32K | 170.15 → 128.93 | 104.29 → 104.98 |
| CP8/U4, one long document | 4K / 32K | 362.34 → 347.62 | 307.84 → 307.20 |
| CP8/U4, packed across query groups | 8K / 64K | 460.43 → 377.64 | 336.37 → 334.78 |
| CP8/U4, one long document | 8K / 64K | 1327.41 → 1308.69 | 1215.49 → 1222.45 |

Both transports used forward overlap in the table. CP4 aligned documents each have length `L`. CP8 packed
document ends were `(S/8, 13S/32, 3S/4, S)`, spanning the query-group boundary. Selective routing reduced expanded
time by 32.1% on the aligned CP4 case and 18.0% on CP8 packed at 64K. Latent timings changed by less than 1% across
these comparisons. In an isolated CP4 synchronous latent AG run at local 8K, moving the crop before KV projection
reduced time from 207.98 to 195.02 ms and peak layer allocation from about 6403 to 6003 MiB.

An equal-volume, eight-rank collective test with identical output and BF16 inputs of shape `[8192,576]` sent
63 MiB per rank. AllGather took 0.926 ms, prepacked AllToAllV took 1.144 ms, and AllToAllV with per-iteration packing
took 1.194 ms. The routing gain depends on saving enough traffic to offset transport and packing cost.
[Collective measurements and synchronous comparisons](https://github.com/mindspore-ai/hyper-parallel/issues/1382).

### Numerical parity and short training

The short-sequence regression used the same Ascend software stack with Transformers 5.5.4. Seven CPU tests,
four fused RoPE cases, and eight fused FA cases passed. The table reports the maximum BF16 parameter-gradient
relative L2 in each matrix, with a 2.5% acceptance threshold.

| Configuration | Cases | Maximum relative L2 |
| --- | --- | --- |
| CP8, both representations, pure and hybrid topologies | 20 | 0.4880% |
| TP2×CP4, including nonconsecutive rank subgroups | 8 | 0.4329% |
| DP2×TP2×CP2 + FSDP, sequence parallelism on/off and two accumulated microbatches | 4 | 0.6187% |

The cases cover regular B2 and packed B1, collective choices, overlap on/off, managed parameters, and recompute
within their supported topologies.
[CPU tests](https://github.com/mindspore-ai/hyper-parallel/blob/1e9e7cb9a88e120ae7f0673bcb1d73b701bfba3d/tests/ut/distributed/context_parallel/test_mla_context_parallel.py),
[NPU test launcher](https://github.com/mindspore-ai/hyper-parallel/blob/1e9e7cb9a88e120ae7f0673bcb1d73b701bfba3d/tests/torch/context_parallel/test_mla_cp.py),
[NPU test worker](https://github.com/mindspore-ai/hyper-parallel/blob/1e9e7cb9a88e120ae7f0673bcb1d73b701bfba3d/tests/torch/context_parallel/_test_mla_cp.py).

A separate two-layer model used fixed initialization, hidden width 64, eight heads, Q and KV ranks 32, and
QK192/V128 with a vocabulary of 129280. CP8/FSDP8 used B2, global length 256, recorded token IDs, next-token
cross-entropy, two accumulated
microbatches per step, and 10 AdamW steps for each of eight configurations (expanded/latent × U1/U4 × AG/AllToAllV
with overlap). The single-device reference used the same weights and full sequences. Across 80 step records the
maximum loss absolute error was `8.01e-5`, parameter-gradient relative L2 was `0.00477`, and updated-parameter
relative L2 was `0.000316`. The maximum logits absolute error was `0.0078125`.

The 64K runs had finite gradients. Same-length single-device parity at 64K, longer training stability, and packed
integration through the full Trainer remain open acceptance items.
[Training matrix and remaining acceptance](https://github.com/mindspore-ai/hyper-parallel/issues/1382).
