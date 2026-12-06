# Compressed Sparse Attention 2 (CSA2)

`CompressedSparseAttention2` is the complete DeepSeek-V4.1 shared attention family. It owns the raw KV, low-rank query, compressed KV and Indexer projections, selection, auxiliary KL learning, sink attention and output projection. It can be built from a V4.1 configuration or replace an existing `DeepseekV41Attention` while preserving its parameters, buffers and checkpoint names.

The `2` identifies the V4.1 attention variant; it is not a fixed compression ratio.
The family covers sliding-only layers and layers with compression ratios 1 and 2.

## Construction and selection

```python
from hyper_parallel.components.modules import CompressedSparseAttention2

attention = CompressedSparseAttention2(
    config=config,  # V4.1 config with compression ratios and source-layer IDs
    layer_idx=layer_idx,
    mesh=mesh_context,  # an existing job mesh; omit for local construction
    use_fused_ops=True,
)
```

To retain loaded weights, pass `module=source_attention` instead of `config`. Parameter construction does not create process groups. When construction only receives a logical parallel context, the generic model builder applies parameter layouts and binds the existing job resources before the first forward.

| CP degree | `use_fused_ops` | Selected implementation |
| --- | --- | --- |
| 1 | false | Local reference CSA2 |
| 1 | true | Local fused CSA2 |
| >1 | false | CP reference CSA2 |
| >1 | true | CP fused CSA2 |

The boolean selects the existing Lightning Indexer V2, Sparse Flash MLA and sparse Indexer KL adapters together. Unsupported fused inputs raise errors; they do not fall back to reference operations. Indexer load balancing currently requires TP=1. This experimental branch adds fused TP by replicating complete Indexer heads and summing partial teacher mass across main-head shards. TP/SP input/output boundaries remain framework-owned. Cropped TextTrainer/FSDP checks are described below; this is not full-width acceptance.

## Model configuration

[The V4.1 model spec](../../../../models/deepseek_v41/deepseek_v41_spec.py) declares this family as the default attention replacement. A Trainer override can select fusion and communication options:

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn"
    module_type: hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.DeepseekV41Attention
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.attention.compressed_sparse_attention2.CompressedSparseAttention2
        use_fused_ops: true
        main_kv_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
```

`main_kv_comm` accepts `all_gather` (default) and document-prefix `all_to_all_v`. SWA raw KV uses the existing document-aware halo A2AV path. Index K uses the existing gather path. `indexer_load_balance` accepts `none`, `zigzag`, `greedy` and `hybrid`. Greedy/hybrid accept `indexer_balance_block_size`; hybrid also requires `indexer_zigzag_min_length`. These options preserve the current task planning, low-rank `qr` transport and owner-side KL semantics.

For a family target, remove the old `*.self_attn.forward` replacement and `tp_divide_attrs: [num_groups]` rules. The family layout and CP stage binding own these responsibilities; the former model-owned attention wrapper is no longer an importable entry.

## Hierarchical candidate selection

A candidate-producing Full layer computes token TopK and block candidates. Reindex
layers select token TopK within those shared blocks; Reuse layers retain their source
layer's selection. The model's candidate-source ID, block count and block size continue
to determine these roles. Enabling a kernel does not enable or disable the candidate policy.

With `use_fused_ops: true`, the producer calls the official `lightning_indexer`
candidate overload; consumers call `sparse_lightning_indexer`. Both return ordinary
causal token IDs to Sparse Flash MLA and Indexer KL. The adapter retains the global
compressed-bank coordinates, ascending token IDs and `-1` invalid slots. Multiple
documents use cumulative-length TND calls; a single document uses BSND.

The candidate backend requires complete Indexer heads and `indexer_load_balance: none`.
The local fused-TP extension replicates those heads; its acceptance limits below also apply to candidates. Candidate count
must be a multiple of 64 in [64, 2048], and block size a power of two in [2, 64].
Document starts in the compressed bank must be aligned to the candidate block size:
the reference uses global block IDs, whereas the kernel uses document-local blocks.
Misaligned document starts fail explicitly rather than change block membership.
When candidates prune the bank, require
`(candidate_topk_blocks - 1) * candidate_block_size + 1 >= index_topk` as well.
A partially visible last block can otherwise leave fewer valid tokens than the
causal SMLA/KL kernels infer, even after TopK sorting. This is checked before the
fused consumer; the released 2048-block, 8-token, TopK-512 setup satisfies it.
The selected `index_topk` and remaining shapes must also meet the existing fused
attention/KL contracts. See the [operator installation guide](../../../functional/README.md)
for the required source revision; older extensions do not provide candidate selection.

With `use_fused_ops: false`, the reference implementation remains available, including
its existing TP score reduction. Candidate-key gathering flattens the batch/key axes
and uses one `index_select` per query chunk. Non-contiguous banks are reshaped once;
FP32 gathered keys and per-head scores are released before the next chunk. Token ID
sorting preserves exact integer values, including IDs beyond the FP32 exact range.
Native and reference scoring can round near-tied scores differently, so identical
TopK IDs are not guaranteed at the selection boundary.

## Optional fused Compressor

```yaml
ops:
  csa2_compressor: cann
```

This experimental selection calls the official `compressor_v2` forward and backward
for non-overlapping complete groups. This is the training wrapper in
`attention/compressor`, using `Compressor`/`CompressorGrad`, not the similarly named
inference-only `CompressorV2` kernel. It supports FP16/BF16 inputs and weights and
keeps normalization and RoPE outside the operator. Ratio 1 retains its projection-only
path. The default (`native`, including `auto`) retains the existing module behavior;
this operator is not enabled by `use_fused_ops`.

Natural document plans remove incomplete trailing groups and concatenate complete
groups without mixing documents. Under CP, the fused operation needs hidden rows,
so the existing boundary exchange runs before projection. The reference path instead
exchanges projected values/gates. This can increase boundary bytes when hidden width
exceeds twice the compressed width; it does not gather the full hidden sequence.
Shared weights and checkpoint names are preserved, and boundary input gradients
return to their original owners through the same differentiable exchange.

Use an enclosing Compressor/attention FSDP unit, so both projection weights are
resident for the fused call. Do not wrap its individual projection children in
separate FSDP units: the operator consumes their weights directly. The stateless
operator cache/table are shape-cached, contain no model activations, and are not
cross-step KV state. An empty owner keeps connected zero gradients without launching
an empty native kernel. Missing extensions and unsupported calls raise explicitly.

Fusion is workload-dependent. On the tested 910B, the candidate consumer still scans
visible K tiles, and Compressor uses native workspaces and layout conversions. These
entries therefore do not imply a speedup for every prefix length or compression shape.

The full-width BF16 training shape `[B,S,H,D]=[1,4096,5120,512]`, ratio 2,
currently fails the shared pointwise `dWkv` precision gate on the tested 910B
revision, despite passing the relative-L2 limit. That hardware case is included
in the precision suite. Keep the reference default for production until this
backward discrepancy is resolved; small-shape or recomputation checks do not
replace full-width backend precision acceptance.

## Parameter construction and normalization

Direct construction currently uses the Transformers `deepseek_v4` parameter skeleton,
then installs the V4.1 Compressor/Indexer and removes V4's post-query normalization.
The forward algorithm is the CSA2 implementation in this directory. Retaining the
construction order preserves seeded initialization and checkpoint names; it does not
select the HF V4 attention algorithm.

The four CSA2 normalization sites use the public `RMSNorm` family on direct construction.
Its reference member preserves FP32 normalization, the cast before scale multiplication,
and the existing scale Parameter. The V4.1 initializer restores these scales to one after
meta materialization. Adopting a source attention preserves its existing child modules.

CSA2 `use_fused_ops` controls Indexer, attention and KL, independently of normalization.
To select fused normalization explicitly, add an RMSNorm replacement, for example:

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn.q_a_norm"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.RMSNorm
        use_fused_ops: true
```

The same rule can target `kv_norm`, `compressor.norm` or `indexer.k_norm` where present.
Changing normalization kernels needs its own numerical comparison; the refactor keeps
the reference normalization default.

## Parameter and activation sharding

The source of truth is `_sharding` in
[compressed_sparse_attention2_family.py](compressed_sparse_attention2_family.py).
These are logical model-parallel layouts, before any separately configured
FSDP/HSDP storage sharding. A `Shard(i)` below splits dimension `i` of the stored
parameter; PyTorch linear weights have shape `[out_features, in_features]`.

Notation: `P` is the TP degree, `D` the hidden size, `H`/`d` the main attention
head count/dimension, `Rq` the query low rank, `G` the output group count, `Ro`
the output low rank per group, and `I`/`di` the Indexer head count/dimension.
All parameter names below are relative to `model.layers.<layer>.self_attn`.

| Parameter | Full shape | TP layout | Local shape for TP=P |
| --- | --- | --- | --- |
| `q_a_proj.weight` | `[Rq, D]` | `Replicate` | `[Rq, D]` |
| `q_a_norm.weight` | `[Rq]` | `Replicate` | `[Rq]` |
| `q_b_proj.weight` | `[H*d, Rq]` | `Shard(0)`, complete query heads | `[(H/P)*d, Rq]` |
| `kv_proj.weight` | `[d, D]` | `Replicate` | `[d, D]` |
| `kv_norm.weight` | `[d]` | `Replicate` | `[d]` |
| `sinks` | `[H]` | `Shard(0)`, aligned with main heads | `[H/P]` |
| `o_a_proj.weight` | `[G*Ro, H*d/G]` | `Shard(0)`, complete output groups | `[(G/P)*Ro, H*d/G]` |
| `o_b_proj.weight` | `[D, G*Ro]` | `Shard(1)`, matching `o_a_proj` groups | `[D, (G/P)*Ro]` |
| `compressor.wkv.weight` | `[d, D]` | `Replicate` | `[d, D]` |
| `compressor.wgate.weight` | `[d, D]` | `Replicate` | `[d, D]` |
| `compressor.norm.weight` | `[d]` | `Replicate` | `[d]` |
| `indexer.q_b_proj.weight` | `[I*di, Rq]` | Reference: `Shard(0)`; fused: `Replicate` | Reference: `[(I/P)*di, Rq]`; fused: full shape |
| `indexer.weights_proj.weight` | `[I, D]` | Reference: `Shard(0)`; fused: `Replicate` | Reference: `[I/P, D]`; fused: full shape |
| `indexer.wk.weight` | `[di, d]` | `Replicate` | `[di, d]` |
| `indexer.k_norm.weight` | `[di]` | `Replicate` | `[di]` |

Only existing parameters receive a layout. SWA layers have no Compressor or
Indexer. Full layers own both; Reindex layers own Index Q/weights but consume
the source layer's main KV and Index K; Reuse layers own neither. `wgate` exists
only for compression ratios greater than one. Current V4.1 projections are
bias-free. No checkpoint parameter names or global tensor shapes are changed.

`H` and `G` must be divisible by `P`; reference Indexer heads `I` must also be divisible by `P`. Fused Indexer heads are replicated. In particular,
`o_a_proj` keeps each group's full input width `H*d/G`: TP selects whole groups,
then `o_b_proj` produces a partial hidden output from those local groups. It does
not split the head dimension or independently split the two output projections.
The family rejects incompatible layout overrides.

All of these attention parameters are replicated on CP and EP axes when those
axes are present. CP partitions token rows and communicates activation banks;
it does not shard these weights. EP expert-weight ownership belongs to the MoE
family. FSDP/HSDP may additionally shard the stored attention parameters according
to the job configuration; the table describes the TP-visible weights while the
module executes, not their resting storage between calls.

For hidden states `[B, S, D]`, the declared ports are:

| Boundary | TP with SP off | TP with SP on | CP |
| --- | --- | --- | --- |
| Model input to attention | `Replicate` | `Shard(1)` | `Shard(1)` |
| Inside attention | `Replicate` | `Replicate` after TP input gather | `Shard(1)` |
| Partial output from `o_b_proj` | `Partial(SUM)` | `Partial(SUM)` | `Shard(1)` |
| Output returned to model | `Replicate` after TP SUM | `Shard(1)` after TP SUM reduce-scatter | `Shard(1)` |

With TP=1 the TP transformations are absent. SP gathers only the current CP
rank's token interval; it does not gather the global sequence. The common
boundary executor owns these transformations. Independently, reference Indexer
scores and teacher head statistics need an internal TP SUM before TopK and KL
normalization. The CP/TP member binds that reduction to the existing TP group;
an output-only reduction would not provide the same selection or teacher.

Raw KV, compressed main KV and Index K each have one head shared by the query
heads within a TP rank,
while Q and sinks have local heads. `main_kv_comm` selects how CP distributes the
main activation bank and does not change any parameter placement. Indexer task
balancing still requires TP=1. The experimental fused-TP extension uses complete
student heads and the separate teacher reduction described below.

## Responsibilities and execution

- [Algorithm](compressed_sparse_attention2.py): complete local CSA2 forward, interleaved partial RoPE and per-forward shared bank state. It does not own process groups or communication scheduling.
- [CP member](cp_compressed_sparse_attention2.py): raw halo, compressed boundary/bank exchange, Indexer input/TopK dispatch and launch/wait ordering. It also binds the reference path's TP head SUM before TopK and teacher normalization; TP/SP ports use the common boundary executor.
- [Compressor](compressor.py): learned non-overlapping pooling and normalization. The CP subclass completes projected boundary rows inside the managed compressor call.
- [Indexer](indexer.py): owner/worker projections and reference/fused selection. The CP subclass schedules key exchange and selection dispatch inside the managed Indexer call, retaining FSDP/checkpoint boundaries.
- [Indexer KL](indexer_kl_loss.py): the owner-side KL objective, precomputed reference gradients and strict native dispatch.
- [Document layout](document_layout.py): immutable document boundaries, local complete-block plans, prepared indices and graph-packing representations. Communication is explicit in the CP member, not hidden in metadata preparation.
- [Family](compressed_sparse_attention2_family.py): allowlisted selection, parameter/port sharding and validation of the runtime stage protocol.

The shared RoPE helper stays in the attention algorithm. Construction passes that same helper to the Compressor and Indexer, avoiding both duplicated formulas and circular imports. No new rotary file or public rotary API is introduced.

```mermaid
flowchart TD
    A[Config or source attention] --> B[Family selection]
    B --> C[Owned layouts and one-time resource binding]
    C --> D[Prepare local inputs]
    D --> E[Raw KV projection and halo launch]
    E --> F[qr and local compression]
    F --> G[Full/Reindex selection preparation]
    G --> H[Index K launch, delayed main KV launch, main Q projection]
    H --> I[Worker selection and TopK return; owner Index Q]
    I --> J[Consume ready shared banks]
    J --> K[Owner teacher and KL]
    K --> L[Sparse sink attention and output projection]
    L --> M[Restore TP output ownership]
```

The CP callback submits main KV after Index K and records the real pending handle before preparing main Q. Consumer `wait()` only waits; it never triggers a deferred submission. The algorithm retains the established launch/wait order; stage declarations do not automatically schedule asynchronous work. Full publishes compressed KV and Index K; Reindex consumes shared banks and publishes new TopK; Reuse consumes the corresponding source entries. Raw SWA KV remains per-layer. Natural document compression never groups tokens from different documents.

Shared banks belong to one model forward and are passed explicitly as `SharedCompressedAttentionState`. The state publication methods reject replay writes at their shared interface. Validation records only actual publications. Pending work belongs to one communication call. Neither is stored as a reusable module activation cache. Checkpoint replay suppresses repeated state publication and pins discrete selection; worker Q is not retained solely for replay.

## Migration

The previous shared-attention entry module and model-owned CP wrapper have been removed.
Import the family from `hyper_parallel.components.modules.CompressedSparseAttention2`;
internal algorithms and document layouts are imported from their owning files in this directory.
`SharedCompressedAttentionState` is defined beside the attention algorithm; `CSA2IndexerOutput`
is defined beside the Indexer. CP pending handles remain private to the CP member.
Execution uses class-defined stages rather than assigning a CP wrapper to `forward`.
Old checked-in codegen output is removed with the obsolete wrapper; generate a fresh
bundle from the current training YAML instead of importing the old artifact.

The native operator adapters, teacher formula, Q chunk size and candidate-pool restrictions retain their existing behavior. CP row addresses are derived from the CP rank and local sequence length; RoPE position IDs may reset within a document and are not used as communication addresses. Packed local/global bounds are still validated. The original refactor did not add fused TP, paged Index K or new communication scheduling policies. The local experimental TP extension is described below.

## Experimental fused TP contract

The existing native Indexer performs the complete head reduction and TopK in
one call. Selecting TopK independently from head shards would change the
algorithm. Fused TP therefore keeps all Indexer heads, projection parameters,
Index K and selections replicated across TP ranks. Main Q/output projections
and sinks retain their declared head/group sharding.

Each rank computes unnormalized teacher mass from its own main heads. An FP32
TP SUM is applied before normalizing across selected keys. The student uses
complete Indexer heads and must not apply a second score SUM. Replicated native
KL gradients are divided by TP for a single logical, loss-parallel objective.
When loss parallelism is disabled, source-layout FSDP already averages the TP
loss replicas, so this additional division is not applied. The local validation
covers the loss-parallel contract in an attention chain and the non-loss-parallel
contract in a cropped TextTrainer with FSDP. This does not validate every TP/FSDP
combination or full-width long-running training.

This extension currently uses the forward-computed selected-key teacher. It
does not adapt the separate backward-teacher implementation or enable Indexer
load balancing together with TP. Native shape/device validation stays active;
there is no silent reference fallback. Additional cost includes replicated
Indexer computation and an FP32 `[B, local_Q, TopK]` teacher collective per
active KL consumer. Main KV gradient contributions must still be summed across
main-head shards.

## Experimental original-teacher backward scheduling

Three independent constructor arguments are available in this experimental implementation:

- `indexer_kl_backward=False` preserves forward KLGrad. With `True`, the fused path caches the original selected-main-plus-sink teacher target and executes KLGrad once in true backward. The teacher formula and native student gradient calculation are unchanged. Teacher preparation is excluded from checkpoint replay in both variants.
- `overlap_main_kv_backward=False` preserves the existing bank backward. With `True`, `indexer_kl_backward=True`, CP > 1 and `main_kv_comm="all_to_all_v"` are required. The shared main-bank gradient is submitted after every Full/Reindex/Reuse consumer has contributed. Source KLGrad and main-Q backward may run before the compressor consumes the owner gradient. Quantized main banks are not supported by this option.
- `overlap_index_k_backward=False` preserves the existing Index K all-gather backward. With `True`, `indexer_kl_backward=True` and CP > 1 are required. All shared Index K gradient contributions reach one launch node; SUM reduce-scatter is submitted there, and its result is consumed immediately before the source Index K projection backward. The baseline reduction dtype and rank order are retained. This option supports floating Index K banks, including unequal owner lengths and empty owners; it does not introduce Index K all-to-all-v or quantized-bank support.

All three options default to `False`. The schedules support complete first-order eager training backward. They are not general primitives for partial `autograd.grad`, higher-order gradients, static graphs or pipeline scheduling. Per-invocation state owns communication storage until wait; checkpoint early-stop drains a pending forward receipt. Actual overlap depends on graph readiness, peer readiness and resource contention. Enabling either overlap option does not guarantee lower step time.

With `indexer_kl_backward=True`, native selection also returns FP32 selected logits. IDs and logits use the same sort permutation, document offsets, invalid-slot mask and owner restoration. The original teacher and a masked `log_softmax` of these logits produce the detached KL metric in forward. There is no student-probability underflow check or recovery GEMM on this path. Gradient computation still uses the native KLGrad inputs; the detached metric contributes no second gradient. Selection scores and scalar preparation are reused by checkpoint exclusion rather than recalculated during replay.

Without load balancing, selected-score logging introduces no communication. With balancing, the existing TopK return packs int32 IDs and the bit representations of FP32 logits into one int32 row exchange. Local tasks use the existing bypass. The additional full-owner score payload is `batch * local_queries * topk * 4` bytes before the remote fraction is applied. These scores may also remain in the checkpoint selection cache; eliminating detached recovery inputs does not imply zero additional activation residency.

The backward-only forward scalar remains a zero **gradient carrier**, not a measured KL loss. The Trainer reads `indexer_kl_loss` after each microstep, accumulates it in forward registration order and reduces it with token weights over DP/CP. It does not sum identical TP replicas or apply the task-loss backward seed to the metric. Standalone callers can use `aux_loss_scale_context()` and `take_aux_loss_metrics()` from `hyper_parallel.components.losses.aux_loss`. Standalone functional callers without selected logits retain the prior bounded probability-recovery logger; the model-selected-score path does not use it.

The logit-derived scalar is mathematically the same KL, but is not promised to be bitwise identical to taking the logarithm of the probability returned by a different native kernel. Validate its numerical error independently against a high-precision reference. Outputs, TopK IDs and training gradients retain separate strict comparisons. These options neither cache/offload the dense global Index K gradient nor extend KL computation to Reuse layers.

The validated scope includes CP2/CP8 attention chains and a six-layer TP2 × CP2 TextTrainer with FSDP, MoE, mHC, GAS2 and full checkpointing, with sequence parallelism both disabled and enabled. Training tensors matched the reference bitwise; the independently computed logit-derived KL metric has separate floating-point tolerance. The five-token padding-tail case also passes three Trainer steps after the valid-token mask is transported to the router: outputs of backward and updated parameters match exactly between forward KLGrad and the delayed/overlapped variant. This is a cropped text-training check, not full-width VLM or multi-node acceptance. The overlap options remain disabled by default; small-bank device overlap is not evidence of a speedup at large CP.

### Padding validity and router auxiliary loss

Packed text and Omni collators emit `token_valid_mask`, a bool tensor with the same shape as `input_ids`. Real input tokens remain valid even when their CE labels are `-100`; only padding is false. Explicit masks from pre-padded datasets are preserved, including internal padding. Pre-padded external datasets must provide this mask: token IDs and CE labels cannot identify padding reliably.

CP slices this field with the token rows; TP broadcasts its presence and bool payload. A routed MoE boundary aligns the optional router mask and document IDs to its actual token placement, including TP sequence shards. `DeepseekV41Runtime` maps it to the existing `router_token_mask` input. Other models do not receive this internal field automatically. Without a mask, the existing all-inputs-valid behavior is retained.

Ignoring padding in CE alone does not suppress the MoE router auxiliary loss. In the reproduced zero-padding case, unmasked router gradients propagated through repeated zero-activation normalizations with `rms_norm_eps=1e-20` and overflowed. Transporting the true mask fixes this source of gradients without changing eps, disabling the router objective or masking non-finite values. Indexer KL valid-query normalization remains a separate contract; this fix does not claim to change every auxiliary loss's padding semantics.
