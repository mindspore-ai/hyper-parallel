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

The boolean selects the existing Lightning Indexer V2, Sparse Flash MLA and sparse Indexer KL adapters together. Unsupported fused inputs raise errors; they do not fall back to reference operations. Indexer load balancing requires TP=1. Both reference and fused TP use the family's declared projection layouts and framework-owned TP/SP input/output boundaries.

## Selected-key teacher

The CSA2 path with `use_fused_ops: true` uses the `compressed_sparse_teacher` operator
for ordinary causal Indexer selections on Full and Reindex layers. Its default
`auto` policy keeps the bounded FP32 Torch implementation. To request CANN, add
the following top-level entry to the training YAML.

```yaml
ops:
  compressed_sparse_teacher: cann
```

This setting controls the detached local teacher only. It leaves student KLGrad
in forward and preserves the existing checkpoint policy. See the
[operator requirements](../../../functional/README.md#deepseek-v41-fused-operators).
An explicit CANN selection requires BF16 main Q/K, head dimension 512, 512 slots
after padding and both L1Norm entries. Unsupported inputs or missing kernels raise.

1. Compute a dedicated log-sum-exp over selected compressed main keys and each
   head's sink. The main attention normalizer also includes the raw sliding window,
   which would change the relative contribution of each head.
2. Run L1Norm for the same selections and restore the local head sum. Mask invalid
   slots and empty rows. Sum FP32 mass across TP before normalizing each row.
3. Pass this target to the existing KL adapter with the original compression ratio
   and residual. Packed documents share one TP SUM per nonempty KL call.

The packed path uses one TND LSE pass and one TND L1Norm pass across active documents.
When a physical K prefix is shorter than its Q span, A2 can skip leading LSE rows.
For LSE only, translate the explicit document-local routes to compact bank offsets
and pad once if total K is shorter than total Q. This avoids copying a long CP
prefix to pad short documents. L1Norm retains the original document boundaries.
The unused BF16 attention output occupies 512 MiB for 8192 packed queries, 64 local
heads and D=512. Single-document BSND bounds this output with 2048-query blocks.

## Model configuration

[The V4.1 model spec](../../../../models/deepseek_v41/deepseek_v41_spec.py) declares this family as the default attention replacement. A Trainer override can select fusion and communication options:

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      source_type: hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.DeepseekV41Attention
      implementation:
        _target_: hyper_parallel.components.modules.attention.compressed_sparse_attention2.CompressedSparseAttention2
        use_fused_ops: true
        main_kv_comm: all_to_all_v
        index_k_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
```

`main_kv_comm` and `index_k_comm` independently accept `all_gather` (default) and
document-prefix `all_to_all_v`. SWA raw KV uses the document-aware halo A2AV path.
Index K dispatch covers both worker selection and original-owner KL demand;
only the latter contributes gradients. Balanced selection retains a restricted
reverse route with FP32 owner accumulation for half-precision gradients. Without
balancing, Index K uses public differentiable A2AV and ordinary packing autograd
in the input dtype, as does floating-point main KV. Full/Reindex consumers must use matching
dispatch settings. Prefix dispatch rejects candidate pools and quantized Index K
caches; the existing quantized AG transport is retained.

Ordinary TND selection packs disjoint or repeated prefixes with one indexed
read using cached row addresses. Consecutive prefixes still use a view. The
packed result retains duplicate key rows. Selection and CP sends each cache
up to 32 row-index vectors within separate 64 MiB budgets per process. Each
layer or replay reads the current bank. SMLA and KL keep their existing differentiable
packing independently of this selection-only optimization.

`indexer_load_balance` accepts `none`, `zigzag`, `greedy` and `hybrid`.
Greedy/hybrid accept `indexer_balance_block_size`; hybrid also requires
`indexer_zigzag_min_length`. These options preserve low-rank `qr` transport and
owner-side KL semantics. See the [CP guide](../../../../../docs/guide/deepseek_v41_indexer_cp.md)
for complete configuration and optional immutable host batch plans. Trainer
prefetch is not part of this interface.

For a family target, remove the old `*.self_attn.forward` replacement and `tp_divide_attrs: [num_groups]` rules. The family layout and CP stage binding own these responsibilities; the former model-owned attention wrapper is no longer an importable entry.

## Packed micro-batches and context parallelism

The standard text and Omni data pipelines support logical `micro_batch_size > 1`
with `DeepseekV41Runtime`. The runtime requests the common packed-batch conversion;
no additional YAML switch is needed. On each data source, token fields are flattened
before CP slicing, then the CP-local batch is broadcast within its TP group.

For example, `[2, 4096]` becomes `[1, 8192]` before CP2 and `[1, 4096]` on each CP
rank. The logical micro-batch remains two samples. Global document boundaries,
explicit positions and per-row target alignment are preserved. Original row ends
remain document boundaries, and existing padding is retained. Logical sample
counts remain available to Trainer metrics and checkpoint continuation.

For VLM inputs, image coordinates `(batch_index, token_start)` become
`(0, batch_index * row_length + token_start)` before encoder planning. Image payload
order stays unchanged, and Encoder DP/CP routes features using those global token
coordinates. The conversion preserves the existing attention TP/fusion constraints.
Model callers bypassing the data pipeline must provide the same flattened inputs
and global packed metadata themselves.

## Quantized Linear modules

CSA2 Linear quantization is disabled by default. Select `linear_format: mxfp8`
or `linear_format: hif8` and explicitly list a non-empty `quantized_linears`
collection of relative Linear module paths. No targets are selected automatically.
The format controls both weights and activations in the native quantized
Linear implementation. It is independent of `use_fused_ops` and supports both
local and CP members through the same quantized construction entry.

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.CompressedSparseAttention2
        use_fused_ops: true
        linear_format: mxfp8
        quantized_linears:
          - q_a_proj
          - q_b_proj
          - o_b_proj
```

Set `linear_format: hif8` to select native HiF8. CSA2 does not use a named
`low_precision_dtype_scheme` for Linear replacement and does not accept
`weight_format`, `act_format`, `is_fake_quantize`, or `block_size` as CSA2
implementation arguments. Unknown formats raise errors. Mixed weight/activation
formats and fake quantization are not exposed by this interface.

Selections may name any native `torch.nn.Linear` under CSA2, including
`compressor.wkv`, `compressor.wgate`, `indexer.weights_proj`, or `indexer.wk`.
Paths are exact and relative to CSA2, not glob patterns. Missing paths,
non-Linear targets, duplicate names, and empty lists raise errors.
`o_a_proj` explicitly raises an unsupported-operation error because CSA2 reads
its weight directly for grouped BMM and never calls its Linear forward.
`indexer.q_b_proj` is skipped on layers without an owned Indexer; other
selected paths must exist on every matched layer. A target list without
`linear_format`, or a format without a target list, raises an error.

Only selected modules need to satisfy the format's shape constraints. Both
backends require Ascend 950PR/950DT (A5) and their corresponding `torch_npu`
quantization/matmul operators. MXFP8 dimensions, including TP-local dimensions,
must be multiples of 32. HiF8 does not use this MX block-alignment restriction.
The Linear factory rejects PP. Indexer load balancing requires TP=1 independently of the Linear format.

The CSA2 factory converts the selected Linear modules internally after local/CP
child adaptation, so no child replacement rules are needed. Parameters,
checkpoint names, and individual module training modes are retained.
Floating weights are quantized during each forward, and the existing autograd
strategies compute input and weight gradients. Optimizers and checkpoints own
ordinary floating parameters. FSDP gathers floating parameters before Linear
computation; this option does not quantize FSDP communication or add persistent
FP8 weight preparation. Unsupported inputs raise errors without a BF16 fallback.

Linear quantization and cache QAT have separate configuration sources. The
Linear strategy is built only from `linear_format`. The existing global
`training.low_precision` policy continues to bind Indexer Q/K, Main KV, and
SWA KV cache strategies through the build context. The combined example below
keeps the same MXFP8 format and Linear targets as the Linear-only example; only
the cache-QAT policy is added. In either example, change `linear_format` to
`hif8` to select HiF8:

```yaml
training:
  low_precision:
    enabled: true
    dtype_schemes:
      indexer_qk:
        act_format: mxfp4
      main_kv:
        act_format: fp4_e2m1
        scale_format: e4m3
      swa_kv:
        act_format: fp8_e4m3

plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.CompressedSparseAttention2
        use_fused_ops: true
        linear_format: mxfp8
        quantized_linears:
          - q_a_proj
          - q_b_proj
          - o_b_proj
```

Without a global cache policy, this configuration selects only Linear
quantization. A cache policy does not enable Linear replacement without an explicit
`linear_format` and target list. With cache QAT enabled, the unified entry still
validates parallel axes against the cache policy; it does not enable EP.
Construction and CPU flow tests do not establish multi-rank device numerical
acceptance or long-term training convergence. Quantized operands can change
Indexer TopK selection.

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

An adopted source must already implement the V4.1 source-layer contract and
must not carry V4's `q_b_norm`. Construction rejects obsolete or incomplete
sources before adopting any child modules. It does not silently delete source
normalization or other registered state.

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
| `indexer.q_b_proj.weight` | `[I*di, Rq]` | Reference `Shard(0)`, fused `Replicate` | `[(I/P)*di, Rq]` or `[I*di, Rq]` |
| `indexer.weights_proj.weight` | `[I, D]` | Reference `Shard(0)`, fused `Replicate` | `[I/P, D]` or `[I, D]` |
| `indexer.wk.weight` | `[di, d]` | `Replicate` | `[di, d]` |
| `indexer.k_norm.weight` | `[di]` | `Replicate` | `[di]` |

Only existing parameters receive a layout. SWA layers have no Compressor or
Indexer. Full layers own both; Reindex layers own Index Q/weights but consume
the source layer's main KV and Index K; Reuse layers own neither. `wgate` exists
only for compression ratios greater than one. Current V4.1 projections are
bias-free. No checkpoint parameter names or global tensor shapes are changed.

`H` and `G` must be divisible by `P`. Only the reference Indexer requires `I` divisible by `P`. In particular,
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
boundary executor owns these transformations. The reference Indexer sums
partial head scores before Top-K. Fused LI and KL consume replicated Indexer heads,
so each TP rank computes the same student objective without a student score collective.
With loss parallelism the local auxiliary gradient is divided by the TP degree before
the parameter gradient SUM. Without loss parallelism the framework already averages
replicas. The scalar KL value is unchanged in both cases.

Main Q and sinks remain head-sharded. The fused KL path sums the detached FP32
teacher mass across TP with either teacher backend. Its payload is one FP32 value
per padded selection and local query, independent of the number of heads.
Raw KV, compressed main KV and Index K each have one shared head.
`main_kv_comm` selects how CP distributes the main activation bank and preserves parameter
placement. Use `indexer_load_balance="none"` for TP greater than one.

The V4.1 routed MoE consumes CP-local router sequence IDs and token/image masks.
When the MoE processes TP-sharded tokens, the planner shards these inputs like
the hidden states. The sequence count remains a shared scalar.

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

CP derives row addresses from the CP rank and local sequence length. RoPE
position IDs may reset within a document. Packed local and global bounds are
validated. An optional `cp_batch_plan` belongs to the current call only.
The optional teacher preserves CP ownership, Index K dispatch, TND selection
packing and all-gather de-padding. It adds no CP collectives.
