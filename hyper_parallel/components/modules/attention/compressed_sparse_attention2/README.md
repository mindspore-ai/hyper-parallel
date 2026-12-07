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

The boolean selects the existing Lightning Indexer V2, Sparse Flash MLA and sparse Indexer KL adapters together. Unsupported fused inputs raise errors; they do not fall back to reference operations. Fused TP replicates the complete Indexer heads and sums teacher head mass across TP before normalization. Indexer load balancing still requires TP=1. Both execution modes use the family's declared projection layouts and framework-owned TP/SP input/output boundaries. Native hardware capabilities, including head counts, are checked by the operator; the family validates the sharding and document contracts.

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

## Candidate selection and KL execution

Candidate configuration comes from the model: `v41_candidate_source_layer_id`,
`v41_candidate_topk_blocks` and `v41_candidate_block_size`. Validation builders
keep candidates disabled by default. The producer uses the official LI V2
candidate overload; subsequent Indexer layers use Sparse Lightning Indexer.
Reuse layers consume the existing TopK and do not add another KL objective.

The reference implementation retains the same candidate IDs, per-document causal
mask and sorted token selection. Fused candidate selection currently requires:

- Block-aligned compressed-bank document starts, in addition to compression-aligned
  packed document lengths. Natural document compression without candidates keeps
  its existing support.
- Enough candidate keys to fill SMLA/KL's causal TopK count. For a pruned pool,
  `(candidate_topk_blocks - 1) * candidate_block_size + 1 >= index_topk` accounts for
  the partially visible last block.
- A consumer compression ratio no smaller than the producer's. Keeping r2 block
  IDs unchanged in an r1 bank leaves early rows short of the inferred causal key
  count; even a large configured pool does not supply the missing keys. This
  composition raises before execution, rather than silently changing block IDs.
- No Indexer load balancing with candidates. Fused TP itself may use candidates.

`indexer_kl_backward: false` is the default. It computes native KL gradients in
forward and saves them for backward. Set `indexer_kl_backward: true` alongside
`use_fused_ops: true` to keep the original teacher target and execute KLGrad once
in the actual first-order backward. This option does not change the teacher:
selected main KV plus sink, per-head softmax, then head-mass SUM and normalization;
raw SWA keys are excluded. Both modes reuse the detached teacher during framework
checkpoint replay.

The deferred path requests FP32 selected logits from LI and transfers them with
TopK through the existing owner-return path. Stable masked log-softmax produces
the detached `indexer_kl_loss` metric without a host-side underflow check. It logs
the coefficient-weighted sum of Full/Reindex KL objectives. Trainer aggregates
local means with the same task-token weights used for auxiliary-gradient scaling,
across GAS and DP/CP; the metric is independent of the upstream backward seed.
This does not redefine which padding queries contribute to Indexer KL.

The zero scalar returned by deferred KL carries gradients, not the metric.
Outside Trainer, callers of the functional API can supply a metric recorder.
Student Q/K/weights and the teacher target are saved through autograd/checkpoint;
there is no cross-step activation cache. At local Q=8192 and TopK=512, each FP32
teacher target or selected-score tensor is 16 MiB. Deferred execution avoids
retaining forward-computed dIndexK but does not make these inputs free.
No backward communication overlap is added by this option.

Padding validity is separate from labels: a real prompt token with label `-100`
remains a valid router token. The text packer propagates `token_valid_mask` through
CP slicing and TP broadcast; the V4.1 runtime supplies it to routed MoE. Router
metadata follows the routed hidden-state TP/SP layout. This avoids treating
physical padding as data or inferring padding from CE labels.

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
The Linear factory rejects PP. Indexer load balancing requires TP=1.
The fused TP layout below is independent of the Linear format; BF16 validation
does not establish numerical acceptance of a quantized combination.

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
| `indexer.q_b_proj.weight` | `[I*di, Rq]` | Reference: `Shard(0)`; fused: `Replicate` | Reference: `[(I/P)*di, Rq]`; fused: full shape |
| `indexer.weights_proj.weight` | `[I, D]` | Reference: `Shard(0)`; fused: `Replicate` | Reference: `[I/P, D]`; fused: full shape |
| `indexer.wk.weight` | `[di, d]` | `Replicate` | `[di, d]` |
| `indexer.k_norm.weight` | `[di]` | `Replicate` | `[di]` |

Only existing parameters receive a layout. SWA layers have no Compressor or
Indexer. Full layers own both; Reindex layers own Index Q/weights but consume
the source layer's main KV and Index K; Reuse layers own neither. `wgate` exists
only for compression ratios greater than one. Current V4.1 projections are
bias-free. No checkpoint parameter names or global tensor shapes are changed.

`H` and `G` must be divisible by `P`; reference Indexer heads also require
`I % P == 0`. Fused Indexer heads are replicated and have no TP divisibility
requirement. In particular,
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
heads within a TP rank, while main Q and sinks have local heads. Fused LI selects
TopK after its internal sum over all Indexer heads; independent local-head TopK
results cannot recover that selection. Fused TP therefore duplicates Index Q and
merge-weight projection/selection instead of attempting to merge local TopK.
The teacher sums unnormalized main-head mass across TP once before normalization.
With loss-parallel output gradients, the replicated Indexer contribution is divided
by TP size before the framework's gradient SUM, avoiding duplicate objectives.
`main_kv_comm` changes CP activation distribution, not parameter placement.
Indexer task balancing remains limited to TP=1.

## Responsibilities and execution

- [Algorithm](compressed_sparse_attention2.py): complete local CSA2 forward, interleaved partial RoPE and per-forward shared bank state. It does not own process groups or communication scheduling.
- [CP member](cp_compressed_sparse_attention2.py): raw halo, compressed boundary/bank exchange, Indexer input/TopK dispatch and launch/wait ordering. It also binds reference student-score TP SUM and both paths' teacher-mass TP SUM; TP/SP ports use the common boundary executor.
- [Compressor](compressor.py): learned non-overlapping pooling and normalization. The CP subclass completes projected boundary rows inside the managed compressor call.
- [Indexer](indexer.py): owner/worker projections and reference/fused selection. The CP subclass schedules key exchange and selection dispatch inside the managed Indexer call, retaining FSDP/checkpoint boundaries.
- [Indexer KL](indexer_kl_loss.py): the owner-side KL objective, precomputed reference gradients and strict native dispatch, including optional deferred native gradients.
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

The native operator adapters, teacher formula, Q chunk size and candidate-pool restrictions retain their existing behavior. CP row addresses are derived from the CP rank and local sequence length; RoPE position IDs may reset within a document and are not used as communication addresses. Packed local/global bounds are still validated. This refactor does not add fused TP, paged Index K or new communication scheduling policies.
