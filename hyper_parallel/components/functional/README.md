# High-performance functions

`hyper_parallel.components.functional` provides reusable computation and compatibility adapters. Basic RMSNorm, SwiGLU, RoPE, mHC Post, and Sinkhorn use the process-wide [OpSelect configuration](../../../docs/guide/op_select.md) on CPU, CUDA, and NPU.
Some interfaces also expose an explicit `eager` reference backend; fused calls do not automatically fall back.

```python
from hyper_parallel.components.functional import rms_norm

output = rms_norm(x, weight)
```

RoPE functions keep the Transformers call contract:

```python
from hyper_parallel.components.functional import apply_rotary_pos_emb

query, key = apply_rotary_pos_emb(query, key, cos, sin)
```

Use `apply_rotary_pos_emb_interleave` for Transformers models whose source
attention calls the interleaved variant.

## MoE functions

MoE atomic operators are exposed by `hyper_parallel.components.ops`. The old functional
GMM, NPU grouped SwiGLU and token permutation/restoration wrappers have been removed.
The reusable interfaces include:

- `grouped_matmul` and `grouped_swiglu`: selectable expert computations exposed by `components.ops`.
- `moe_token_permute`: reorder routed tokens into expert-major order.
- `moe_token_unpermute`: restore expert outputs to token-major order.
- `swiglu`: selectable packed SwiGLU, with shared clipping and precision helpers.

```python
from hyper_parallel.components.ops import (
    moe_token_permute,
    moe_token_unpermute,
)

permuted_tokens, order, slot_positions = moe_token_permute(tokens, expert_indices)
expert_outputs = experts.compute_experts(
    permuted_tokens, tokens_per_expert, experts.gate_up_proj, experts.down_proj
)
output = moe_token_unpermute(expert_outputs, slot_positions, routing_probs)
```

In this example, `experts` uses output routing weights and is an instance of
`hyper_parallel.components.modules.moe.grouped_experts.GroupedExpertsModule`. It contains local expert weights and computation;
routing, expert-parallel communication, and shared experts remain outside the module.
The public [GroupedExperts family](../modules/moe/grouped_experts/README.md) accepts token-level top-k routes and owns
permutation, expert computation and local/EP transport.
`hyper_parallel.components.modules.SharedExpert` provides the parameter-owning dense MLP used as a shared expert.

## Auxiliary-loss functions

Import auxiliary-loss gradient scaling from [`hyper_parallel.components.losses.aux_loss`](../losses/aux_loss.py).

## DeepSeek V3.2 DSA

The DSA interfaces are `dsa_indexer`, `dsa_sparse_attention`, `dsa_kl_loss`, and
`dsa_dense`. The CANN backend targets CANN 9.2.0 and requires its matching
`cann_ops_transformer` extension and native operators. Sparse/Dense KL use
the fused `torch_npu.npu_{sparse,dense}_lightning_indexer_grad_kl_loss` APIs;
teacher probabilities and scalar loss are computed inside CANN. Dense indexer
LSE returns the native max/sum pair. Indexer and sparse-attention backward use
`cann_ops_transformer`; attention forward uses `torch_npu.npu_sparse_flash_attention`.

## MHC functions

The MHC interfaces are `mhc_pre` and `mhc_post`. `mhc_pre` retains its existing CANN default and deprecated `backend="omni"` option. Its fused pre/projection/Sinkhorn algorithm remains outside OpSelect's current contract.

`mhc_post`, `sinkhorn`, and the compatibility name `sinkhorn_knopps` read the process-wide `ops` configuration. The post operator supports `native`, `cann`, and `omni`; CANN and Omni require low-precision states with FP32 coefficients. Configure `ops.mhc_post: native` explicitly for FP32 states. Replace historical `mhc_post(..., backend="omni")` calls with `ops.set_backends({"mhc_post": "omni"})`. Missing optional packages can change `auto` resolution, while input and kernel failures propagate without fallback.

## DeepSeek V4.1 fused operators

The V4.1 adapters use the optional `cann_ops_transformer` PyTorch extension:

| Component | Required entry points |
| --- | --- |
| Indexer | `lightning_indexer` (LI V2), `lightning_indexer_metadata` when required by the device |
| Attention | `sparse_flash_mla`, `sparse_flash_mla_grad`, `sparse_flash_mla_metadata`; `sparse_flash_mla_grad_metadata` on Ascend 950/A5 |
| Indexer KL | `sparse_lightning_indexer_kl_loss_grad`, `sparse_lightning_indexer_kl_loss_grad_metadata` |

### Installation

Follow the official ops-transformer guides:

1. [Build and install the native operator package](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/install/compile.md).
2. [Build and install the PyTorch extension](https://gitcode.com/cann/ops-transformer/blob/master/torch_extension/README.md).

Both the native kernels and the Python extension are required. Load the CANN and
custom-operator environment as described in the guides before training.
HyperParallel imports the standard `cann_ops_transformer` package; use the
standard wheel build (`bash build.sh --torch_extension`), without `--ops` or
`--vendor_name`, which can change the Python package name at the tested revision.

### Tested versions

| Dependency | Tested configuration |
| --- | --- |
| CANN Toolkit | 9.0.0 |
| Python / PyTorch / torch-npu | 3.11 / 2.10.0 / 2.10.0 |
| ops-transformer source | `0b08075141913daeaf1e856faf7480ed393c8949` |
| Python extension | `cann_ops_transformer` 1.0.0, built from the source revision above |

The source revision identifies the tested operator interfaces; the wheel version
alone does not identify them.

### Configuration

Enable the three adapters together through the V4.1 replacement:

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      source_type: hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.DeepseekV41Attention
      implementation:
        _target_: >-
          hyper_parallel.components.modules.CompressedSparseAttention2
        use_fused_ops: true
```

`false` (default) uses the Torch reference implementation without this extension.
`true` requires the fused entry points used by the model's execution path and
raises on missing entries or unsupported inputs, without automatic fallback.
The fused path supports ordinary causal CSA with compression ratio 1 or 2;
candidate-pool selection is not supported.

### Optional Index K prefix communication

Set `index_k_comm` on the `CompressedSparseAttention2` family:

```yaml
index_k_comm: all_to_all_v  # default: all_gather
```

`all_to_all_v` exchanges the union of document-causal prefixes required by worker
Indexer selection and original-owner KL. It supports `none`, `zigzag`, `greedy`
and `hybrid` allocation. Full/Reindex consumers of the same source bank must use
matching communication, compression and allocation settings. Candidate-pool
selection and quantized Index K caches are unsupported and raise an error.

TopK IDs are restored to global bank coordinates before main attention. Worker
selection has no gradient; reverse communication carries only original-owner KL
contributions. The wait boundary exposes a detached worker selection bank and a
separate differentiable owner prefix. Full/Reindex KL consumers share the latter,
so backward does not first expand its gradient to the entire selection bank.
BF16/FP16 contributions retain their wire dtype, are summed in FP32
at the owning rank, then cast back once. The public all-gather/reduce-scatter path
is unchanged. Its BF16 rounding order can differ, so bitwise equality with that
path is not the numerical acceptance criterion.

The route cache stores document boundaries and row mappings, never current-step
keys or TopK results. This option is independent of main KV communication and does
not require paged Index K or a placement kernel. Reducing transferred rows does not
by itself guarantee a speedup: packing, owner reduction and rank hotspots still
need measurement for the target workload.

Indexer query routes also keep merged contiguous storage intervals on the CPU.
Device row indices are expanded in bulk and cached; their immutable route hash
is computed once. This changes neither document attention segments nor peer
splits, task assignment, payload order or TopK ownership, and needs no new option.

### All-gather de-padding backward

Natural document compression can leave different numbers of valid K rows on each
rank. The all-gather path pads each owner to a common capacity and removes these
padding rows from the gathered bank. Its backward copies each compact gradient
segment back into the corresponding owner's valid rows and zeros only padding.
Each selected row has a unique destination, so no scatter reduction is needed.
Equal-capacity and all-empty banks retain their existing fast paths. This applies
to both main and Index K banks without changing the collective or its dtype.

### Optional shared-page Index K storage

```yaml
use_fused_ops: true
indexer_paged_k: true  # default: false; independent of index_k_comm
```

The LI V2 `PA_BBND` entry lets repeated logical document prefixes reference the
same physical K pages. The adapter uses 128-row contiguous pages with batch size
one and retains document-local causal lengths for r1/r2. Page tails are padded
and masked by `seqused_k`; TopK IDs are restored to the input bank's coordinates.
Owner-side KL and its gradients do not use the paged selection storage.

Paging caches contain only addresses, lengths and native metadata, never current
Q/K, scores or TopK results. CPU plans store compact page ranges. Device cache
entries are scoped by device and stream, with a process-wide 64 MiB retained-tensor
budget; shared storage may be charged more than once conservatively. An entry
larger than the budget is used without caching, not rejected or silently replaced
with another implementation. All tensors referenced by a cached call plan count
against the budget, including its block table.

This option targets repeated-prefix storage. It does not reduce dense Indexer
arithmetic and can add overhead for small inputs with little duplication.

## SiTU and block attention residuals

These shared functions support `backend="eager"` (default, Torch reference with FP32
intermediates) and `backend="ascendc"` (standalone CANN operators). SiTU uses
ops-nn; block attention residuals use ops-transformer.

```python
from hyper_parallel.components.functional import situ_packed, block_attention_residuals

activated = situ_packed(packed_gate_up, beta=4.0, linear_beta=25.0, backend="ascendc")
residual = block_attention_residuals(
    prefix, history, query_weight, rms_weight, norm_eps=1e-5, backend="ascendc",
)
```

`situ(gate, up, ...)` accepts separate projections of the same shape, dtype and device;
`situ_packed` accepts `[..., 2H]` with gate channels followed by up channels. Generic
SiTU defaults are `beta=1` and `linear_beta=None`; K3 supplies `4` and `25`.
`linear_beta=None` or `linear_beta <= 0` disables saturation of the up projection
in both backends, following the ops-nn contract.

Block attention residuals take `prefix: [T,H]`, `history: [T,N,H]`,
`projection: [H]` or `[1,H]`, and `norm_weight: [H]`. The model supplies `norm_eps`,
learned parameters and block/history scheduling. The wrapper promotes mixed input
dtypes differentiably and reshapes `[H]` queries to `[1,H]` for native backward.
Both fused functions support first-order gradients; empty inputs/history retain
connected gradients through tensor operations without launching a native kernel.

### Eager reference math

The eager functions implement the SiTU and block attention-residual formulas in Torch.
Their model reference is Moonshot AI's published
[Kimi K3 text implementation](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py):
`SituAndMul.forward` for SiTU and `_apply_attn_res` for block attention residuals.
The public functions accept tensors directly instead of model modules.

SiTU computes `beta * tanh(gate / beta) * sigmoid(gate) * up`, with optional up
saturation. The nonpositive `linear_beta` convention follows
[ops-nn](https://gitcode.com/cann/ops-nn/blob/b7af75e68cc07c0912f9e020bce639e53de60700/activation/situ_glu/README.md);
it extends the model reference's `None` convention.

Block attention residuals normalize residuals for scoring, then mix the original
residual values. The local implementation uses elementwise multiplication and
reduction for the weighted sum; the model reference uses a batched matrix multiply.
They implement the same formula, but floating-point reduction order can differ.
Block boundaries and history updates remain the calling model's responsibility.

### CANN dependencies and errors

Install both the native operators and the matching standalone Python extension:

| Function | Python package and required callable exports | Native build selection (`--ops`) |
| --- | --- | --- |
| SiTU | `cann_ops_nn`: `situ_glu`, `situ_glu_grad` | `situ_glu,situ_glu_grad` |
| Block attention residuals | `cann_ops_transformer`: `block_attention_residuals`, `block_attention_residuals_backward` | `block_attention_residuals,block_attention_residuals_grad` |
| Gated residual | `cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual` | `text_gated_residual,text_gated_residual_grad` |

Follow the installation instructions in [ops-nn](https://gitcode.com/cann/ops-nn)
and [ops-transformer](https://gitcode.com/cann/ops-transformer), building for the
target CANN version and SoC. Load CANN and both custom-operator environments before
training. Keep the canonical Python package names above. The revisions below compile
the PyTorch/C++ bridge on first use, so a compiler, Ninja and CANN headers are required;
use a separate `TORCH_EXTENSIONS_DIR` when changing toolchains.

The wrappers load these optional packages only when a nonempty fused path is selected
and check that both training entry points are callable. Import or dynamic-library
loading failures raise an informative `ImportError` with the original cause preserved.

- Missing Python package or API: install the matching extension with both forward and backward.
- Missing libraries or undefined symbols: check PyTorch/torch-npu/CANN compatibility,
  `ASCEND_CUSTOM_OPP_PATH` and `LD_LIBRARY_PATH` for both native packages.
- Native input, compilation and execution errors propagate unchanged. The dispatcher
  and upstream entry points validate their device, shape and dtype contracts; the
  wrapper does not duplicate those checks or silently select eager.

### Gated Residual backend

`gated_residual` exposes the Qwen4-Exp grouped RMSNorm, low-rank input mixer and
optional block-injection gate as one functional call. The `GatedResidual` module
family owns the parameters and selects the backend from
`config.gated_residual_backend` (`gated_res_backend` is an alias; `eager` is the
default and `ascendc` enables fusion). The AscendC
path uses the differentiable Python wrapper in ops-transformer, which dispatches
both `TextGatedResidual` and its `TextGatedResidualGrad` kernel. It accepts NPU
FP16/BF16 inputs; missing packages or native kernels raise instead of falling
back to eager. `backend="torch"` and `backend="cann"` are aliases for the two
backend choices.

### Evaluated versions

The standalone operators were built with CANN `9.1.0-beta.3` and
PyTorch/torch-npu `2.10.0` at these source revisions:

| Upstream | Source revision |
| --- | --- |
| ops-nn | `b7af75e68cc07c0912f9e020bce639e53de60700` |
| ops-transformer | `a041b05638a5a3f94b79c97ce196a331738a56a1` |

## Linear attention backends

### Triton / FLA

KDA and GDN use the unmodified official
[FLA v0.6.0 release](https://github.com/fla-org/flash-linear-attention/releases/tag/v0.6.0),
source `413ad2c655ece57b94bc9ddc51fdbd43cf09d984`. Some development commits report
`0.6.0` as well; install the release tag rather than identifying it only by `__version__`.
The evaluated NPU runtime is Torch `2.10.0`, torch-npu `2.10.0.post7`,
Triton-Ascend `3.6.0`, and CANN `9.1.0-beta.3`. Follow Triton-Ascend's installation
instructions for the platform plugin and its matching Triton package.

```bash
git clone --depth 1 --branch v0.6.0 https://github.com/fla-org/flash-linear-attention.git
python -m pip install ./flash-linear-attention
```

GDN local and pure Ulysses execution reuse FLA's release forward stages and
a small local autograd adapter; local and state CP share the backward finish.
State P2P, AllGather, recursive doubling, grouped AllGather + P2P and sparse
TND AllToAllV reuse FLA's prepare, h/dhu, local backward, S/M and G/N primitives.
Each composes with Ulysses; sparse AllToAllV uses full AllGather for dense calls. Hyper owns communication, document boundaries
and checkpoint entry lifetimes; it does not use FLA's distributed `cp_context`.
Compact GVA Q/K are passed directly. Dense batches become independent token
windows for state execution; batch is never folded into heads. The released
G/N primitive handles one window, so backward summaries are invoked per sample.
The adapter preserves FLA's log2 cumulative-gate convention across all stages.
The copied GDN kernel directory is no longer required. On the fixed NPU
K=V=128 state path, the adapter launches FLA's original summary kernels with
BV128 when the BV64 grid would require multiple core waves; small grids retain
FLA's default. Matrix arithmetic and accumulation order remain unchanged.
The WY backward adapter reuses FLA's six kernels, bounds compiler buffering,
reuses a consumed dA buffer and releases its temporary before the final stages.
Both paths release recomputed h/v_new and other consumed private work before WY.
WY consumes its private dw/du references after the KV stage rather than retaining
these tensors through all six stages. This can move the peak to an earlier stage.
Saved forward inputs, actual entry states and pending send payloads retain their
original lifetimes; no cross-invocation workspace is shared.
No dependency files or global FLA callbacks are modified.

KDA retains its Ascend h/dhu-paired S/G, explicit-M and protocol-specific merge
kernels. FLA's generic CP S/G have different finite-precision feedback, and its
G/N primitive also generates a backward transition that cached-M protocols do
not need. Thus the release migration does not automatically substitute every
KDA summary with a generic CP operation. ShortConv and normalization imports
follow the release's `fla.modules.causal_conv1d` and `fla.modules.norm` layout.

The FLA GDN backward rebuilds W/U and h/v_new from saved inputs, A and the actual
entry state. These local computations do not replay state communication.
`reuse_cp_state_on_recompute` supports Triton GDN P2P, AllGather, recursive
doubling, grouped AllGather + P2P, sparse TND AllToAllV and their Ulysses hybrids
under Hyper's outer checkpoint mechanism. Triton KDA supports the same protocols.
Each checkpoint invocation owns its actual FP32 entry and the transitions needed
by its backward: a reusable local M for GDN, and the original protocol cache for
KDA (per-round matrices for cached RD). No gathered S/M buffer is retained
across forward and backward.
Replay skips forward S/M and state exchange; normal
backward communication, convolution halo, Ulysses and TP communication remain.
The option defaults to false; it does not enable sparse internal state checkpoints.
The convolution backend remains
independent of the attention backend.

A faster local core does not imply a lower memory peak: this release's GDN WY
backward has FP32 intermediates and grid-sized compiler workspace. The local
and state adapters reduce this temporary peak without changing saved activations
or communication. This does not reduce the saved working set accumulated across
layers. Include workspace in memory planning for large token/head
counts and microbatch sizes. State CP also executes S/M and G/N outside the
local core; measure its time and memory separately from the local core.

### Ascend C / FLA-NPU

`backend="ascendc"` for KDA/GDN local, Ulysses and supported state CP requires
[fla-npu](https://github.com/flashserve/flash-linear-attention-npu), installed with
matching Python bindings, stable launcher and native operator libraries.
KDA and GDN use the same package and public `fla_npu.ops.ascendc` namespace.
Use the unmodified official
[`v26.10.0-feature` release (`26.10.0+feature`)](https://github.com/flashserve/flash-linear-attention-npu/releases/tag/v26.10.0-feature),
with the wheel matching the target hardware (`a2`, `a3` or `a5`) and host architecture.
The evaluated release source is `ccaed06323db64bb635ab90c8c95db473587592e`;
the source identifier records validation and is not an installation requirement.
Install the Python bindings, stable launcher and bundled operator libraries together;
do not combine source-commit builds, overlay patches or libraries from another release.
For example, after downloading the A2/aarch64 asset into an environment with the
compatible Torch/torch-npu/CANN runtime already installed:

```bash
python -m pip install --no-deps ./flash_linear_attention_npu_a2-26.10.0+feature-py3-none-manylinux_2_34_aarch64.whl
```

The release requires glibc 2.34 or later and GLIBCXX_3.4.29. For the Torch 2.10
runtime, upstream recommends torch-npu 2.10.0.post2 or later because earlier builds
lack GDN fixes. Follow the release's runtime compatibility matrix when choosing
another Torch/CANN combination. The adapters check the required public APIs
rather than branching on device names or requiring a source checkout.

KDA local, Ulysses and state CP share `chunk_kda_fwd_prepare` recompute mode,
`chunk_fwd_h`, `chunk_kda_fwd_finalize`, `chunk_kda_bwd_recompute`, `chunk_kda_bwd_prepare`,
`chunk_gated_delta_rule_bwd_dhu` and `chunk_kda_bwd_finalize`.
The adapter owns raw-input gradients. Prepare consumes the original BSND inputs;
its outputs retain the head-major layouts required by subsequent native stages.
The saved V remains BSND and is converted only when backward consumes it. Beta sigmoid backward uses Torch's
`aten.sigmoid_backward` with the FP32 `beta_eff` already saved by Prepare.
The native finalize sigmoid-backward flag stays disabled on every device;
the adapter does not inspect device names or require an FLA beta helper.
Raw beta logits are not retained for backward. Native operators validate their
own hardware support; this common adapter does not imply every device has
completed numerical or performance qualification.

GDN requires `chunk_gated_delta_rule_fwd` and `chunk_gated_delta_rule_bwd` with
`layout`, `cu_seqlens`, `chunk_indices`, and the native normalization/sigmoid
backward auxiliaries. The GDN module passes compact grouped Q/K heads and
activated beta. Native prepare/finalize own Q/K normalization; the module keeps
the sigmoid outside because the fused variant increased saved memory without
a measured speed benefit on the validated release. The scalar decay transform remains outside because the public
composite API does not implement gate fusion. The functional entry still accepts
effective beta by default; `use_beta_sigmoid_in_kernel=True` selects raw logits.
GDN retains
`g_cumsum` and `A` with `disable_recompute=True`; it does not request the optional
per-chunk `h` output. Turning that flag off requires a paired recomputation path.
The local/pure-U adapter keeps normalized Q/K head-major between native calls.
It reuses contiguous V input storage, or retains the converted V when the input
is a strided packed-QKV view, avoiding both redundant copies and a pinned QKV parent.
GDN state P2P and AllGather use the public Prepare, FwdH, FwdO, Dhu, Finalize
and S/M, G/N phase APIs, sharing the native state transport with KDA. Compact
GVA is preserved. The state core packs dense batches into `[1,B*T,H,D]` before
Prepare and supplies one `cu_seqlens` interval per sample; outputs and token
gradients recover the original batch shape. Heads are never folded with batch.
S/M emits one map per sample. The public backward-summary API handles one window,
so G/N is called per sample over shared packed inputs. State traffic preserves
`[B,H,128,128]`; AllGather collects once and invokes native merge per sample.
KDA local recomputation retains every dense sample's incoming state. Existing
contiguous TND intervals still compact only their first external entry.
Packed TND uses physical B=1. Gate cumsums are converted from natural log to log2 only for
native summary calls. Local phase calculations retain their original domain.
The state adapter saves local h/v_new for backward and drops unused U/final-state tensors.
Normal backward state-gradient exchange remains necessary.
GDN also composes Ulysses with P2P or AllGather: consecutive ranks exchange
heads/tokens, then equal head shards exchange states on the outer group.
The Ulysses degree must divide both compact Q/K and value heads after TP.
Real document intervals are rebuilt after AllToAll; convolution retains the
original token halo before hybrid exchange. Grouped AllGather and RD are not
exposed for GDN.
Convolution is selected independently with `conv_backend`; `conv_backend="ascendc"`
requires `causal_conv1d` and `causal_conv1d_bwd` with the SiLU derivative included.

KDA state P2P, AllGather, sparse TND AllToAllV, grouped AllGather/P2P and recursive doubling
additionally require native CP summary/merge APIs. RD shares the existing
transport and reset planner while scanning native S/M forward and native G/N
in reverse, without the Triton forward-transfer cache. The validated native
package is the same official release above, which exports these staged and CP
interfaces. No locally patched native package is required.
The adapter converts backward-summary `gk` and local `dHT` to model dtype as
required by its public ABI. Communication and summary apply remain FP32.
These conversions introduce rounding relative to FP32-input extensions;
no local native patches are required. Older releases without the independent
stages or CP summary exports are not compatible with this path.
These protocols share the same local KDA stages and can be combined with Ulysses.
`state_cp_method="alltoallv"` collects only the current packed documents'
relevant fragments, using the existing state group and compact merge buffers.
Dense inputs use AllGather. This is an explicit choice: a document spanning the
whole group still has linear worst-rank storage and may favor AllGather.

KDA retains normalized Q/K and their normalization auxiliaries, V/gate, effective beta,
Aqk/Akk, and the actual FP32 entry state. It releases gk/W/U/qg/kg and h/v_new after forward.
Backward rebuilds WY with `chunk_kda_bwd_recompute`, then h/v_new with `chunk_fwd_h`
from that entry. This local recomputation performs no state communication and follows
the Triton path's save/rebuild structure; the two backends need not be bitwise equal.
Backward reuses the head-major V/gate conversion across recompute and finalize.
This operator policy is always active for native KDA; no `recompute_state` option is exposed.
An outer checkpoint around the whole CP module can still replay its forward communication.
For ordinary native P2P/AllGather, `reuse_cp_state_on_recompute: true` additionally
retains the invocation entry across that replay; normal backward communication remains unchanged.
Forward exchanges use S/M, while backward produces fresh G/N instead of caching M.
See [KDA context parallelism](../../../docs/guide/kda_context_parallel.md)
for configurations, supported shapes and the state-buffer lifetime contract.

## Gram Newton-Schulz for Muon

`make_gram_newton_schulz` adapts the optional
[Dao-AILab Gram Newton-Schulz package](https://github.com/Dao-AILab/gram-newton-schulz)
to Muon's existing `zeropower_fn(tensor, steps=...)` contract.
For automatic callback construction, set `muon_ns_backend` in `get_hyper_optimizer`.

- `"gram"` uses upstream Torch operations on CPU and CUDA (`use_kernels=False`).
- `"gram_quack"` enables automatic device selection (`use_kernels=None`). It uses
  Quack on Hopper/Blackwell CUDA for eligible matrices and the `"gram"` path on
  CPU and other CUDA devices.

Both options read the effective group coefficients, step counts and epsilon; compatible
coefficient prefixes and one epsilon are required across groups. The native
default preserves manual callbacks; explicitly selecting Gram together with a
manual `zeropower_fn` is an error. The manual factory below exposes advanced
restart/kernel/compilation options. Importing HyperParallel
or this factory does not load the optional package; creating the callback does.
Install CUDA-enabled PyTorch first, then install the package separately:

```bash
pip install gram-newton-schulz==0.1.6 --no-build-isolation
```

Upstream 0.1.6 declares PyTorch 2.7.1+, `quack-kernels==0.5.0`, and
`nvidia-cutlass-dsl==4.5.2` as installation dependencies. The Quack runtime
requires CUDA 12.9+ and targets NVIDIA Hopper and Blackwell datacenter GPUs
(SM 9.x/10.x). Use an isolated environment when other packages need different
Quack/CUTLASS versions. Both Gram options accept CPU and CUDA inputs and reject
NPU inputs.

```python
from hyper_parallel.components.functional import make_gram_newton_schulz
from hyper_parallel.core.optimizer import Muon

# Existing Muon asym5 schedule, shared explicitly by the callback and optimizer.
coefficients = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
epsilon = 1e-10
zeropower = make_gram_newton_schulz(
    coefficients, epsilon=epsilon, reset_iterations=(2,), use_kernels=None,
    compile_kwargs=None,
)
optimizer = Muon(
    params, ns_steps=5, ns_variant="custom", ns_coefficients=coefficients,
    ns_epsilon=epsilon, zeropower_fn=zeropower,
)
```

The callback takes local `[M,N]` or `[B,M,N]` tensors and preserves shape,
dtype and device. It owns an immutable schedule and epsilon: Muon only passes
`steps`, so all groups must share that schedule and epsilon. Different groups
may use different positive step counts up to the schedule length. Restart counts
at or beyond the requested step count are ignored. Epsilon must be positive so
zero inputs remain finite. Upstream chooses standard NS for square matrices and
may use Torch operations for small matrices even with custom kernels enabled.

`use_kernels=None` (default) selects kernels by the input device: supported
Hopper/Blackwell CUDA inputs use custom kernels, while CPU and other CUDA inputs
use upstream Torch operations. The decision is cached per device and step count;
creating the factory does not probe the current/default GPU. `use_kernels=True`
requires supported CUDA hardware and raises otherwise; `False` forces Torch
operations on CPU/CUDA. NPU is not qualified. The optional package is required in
all modes. Dependency loading, compilation, and execution failures propagate,
including when Quack is selected automatically. `compile_kwargs=None` disables
compilation. A mapping such as `{"fullgraph": True, "mode": "reduce-overhead"}`
enables it.
Instances are cached per device and step count. No input tensors are retained by
the adapter. Missing packages raise an informative import error; device checks,
compilation and execution failures never silently select the default Muon backend.

Upstream normalizes in FP32, iterates in FP16 and casts back to the input dtype.
Current Muon generally computes NS in BF16, so numerical differences are expected.
A speedup is shape-dependent and must be measured, including peak memory. When
resuming, recreate the callback with the same backend and NS settings
before loading optimizer state; its bound configuration and compiled caches are
not part of `optimizer.state_dict()`. Loading group coefficients/epsilon does not
rebind the callback.

Run the GPU integration tests with:

```bash
pytest -vs tests/torch/optimizer/test_muon_gram_ns.py
```

The current SwapMuon runtime is NPU-specific; these CUDA tests do not qualify GPU optimizer-state swap.

Run these inside a GPU allocation (the complete test file needs two GPUs).
