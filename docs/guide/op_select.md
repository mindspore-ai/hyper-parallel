# Operator Backend Selection and Integration

**English** | [简体中文](op_select.zh.md)

OpSelect gives high-performance modules a common operator interface across hardware backends. During training, you can let OpSelect select fused implementations for the target device or switch one operator family to its PyTorch reference implementation to diagnose numerical differences.

Backend selection now covers basic functionals, standard/offset RMSNorm, SwiGLU MLP, mHC Post, pipelined mHC Sinkhorn, and the shared GQA/MLA RoPE adapter. DeepSeek V4.1 vision RMSNorm and local RMSNorm/RoPE in Qwen3-VL-MoE async Ulysses use the same configuration. Expert computation, vision and text attention, DeepSeek DSA and local linear attention also use OpSelect.

## Quick start

Add `ops` at the root of the Trainer YAML. This example pins RMSNorm to the reference implementation and uses the default selection for the other families.

```yaml
ops:
  rms_norm: native
```

| Configuration value | Behavior |
|------|------|
| Omit `ops`, set `ops: {}`, or omit a family | Uses `auto` with the candidate order for the current variant and device. |
| `auto` | Selects the first available implementation for the target device and the variant being called. |
| `native` | Pins the family to its reference implementation built from PyTorch operations. |
| An implementation name such as `torch_npu`, `cann`, or `sdpa` | Pins the family to that implementation. A device, variant, or dependency mismatch raises an error when the variant is first called. |

NPU and GPU training recipes can share the same `ops` settings when they use `auto`. To pin a backend, set the implementation in each device's YAML. For example, use `attention: torch_npu` in the NPU recipe and `attention: sdpa` in the CUDA recipe.

Use `--ops.<family>=<implementation>` to add or override a selection, for example `--ops.deepseek_sparse_attention=native`. Migrated modules and standalone PyTorch calls read this configuration.

## How backend selection works

Public operators do not accept a `backend` argument. Configure backends through YAML `ops:` or `ops.set_backends()`. Migrate legacy `backend=` calls for `mhc_post`, `grouped_swiglu`, `causal_conv1d`, `gdn` and `kda` to the corresponding family setting. Omitted families always use `auto`.

1. **Configuration load.** The Trainer validates family names, duplicate keys, and value types. An explicit implementation name must be registered for the family.
2. **Module call.** Each operator family corresponds to one YAML key. A variant defines a call contract, including inputs, outputs, layout, dtype, and gradient behavior. For example, `swiglu(x)` takes a packed gate and up projection, while `swiglu_clamped(gate, up, limit)` takes separate inputs. The function called by the module determines the variant. Both variants read the same `ops.swiglu` value.
3. **Call-time resolution.** The Trainer sets process configuration through `ops.set_backends()`. Public functions explicitly provide the execution device. The selector caches by `(family, variant, selection, device)` without inspecting tensors, dtype, shape or argument positions. `auto` tries registered implementations in device-specific order and can continue when optional dependencies cannot load. Selected implementations validate their inputs; validation and kernel errors propagate without changing backend.

PyTorch device types are `npu`, `cuda`, and `cpu`. OpSelect resolves against the explicit execution device. A model can be constructed on `meta` and loaded onto its training device before operators execute. [Operator catalog](../../hyper_parallel/components/ops/catalog.py) · [Trainer model construction](../../hyper_parallel/trainer/base.py)

### Confirm the selected backend

After the first global training step completes, the Trainer uses `ops.used_backends()` to collect the `(Op, Variant, Backend)` triples selected across ranks since the current configuration was set. Global rank 0 deduplicates, sorts, and prints them to `stderr` regardless of the logging level. If a variant uses multiple backends during the step, each appears on its own row. [First-step reporting](../../hyper_parallel/trainer/base.py)

```text
Fused operator backends used in training step 1

Op        Variant      Backend
--------  -----------  ---------
rms_norm  fp32_affine  torch_npu
swiglu    standard     native
```

When comparing numerical results, keep the checkpoint, inputs, random seed, dtype, and parallel configuration fixed. Switch one family at a time to `native`. Confirm the backend for the target variant in the first-step report, then compare outputs, gradients, or the results of one optimizer step. If a family is absent from the report, check whether the first-step inputs exercise that branch and whether the layer uses a module or wrapper that calls OpSelect.

## Operator support matrix

Each device column lists its `auto` candidates in priority order from left to right. You can also select each listed backend explicitly. Every variant in the table supports explicit `native` selection on all three device types. On NPU, `torch_npu` is the sole `auto` candidate for RMSNorm, SwiGLU, and single grouped matrix multiplication. Select `native` explicitly to run their reference implementations. [Operator catalog](../../hyper_parallel/components/ops/catalog.py) · [Automatic selection policy](../../hyper_parallel/components/ops/auto_policy.py)

Configuration remains family-scoped. The public function determines the variant, and `auto` selects candidates for that variant and input device. An explicit backend must also support the variant being called. Each family appears only in its first row; blank family cells inherit the preceding family. Each variant has its own row. The table lists available backends and their priorities; inputs must also satisfy the backend limits below.

| `ops` key (family) | Variant | Usage | Ascend NPU `auto` candidates | CUDA GPU `auto` candidates | CPU `auto` candidates |
|------|------|------|------|------|------|
| `chunked_cross_entropy` | `standard` | Vocabulary projection and summed cross-entropy | `native` | `native` | `native` |
| `rms_norm` | `standard` | Standard RMSNorm | `torch_npu` | `native` | `native` |
|  | `fp32_affine` | FP32 normalization and affine scaling | `torch_npu` | `native` | `native` |
| `swiglu` | `standard` | SwiGLU with packed gate/up inputs | `torch_npu` | `native` | `native` |
|  | `clamped_fp32` | Separate gate/up inputs with FP32 clamping | `torch_npu` | `native` | `native` |
| `situ` | `standard` | SiTU with separate gate and up projections | `ascendc`, `native` | `native` | `native` |
|  | `packed` | SiTU with a gate-first packed projection | `ascendc`, `native` | `native` | `native` |
| `block_attention_residuals` | `standard` | Depth attention over block residuals | `ascendc`, `native` | `native` | `native` |
| `gated_residual` | `standard` | Gated residual mixing and optional injection | `ascendc`, `native` | `native` | `native` |
| `rope` | `half` | Split-half rotation with partial head dimensions | `torch_npu`, `native` | `native` | `native` |
|  | `interleaved` | Adjacent-pair rotation with partial head dimensions | `torch_npu`, `native` | `native` | `native` |
|  | `interleaved_single` | Single-tensor adjacent-pair rotation without an unused branch | `torch_npu`, `native` | `native` | `native` |
| `pooled_indexer` | `standard` | Pooled block scores, TopK and token routing | `native` | `native` | `native` |
| `block_sparse_attention` | `standard` | QSA block attention with separate Q, K and V | `native` | `native` | `native` |
| `block_sparse_mla` | `standard` | GLM block attention with shared latent KV | `native` | `native` | `native` |
| `pooled_indexer_kl` | `standard` | Student KL sum with an external block teacher | `native` | `native` | `native` |
| `mhc_post` | `standard` | Mix transformed output and residual streams | `cann`, `omni`, `native` | `native` | `native` |
| `sinkhorn` | `standard` | Normalize mHC mixing matrices | `omni`, `native` | `native` | `native` |
| `grouped_matmul` | `standard` | One bias-free grouped matmul with expert-major inputs | `torch_npu` | `torch_grouped_mm`, `native` | `native` |
| `grouped_swiglu` | `standard` | Gate, up and down projections for non-quantized experts | `torch_npu`, `native` | `torch_grouped_mm`, `native` | `native` |
| `moe_router` | `deepseek_v41` | V4.1 top-k routing | `megagate`, `native` | `native` | `native` |
| `moe_token_permute` | `standard` | Expert-major token reordering | `torch_npu`, `native` | `native` | `native` |
| `moe_token_unpermute` | `standard` | Route-weighted token restoration | `torch_npu`, `native` | `native` | `native` |
| `attention` | `vision` | Vision attention | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `gqa` | Grouped-query attention | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `mla` | Multi-latent attention over projected states | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
|  | `mla_with_stats` | Packed causal MLA with optional teacher softmax statistics | `torch_npu`, `native` | `sdpa`, `native` | `sdpa`, `native` |
| `gdn` | `zero_state` | Local zero-state Gated DeltaNet | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `kda` | `zero_state` | Local zero-state Kimi Delta Attention | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `causal_conv1d` | `standard` | Local short causal convolution and SiLU for GDN/KDA | `ascendc`, `triton_ascend`, `native` | `native` | `native` |
| `dsa_indexer` | `compressed_causal_topk` | V4.1 compressed indexing | `cann`, `native` | `native` | `native` |
|  | `packed_causal_topk` | V3.2 packed document-local indexing | `cann`, `native` | `native` | `native` |
| `deepseek_sparse_attention` | `compressed_banks` | V4.1 sparse attention with compressed KV banks | `cann`, `native` | `native` | `native` |
|  | `absorbed_with_stats` | V3.2 sparse MLA with statistics | `cann`, `native` | `native` | `native` |
|  | `absorbed_with_parameter_sink` | Sparse MLA with a parameter sink | `omni`, `native` | `native` | `native` |
| `dsa_indexer_kl` | `compressed_teacher` | Indexer KL with a V4.1 compressed teacher | `cann`, `native` | `native` | `native` |
|  | `packed_sparse_teacher` | Indexer KL with a V3.2 packed sparse teacher | `cann`, `native` | `native` | `native` |
|  | `packed_dense_teacher` | Indexer KL with a V3.2 packed dense warm-up teacher | `cann`, `native` | `native` | `native` |

On NPU, `pooled_indexer`, `block_sparse_attention`, `block_sparse_mla` and `pooled_indexer_kl` also support an explicit `cann` selection. Their `auto` setting always uses `native`.

`moe_token_permute` and `moe_token_unpermute` are independent families, each with a `standard` variant and its own backend setting. Split the former `ops.moe_token_reorder` setting into these two keys, and replace the public `moe_token_reorder` / `moe_token_restore` calls with `moe_token_permute` / `moe_token_unpermute`. Their shared slot mapping permits mixing native and torch_npu backends.

## Cut Cross Entropy (CCE) during training

The `auto` policy for `chunked_cross_entropy` keeps native sequence chunking. Ascend 910B users can explicitly select `ascendc`. Each rank needs the optional [ascendc_cce extension](../../extensions/ascendc_cce/README.md). After sourcing the CANN environment, run `python -m pip install --no-build-isolation --no-deps ./extensions/ascendc_cce` from the repository root. Use BF16 hidden states and weights with aligned int64 labels. Direct calls to the extension require the full vocabulary weight. With [vocabulary parallelism](chunk_loss.md), the Trainer uses the local vocabulary shard after FSDP unsharding inside the LM head and merges statistics over TP. The native backend uses `chunk_size` to split the projection. With sequence parallelism, both backends also use it to bound communication windows. The fused backend schedules its own projection tiles.

If the recipe already uses `ChunkedCausalLMLoss`, merge just the backend selection into the existing `ops` mapping.

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
ops:
  chunked_cross_entropy: ascendc
```

Backward recomputes projections by default. The kernel selects tiles, traversal and transfers from the input geometry and device capacity. To reduce recomputation, optionally add a single setting alongside `ops`.

```yaml
cce:
  cache: 256MiB
```

- `recompute` is the default. Omitting the entire `cce` section has the same effect.
- A positive integer followed by `B`, `MiB` or `GiB` limits saved BF16 projections **per forward call**. Only complete padded slabs fit, up to half the vocabulary. A smaller allowance than one slab saves nothing. With two live calls, the example allows up to 512 MiB of projections per rank. Total training peaks include other allocations.
- `full` saves the entire padded BF16 projection when gradients are needed. Check available memory before enabling it.

Use `full` explicitly to save every logit. A byte budget retains at most half the vocabulary even when it could hold the entire projection.

```yaml
ops:
  chunked_cross_entropy: ascendc
cce:
  cache: full
```

With default tiling and no ignored labels, full caching takes `2 * B * ceil(S / 256) * 256 * ceil(V / 128) * 128` bytes per call. A single local sequence of length 4096 with V = 163840 retains 1.25 GiB. Backward reads the same projection. For TP use the local vocabulary width and the sequence length after gathering. With sequence parallelism, the wrapper uses ReduceScatter for the hidden gradient. The FSDP reduction dtype affects communication and its peak allocation outside CCE. Local tiling, cache dtype and accumulation precision remain unchanged.

Start with `recompute`. Use the local token count and the actual output weight `[V, H]` to estimate the benefit. Caching a fraction `f` of the vocabulary skips about that fraction of the backward reprojection. If all four matrix multiplications have equal cost, the combined matrix work of the head falls by about `f / 4`. Data movement also affects latency. For a single sequence with H=7168, V=163840, default tiling and no ignored labels, a 256 MiB budget stores 30720 columns (18.75%) at length 4096. At length 16384 it stores 5120 columns (3.125%). Full caching then costs 5 GiB per live graph. Allow extra space for gradients and temporary workspace.

**Choosing a budget with FSDP**

The projection remains live while `cce_grad` executes. After this node finishes an ordinary backward pass, autograd releases its saved reference. Using `retain_graph=True`, keeping external references or retaining other microbatches can extend memory occupancy. The allocator may reserve freed blocks, and stream dependencies can delay reuse.

Warm up with `recompute`. Measure the full training step peak and the CCE backward peak separately on every rank. If the peak occurs after release during gradient reduction or the optimizer update, the difference gives an initial estimate of room for one graph. Keep a margin for other allocations and fragmentation. With multiple graphs, account for projections still live during reduction. Recheck peak memory and latency with the actual reduction dtype, resharding policy and maximum concurrent microbatch count.

When migrating an experimental recipe, remove scheduling switches. Replace `store_logits: true` with `cache: full`. For bounded storage, divide `cache_bytes` by `max_live_graphs`, round down and include a unit. For example, 512 MiB shared across two calls becomes `cache: 256MiB`. Omit `cce` for a zero allowance. Old keys raise configuration errors.

For direct calls, `projection_cache` temporarily overrides the projection policy. When two calls can have live graphs simultaneously on a rank, the following example allows up to 256 MiB per call. Count live calls from the training schedule and keep checkpoint replay in the same context. The budget excludes workspace, parameters, gradients, allocator rounding and communication buffers. Use `projection_cache(store_logits=True)` without a positive byte budget for full storage.

```python
from hyper_parallel.components.ops import chunked_cross_entropy, ops, projection_cache

ops.set_backends({**ops.get_backends(), "chunked_cross_entropy": "ascendc"})
with projection_cache(cache_bytes=512 * 2**20, max_live_graphs=2):
    loss_sum = chunked_cross_entropy(hidden_states, aligned_targets, lm_head_weight)
    loss_sum.backward()
```

## Migrating operator configuration

GQA, MLA, V3.2 dense warm-up and V4.1 vision use `ops.attention`. Packed vision batches make a separate call per image to isolate their tokens. Packed text uses cumulative document ends. Callers retain control of explicitly supplied attention callbacks.

V3.2 and V4.1 share the following three keys. Remove `use_fused_ops` from CSA2. For the former `true` setting use the example below. For `false` set all three to `native`. Omitted keys use `auto`. V4.1 candidate selection stays in the module. Use `native` for TP, candidate pools and unsupported compression ratios.

```yaml
ops:
  dsa_indexer: cann
  deepseek_sparse_attention: cann
  dsa_indexer_kl: cann
```

Import `situ`, `situ_packed`, `block_attention_residuals` and `gated_residual` from `hyper_parallel.components.ops` and remove the per-call `backend` argument. Both SiTU layouts share `ops.situ`. Move `attention_residual_backend` (`attn_res_backend`) and `gated_residual_backend` (`gated_res_backend`) to `ops.block_attention_residuals` and `ops.gated_residual` respectively. Map `eager` or `torch` to `native` and `ascendc` or `cann` to `ascendc`. Omitted settings prefer AscendC on NPU.

SiTU uses ops-nn and both residual operators use ops-transformer. Install the forward and backward kernels for training. The AscendC backward kernel for block attention residuals requires `T >= 64` and `H >= 2048`. The gated residual mixer requires FP16 or BF16. For FP32 residual streams only the mixer runs in the autocast or down-projection dtype, returning FP32 outputs. Select `native` for full FP32 computation. See [dependencies and interfaces](../../hyper_parallel/components/functional/README.md#cann-dependencies-and-errors).

Move module `backend` and `conv_backend` settings to top-level `ops.gdn` or `ops.kda` and `ops.causal_conv1d`. Map `eager` to `native`, `triton` to `triton_ascend` and keep `ascendc`. Cross-rank state updates also require `state_backend: triton` or `state_backend: ascendc` on the module. Omit it for local and pure Ulysses execution. CP exchanges convolution history, trims the prefix at document boundaries and propagates its gradients. Qwen4 Exp builds the GDN module directly.

Attention entry points use the same full names as the module directories: `grouped_query_attention`, `multi_latent_attention` (including `multi_latent_attention_with_stats`), and `deepseek_sparse_attention_*`. The sparse attention configuration key is `deepseek_sparse_attention`, implemented in [`dsa/sparse_attention.py`](../../hyper_parallel/components/ops/impl/dsa/sparse_attention.py). Migrate configurations and entry points using `dsa_sparse_attention`, and entry points using `gqa_attention` or `mla_attention*`, to the corresponding new names.

### Backend requirements and limits

- `torch_grouped_mm` requires BF16 inputs, CUDA compute capability 8.0 or later, and PyTorch grouped matmul support. `sdpa` uses PyTorch's `scaled_dot_product_attention`. [Grouped matmul implementation](../../hyper_parallel/components/ops/impl/grouped_matmul.py) · [Attention implementations](../../hyper_parallel/components/ops/impl/attention.py)
- On NPU, `torch_npu`, `cann`, and `omni` require their corresponding extensions and operator symbols. Depending on the variant, `cann` uses `cann_ops_transformer`, `torch_npu`, or both. CANN/Omni mHC post uses FP16 or BF16 sublayer outputs and residuals, with FP32 mixing coefficients. Configure `mhc_post: native` explicitly for FP32 states: `auto` does not skip fused implementations based on dtype. `megagate` requires the standalone HyperMulticore native component, nonempty batched inputs, and `sqrtsoftplus` routing scores. [Installation guide](../installation.md) · [mHC post implementation](../../hyper_parallel/components/ops/impl/mhc_post.py) · [MoE routing implementation](../../hyper_parallel/components/ops/impl/moe_router.py)
- Omni requires both the `omni_training_custom_ops` Python extension and a matching training operator library. Source the training vendor environment before starting Python; importing the Python package alone does not verify the ACLNN library. mHC post requires per-stream hidden width in `[384, 24576]`. [Omni build and installation](../../hyper_parallel/components/modules/README.md#install-custom-operators)
- `triton_ascend` requires Triton-Ascend. Install FLA 0.6.0 and Triton-Ascend 3.6.0 or later. Short convolution uses FLA's `causal_conv1d`. GDN and KDA use FLA kernels for both local execution and distributed state updates. For these three families, `ascendc` requires the separate `fla_npu.ops.ascendc` extension, which installing FLA does not provide. [KDA dependencies](../../hyper_parallel/components/functional/_triton/kimi_delta_attention/KDA_README.md)
- Fused GDN requires chunk size 64, Q/K/V head dimension 128, BF16 Q/K/V/beta, and FP32 gate. Fused KDA requires chunk size 64, head dimension 128, BF16 Q/K/V, and `-5 <= lower_bound < 0`; Triton additionally requires BF16 gate/beta, while AscendC requires equal Q/K/V head counts. Fused short convolution requires nonempty inputs and dilation 1; AscendC additionally requires kernel width 2/3/4, channels divisible by 16, and matching FP16/BF16 input, weight, and optional bias dtypes. [GDN](../../hyper_parallel/components/ops/impl/gdn.py) · [KDA](../../hyper_parallel/components/ops/impl/kda.py) · [Short convolution](../../hyper_parallel/components/ops/impl/causal_conv1d.py)
- The public GDN, KDA, and short-convolution interfaces provide local zero-state computation. Existing CP wrappers continue to own recurrent state and convolution halos. [KDA context parallelism](kda_context_parallel.md) · [TND paths for GDN and KDA](linear_attention_tnd_cp.md)
- DeepSeek fused limits differ by variant. `compressed_banks/cann` requires BF16, D512, window 128, and TopK shapes accepted by the backend. A2/A3 requires compression ratio 4 with compressed TopK and does not support ratio 2 in this path. `absorbed_with_stats/cann` prefers torch-npu's `npu_sparse_flash_attention_grad`; older versions require the extension backward API. For both packed sparse and dense warm-up Indexer KL, CANN returns the fused loss and student gradients directly. The kernel floors probabilities at `1e-8` before taking logarithms for the loss, so the scalar can differ from native KL at very small probabilities. Gradients use the original softmax probabilities. [Sparse attention](../../hyper_parallel/components/ops/impl/dsa/sparse_attention.py) · [KL implementation](../../hyper_parallel/components/ops/impl/dsa/indexer_kl.py)
- `moe_token_unpermute` preserves the caller's route-weight precision. Native weighting and accumulation follow Torch dtype promotion and return the expert-state dtype; NPU receives the original weights. Cast explicitly with `weights.to(states.dtype)` before calling if weight rounding is required.

## Integrate OpSelect into a module

Import the operator from `hyper_parallel.components.ops` and call it directly in `forward`. The module continues to own its weights, projections, and checkpoint conversions. This snippet illustrates the migrated SwiGLU call:

```python
from hyper_parallel.components.ops import swiglu


def forward(self, x):
    gate_up = self.linear_fc1(x)
    return self.linear_fc2(swiglu(gate_up))
```

Legacy `functional.sinkhorn_knopps` and single-tensor RoPE helpers also read the process configuration. `use_fused_rotary_pos_emb` is accepted as a historical argument. Legacy interleaved RoPE keeps adjacent output pairs; the GQA/MLA BSND adapter returns half-bands. Standard RMSNorm restores the input dtype after normalization and affine scaling; offset and vision RMSNorm use `fp32_affine`, preserving parameter and checkpoint representations. Replace `functional.mhc_post(..., backend=...)` with `ops.set_backends({"mhc_post": ...})`.

## Set and inspect backends

Set the process configuration before model construction or compilation. Operators select their implementations from the actual inputs. [Configuration and query implementation](../../hyper_parallel/components/ops/factory.py)

| Interface | Behavior |
|------|------|
| `ops.set_backends(selections: Mapping[str, str]) -> None` | Replaces the complete process configuration and clears resolution caches and usage. Omitted families use `auto`. An empty mapping restores `auto` for every family. |
| `ops.get_backends() -> dict[str, str]` | Returns an independent copy of the explicit configuration. Omitted families have no key in the returned dictionary. |
| `ops.used_backends() -> tuple[tuple[str, str, str], ...]` | Returns deduplicated `(op, variant, backend)` triples successfully selected since the current configuration was set. Querying preserves the accumulated records. |

Invalid settings raise `ValueError` and preserve the active configuration, caches, and usage. The input mapping and returned configuration copy can be modified independently.

```python
import torch

from hyper_parallel.components.ops import ops, swiglu

ops.set_backends({"swiglu": "native"})
x = torch.randn(2, 8, requires_grad=True)
output = swiglu(x)
output.sum().backward()

print(ops.get_backends())    # {'swiglu': 'native'}
print(ops.used_backends())   # (('swiglu', 'standard', 'native'),)
```

Each `torchrun` worker calls `ops.set_backends(config.get("ops", {}))` during initialization. Keep one configuration throughout forward, backward, and activation recomputation. For sequential A/B runs, finish the current execution before setting the next configuration. All models in the process then use the new settings. Separate processes support concurrent runs with different configurations.

`torch.compile` guards the configuration captured by a graph, so calls after a configuration change specialize for the new settings. Recapture static CUDA/NPU graphs after changing settings.

## Use with third-party training frameworks

Configure each worker in Transformers, TorchTitan, or a custom training program. User-defined computation can call the public operators without wrapping the training loop. This CPU example exercises the standalone interface:

```python
import torch

from hyper_parallel.components.ops import ops, rms_norm

ops.set_backends({"rms_norm": "native"})
hidden_states = torch.randn(2, 8, requires_grad=True)
weight = torch.ones(8, requires_grad=True)
output = rms_norm(hidden_states, weight, eps=1e-6)
output.sum().backward()
print(ops.used_backends())
```

A third-party step-end callback can query `ops.used_backends()`. Check the actual implementations after the first backward and validate training separately.

## Register an operator family or backend

1. **Define the contract from the reference implementation.** Keep the contract and implementations together in a family module under `components/ops/impl/`. Standalone families use `<config_key>.py`; related families sharing layout and implementation logic may live in a domain package such as `dsa/`. `OpSpec` defines the configuration key independently of internal paths. Keep public parameter types in the domain package and export them through the ops package; functional/module callers must not import internal helpers. Use `Protocol` to describe the arguments, return values, and gradient behavior required by the reference implementation. Use `OpSpec` to name the family and variant. A family can have several variants. Bind kernel-specific arguments inside the implementation, such as the NPU group encoding for grouped matrix multiplication. [Grouped matmul contract and adapters](../../hyper_parallel/components/ops/impl/grouped_matmul.py)
2. **Register implementations.** Call `register_family` once with all variants, then use `register_impl` for each implementation of a variant. `load` is a zero-argument loader that can return a function, an object implementing `__call__`, or an `nn.Module`. An implementation can define its backward pass with `torch.autograd.Function`. The model owns trainable parameters and passes them to the operator. The registry does not accept tensor compatibility predicates. Public entries validate general contracts and selected implementations validate backend-specific inputs on every call; dtype and shape do not participate in backend selection or caching. Raise `ImplementationUnavailable` from the loader when an optional package or operator is missing so `auto` can check the next candidate. [Registry API](../../hyper_parallel/components/ops/registry.py) · [Dependency checks](../../hyper_parallel/components/ops/_dependency.py)
3. **Set the default order and export the call.** Add new families to `catalog.py`. Before the catalog is sealed, use `set_auto_order` in `auto_policy.py` to set the order for each variant and device. Define the public function explicitly in the family file, then import it in `ops/__init__.py` and add it to `__all__`. Registration manages backend contracts and implementations; it does not generate public functions. Reuse the existing function when adding a backend for an existing variant. [Package entry point](../../hyper_parallel/components/ops/__init__.py) · [Automatic selection policy](../../hyper_parallel/components/ops/auto_policy.py)
4. **Verify forward results, gradients, and selection.** Compare the fused and reference implementations with identical inputs across relevant dtypes, layouts, and boundary cases. Call the operator through a model module to verify the configured backend and first-step report.

`impl/swiglu.py` registers two variants for the SwiGLU family. These excerpts show the contract, implementation registration, default order, and package export for `standard`. [Full SwiGLU registration](../../hyper_parallel/components/ops/impl/swiglu.py)

```python
# Contract in impl/swiglu.py
class SwiGLUFn(Protocol):
    """Split packed Gate/Up and compute SiLU(Gate) * Up; callers own projections."""

    def __call__(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Split the gate and up inputs evenly along dim and return SiLU(gate) * up.

        Args:
            x: Packed gate/up projections with an even size along dim.
            dim: Axis containing the packed projection halves.

        Returns:
            Activated states with the split dimension halved.
        """

SWIGLU = OpSpec[SwiGLUFn](config_key="swiglu")

# Public dispatcher in impl/swiglu.py (full docstring omitted here)
def swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Split packed projections and compute SiLU(gate) * up."""
    operation = _select_for_call(SWIGLU, device=x.device)
    return operation(x, dim)

# Registration function in impl/swiglu.py
registry.register_family("swiglu", specs=(SWIGLU, SWIGLU_CLAMPED))
registry.register_impl(SWIGLU, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
registry.register_impl(SWIGLU, name="torch_npu", devices=("npu",), load=_load_npu)
# The same function registers the SWIGLU_CLAMPED implementations.

# auto_policy.py
registry.set_auto_order(SWIGLU, device="npu", candidates=("torch_npu",))
registry.set_auto_order(SWIGLU, device="cuda", candidates=("native",))
registry.set_auto_order(SWIGLU, device="cpu", candidates=("native",))

# Explicit export in ops/__init__.py
from .impl.swiglu import swiglu

# Call sites
from hyper_parallel.components.ops import swiglu
```

Protocols describe backend parameters, return values and implementation semantics. Public functions maintain complete type annotations and Google-style docstrings covering algorithms, public arguments, shapes, layouts, precision and outputs. Their signatures can differ: for example, public attention accepts a module while its backend contract accepts resolved causal and scaling settings.

Protocols express backend type contracts; there is currently no mandatory static type-checking gate. Registry and selector callable checks do not validate full signatures, tensor shapes or gradients. Public argument checks and contract tests validate those requirements.

Public functions call `factory._select_for_call(spec, device=execution_device)`. The operator chooses its execution device explicitly, for example from states or queries, regardless of the first argument's position or type. The cache key contains only family, variant, configured selection and the complete device. No tensor, dtype, shape or blocked-candidate signature is cached. Input validation remains active inside implementations on every invocation, including cache hits. `registry.py` owns the shared registry and `catalog.py` assembles it; the selector does not import the catalog.

IDE completion, parameter hints, navigation and documentation come directly from public function source and explicit imports in `ops/__init__.py`. When adding or removing an interface, update the family file, package imports and `__all__`, then run public API and affected operator tests. The package retains its `py.typed` marker. There is no generated `.pyi` or interface generation step in builds or CI.

### Migrated MoE call sites

Local, EP and MoonEP GroupedExperts stages use public ops for grouped matrix multiplication and token routing.
SharedExpert SwiGLU and MegaGate's `deepseek_v41` router also read the process configuration while retaining
parameter ownership and checkpoint keys. Replace the removed functional grouped matmul, NPU grouped SwiGLU
and token routing wrappers with `components.ops`. Permutation returns `(states, order, slot_positions)`
with int64 maps; restoration requires `[tokens, top_k]` probabilities. Maps can cross backend boundaries.
The public grouped matmul contract is bias-free and uses cumulative group ends. The specialized NPU bridge
for bias, `main_grad` and other grouping modes remains internal to ops. The legacy EP executor retains
`use_grouped_gemm` as an algorithm choice between per-expert and whole-group computation; its fused routing
switch has been removed. For MegaGate modules with non-sqrtsoftplus scores or empty inputs, select
`moe_router: native` explicitly. Execution errors do not trigger fallback. Quantized experts and MegaMoE
retain their own implementations.
