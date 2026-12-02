# Low-Precision FSDP2

This proposal combines low-precision forward and backward computation with FSDP2 weight all-gather
and FP32 optimizer state. The Q3 scope is the frozen DeepSeek-V3 16B architecture on Ascend A5 with
PyTorch and `torch_npu`. The broader FSDP2 FP8 weight communication work is tracked separately.
[Design RFC #645](https://github.com/mindspore-ai/hyper-parallel/issues/645),
[original GitCode issue #329](https://gitcode.com/mindspore/hyper-parallel/issues/329),
[broader RFC #1165](https://github.com/mindspore-ai/hyper-parallel/issues/1165)

## Scope and precision boundary

Build the 16B model from `DeepseekV3Config` with random initialization. The frozen variant has 28 layers
with one initial dense layer, hidden size 2,048, dense and expert intermediate sizes 10,944 and 1,408,
64 routed and two shared experts, top-k 6, `q_lora_rank=null`, and `kv_lora_rank=3072`. Validate the
layer types, projection shapes, expert counts, and parameter count against the source specification.
[Full model overrides](https://github.com/mindspore-ai/hyper-parallel/issues/645)

| Precision | Target |
| --- | --- |
| MXFP8 or HiF8 | Dense FFN and shared-expert `gate_proj`, `up_proj`, and `down_proj` |
| MXFP8 or HiF8 | Routed expert `gate_up_proj` (`[E, 2F, H]`) and `down_proj` (`[E, H, F]`) |
| MXFP8 or HiF8 | MLA `q_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, and `o_proj` |
| BF16 or FP32 | Embedding, LM head, router, normalization, and core attention including QK, softmax, PV, and RoPE |

MLA projections use exact `nn.Linear` types and explicit FQN patterns. A model with a query LoRA rank
would select `q_a_proj` and `q_b_proj` in place of `q_proj`. Reject broad attention selectors such as
`self_attn.*_proj`. The DeepSeek-V3 report establishes the high-precision attention boundary.
Megatron-LM's Linear projections and independent attention precision flags inform the proposed
projection boundary. [DeepSeek-V3 report §3.3.1](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS1),
[MLA layer spec](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/models/gpt/gpt_layer_specs.py),
[Transformer Engine backend](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/extensions/transformer_engine_spec_provider.py),
[MLA implementation](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_latent_attention.py),
[attention precision flags](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_config.py)

Q3 requires `TP=CP=EP=PP=1`, FSDP2 with `comm_fusion=false`, FP32 AdamW state, DCP, and activation
checkpointing set to `off` or `full`. Deferred work includes other formats, low-precision gradient
communication, All-to-All, custom or fused compute paths, Precision Observer, and `torch.compile`.

## Proposed Trainer API

`HyperAutoModelForCausalLM.from_hf_config(config_name_or_path, config_overrides=..., torch_dtype=...)`
initializes from the HF configuration and defaults to BF16. `LowPrecisionConfig` defaults to disabled
and resolves a read-only `LowPrecisionPolicy`. It accepts `mxfp8_e4m3` with `mx_block` or `hif8` with
`current`. These fields select the recipe. `plan_overrides` selects the target modules.

```yaml
low_precision:
  enabled: true
  format: mxfp8_e4m3
  scaling: mx_block

fsdp_config:
  dp_shard_size: 8
  reshard_after_forward: true
  comm_fusion: false
  fallback_to_unsharded: false

plan_overrides:
  - match:
      - "model.layers.0.mlp.*_proj"
      - "model.layers.*.mlp.shared_experts.*_proj"
      - "model.layers.*.self_attn.q_proj"
      - "model.layers.*.self_attn.kv_a_proj_with_mqa"
      - "model.layers.*.self_attn.kv_b_proj"
      - "model.layers.*.self_attn.o_proj"
    when: low_precision
    module_type: torch.nn.Linear
    exact_type: true
    replace_module:
      _target_: hyper_models.components.training.low_precision.modules.linear.replace_low_precision_linear
  - match: "model.layers.*.mlp.experts"
    when: low_precision
    module_type: transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3Experts
    exact_type: true
    replace_module:
      _target_: hyper_models.components.models.adapters.deepseek_v3.low_precision.replace_deepseek_v3_low_precision_experts
```

Compile the replacement plan on the meta model by module identity. Require exact source types and
reject zero matches and conflicting rules. Both factories take the source module, FQN, and policy.
`LowPrecisionLinear` adopts the original weight and bias, and `DeepseekV3LowPrecisionExperts` adopts the
packed weights and preserves weighted top-k aggregation. Validate all replacements before installing them
atomically, preserving FQNs, forward signatures, parameter and buffer names, sharing, `requires_grad`, and
state-dict keys. Bias stays in BF16 or FP32. A disabled policy skips replacement and NPU capability checks.

```mermaid
flowchart TD
    HF["HF config and model overrides"] --> META["Build the HF module tree on meta"]
    META --> PLAN["Compile and validate the replacement plan"]
    RULES["Plan overrides with explicit types and FQNs"] --> PLAN
    PLAN --> INIT["Materialize and initialize HF parameters"]
    INIT --> REPLACE["Install Linear and grouped expert replacements"]
    POLICY["Read-only policy and format recipe"] --> REPLACE
    REPLACE --> FINAL["Finalize quantized weight storage"]
    FINAL --> FSDP["Apply sharding and FSDP2"]
    FSDP --> STATE["Set up recompute, FP32 masters, AdamW, and DCP"]
```

## Compute and weight formats

`LowPrecisionRecipe.quantizer(role)` binds a quantizer for each input, weight, or gradient role.
`quantize(tensor, orientation=..., group_list=...)` and `QuantizedWeightTensor.select(orientation)`
produce a `QuantizedOperand` carrying data, scale, logical dtype, format, and orientation.
`low_precision_matmul` and `low_precision_grouped_matmul` consume operands with `NN`, `NT`, or `TN`
layout and produce BF16 outputs for this recipe. Grouped MM receives the expert group list.

| Compute | Activation or gradient orientation | Weight orientation | Roles |
| --- | --- | --- | --- |
| Forward | Row | Dense row, Grouped column | `INPUT_FWD`, `WEIGHT_FWD` |
| Input gradient | Row | Dense column, Grouped row | `GRAD_OUTPUT`, `WEIGHT_BWD` |
| Weight gradient | Kernel-specific row or column views of the saved input and output gradient | — | `INPUT_BWD`, `GRAD_OUTPUT` |

| Format | Physical storage and scaling |
| --- | --- |
| MXFP8 E4M3 | Row and column data and E8M0 scale pairs. Quantize activations and gradients dynamically in `1×32` or `32×1` blocks. Both weight orientations derive from the FP32 master. |
| HiF8 current | One `torch_npu.hifloat8` data tensor and one FP32 scale tensor. Use a scalar for Dense and one scale per expert for Grouped. Layout and transpose select views of the same data. |

For HiF8, compute `scale = amax / format_max` from the current operand when amax is positive and finite,
and use `1.0` otherwise. The recipe uses maxima of `15.0` for inputs and weights and `224.0` for gradients.
Delayed scaling would add role-specific amax history, update timing, and checkpoint state.

Validate device and backend capabilities at startup, including dynamic and dual-axis MX quantization,
E4M3/E8M0 kernels, and HiF8 current and explicit-scale quantization with FP32 scales. Surface
unsupported shapes, operators, and kernel failures as errors.

## FSDP2 gather and training state

The proposed `FSDPGatherContext` carries `phase`, `reshard_after_forward`, and `param_fqn`.
`fsdp_pre_all_gather(context)` returns an ordered tuple of physical tensors and serializable metadata.
FSDP gathers each tensor and passes metadata through to `fsdp_post_all_gather(outputs, metadata, out=None)`,
which validates count, shape, dtype, and order and rebuilds the logical weight, optionally into `out`.
Ordinary tensors take the standard FSDP path.

| MXFP8 phase | Reshard after forward | Dense data and scale | Grouped data and scale |
| --- | --- | --- | --- |
| Forward | Yes | Row | Column |
| Forward | No | Row and column | Row and column |
| Backward | Either | Both available | Both available |

Align MXFP8 shard boundaries to scale tiles. A Dense shard requires `M_local % 64 == 0`. For
`[E_local, D1, D2]` Grouped weights, require `(E_local * D1) % 64 == 0`. Gather the original geometry
without padding. With incompatible geometry, report the FQN and shape. `fallback_to_unsharded=true`
permits replication while keeping the selected low-precision computation.

HiF8 gathers the same data and scale in both phases. Dense refresh reduces local FP32-master amax values
with MAX across the FSDP group before quantizing. The post-hook checks rank agreement and folds replicated
scales into one scalar. Grouped shards consist of whole experts. Gather `data[E_local, ...]` and
`scale[E_local]` in matching expert order. The local compute shard persists across micro-batches. Full
gathered tensors follow the FSDP unshard window and reshard policy.

```mermaid
sequenceDiagram
    participant Trainer
    participant FSDP as FSDP2
    participant Compute as Autograd and format kernels
    participant AdamW
    Trainer->>FSDP: Start forward or recompute
    FSDP-->>Compute: Supply unsharded weight
    Compute->>Compute: Quantize input and run forward MM or GMM
    Trainer->>FSDP: Start backward
    FSDP-->>Compute: Supply backward weight layouts
    Compute->>Compute: Quantize operands and compute input and weight gradients
    Compute->>FSDP: Reduce-scatter gradients
    Trainer->>AdamW: Update FP32 masters and moments at the accumulation boundary
    opt Successful optimizer step
        AdamW->>Compute: Refresh each local quantized weight once
    end
```

Initialize each FP32 master from the original high-precision shard before releasing initialization storage.
AdamW consumes BF16 or FP32 reduce-scattered gradients and updates FP32 masters and FP32 moments.
Publish derived data and scales together through `refresh_from_master(master_shard)` after a successful
update. Micro-steps, recompute, `zero_grad()`, and skipped or failed steps reuse the existing version.

DCP saves logical BF16 weights under the original HF keys and stores FP32 masters, FP32 `exp_avg` and
`exp_avg_sq`, and the step in optimizer state. On restore, rebuild quantized weights from the masters
before the first forward. Checkpoints exclude the derived wrappers, data, and scales.

## Blocking Q3 acceptance

Use eight Ascend A5 devices on one host with 96 GiB per device, the frozen 16B model, seed 2026, and
identical batch order. The main BF16, MXFP8, and HiF8 comparison uses `reshard_after_forward=true`,
recompute off, and one micro-batch per update. Capture the revision, CANN, PyTorch and torch_npu versions,
complete YAMLs, and replacement, kernel, and gather traces. Smaller models provide diagnostic evidence.

| Gate | Required result |
| --- | --- |
| Q3-01 · BF16 baseline | Run at least 20 steps with finite loss and gradient norm. Save, restore, and continue for five steps. |
| Q3-02 and Q3-03 · Both FP8 formats | Run at least 20 steps per format. Trace forward, dgrad, and wgrad in both Dense MM and expert GMM with zero high-precision GEMM fallbacks. Require finite metrics and verify positive, finite HiF8 FP32 scales against the formula. |
| Q3-04 · Precision boundary | Verify every selected Dense, shared, routed, and MLA projection target and trace BF16 or FP32 in the excluded modules. |
| Q3-05 and Q3-06 · Gather | Run five steps per format and reshard setting. Check MXFP8 orientations and post-hook shape and dtype. Check equal HiF8 Dense scales, Grouped expert order, and phase-independent data and scale. |
| Q3-07 · Gradient accumulation | Run five optimizer steps per format with multiple micro-batches. Count one refresh per weight per successful update and zero on micro-steps or skipped updates. |
| Q3-08 · Full recompute | Run five steps per format. Require finite loss and gradients, reuse of persistent weights, and zero extra refreshes. |
| Q3-09 · DCP resume | Compare continuous `N+5` steps with a fresh Trainer restored at step `N` and run for five more steps. Check original keys, FP32 optimizer state and step, rebuilt compute weights, and first resumed loss. |
| Q3-10 · Failures and replication | Exercise invalid topology, format, scope, capability, and sharding. Check diagnostic fields, FQNs, shapes, or APIs and verify the explicit replication path retains FP8 compute. |
| Q3-11 · Performance | Each FP8 format must reach at least BF16 steady tokens/s and at most BF16 mean step time. Compare at least 20 consecutive optimizer steps after warmup with equal effective tokens and profiling disabled. |

Compare stand-alone outputs and input and weight gradients against BF16 with maximum absolute error,
MSE, NRMSE, cosine similarity, and nonfinite counts. Check empty experts and uneven token counts, then
compare fixed-seed single-layer gradients and the 16B loss and gradient-norm curves. Set numerical and
resume tolerances from A5 measurements before release. Q3-09 is pending a numerical tolerance.

For the timed comparison, fix the model, data, sequence length, micro and global batch size,
accumulation, sharding, reshard, and recompute. Record raw step timings, per-device and global peak
memory, and the effects of reshard and recompute.
Profile quantization, MM/GMM, all-gather, and reduce-scatter in separate runs. Peak memory is a reporting
metric. Unintended fallbacks, duplicate quantization or gathers, and unreleased caches block acceptance.
[Q3 scope review](https://github.com/mindspore-ai/hyper-parallel/issues/645#issuecomment-5677841981)

## Master implementation

At verified master `e1b3c06c`, the `hyper_parallel` package provides HF config and meta construction
through AutoModel, Model Plan/Apply, named dtype schemes, MM/GMM strategies, FSDP2, and DCP.
The dedicated `from_hf_config()` API, phase-aware gather hooks, FP32 master refresh and DCP wiring, and
the eight-device Q3 tests above belong to the proposal. [Verified master](https://github.com/mindspore-ai/hyper-parallel/commit/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8),
[AutoModel](../../../hyper_parallel/models/_transformers/auto_model.py),
[replacement planner](../../../hyper_parallel/models/replacement.py),
[quantization components](../../../hyper_parallel/components/quantization),
[FSDP API](../../../hyper_parallel/core/fully_shard/api.py),
[DCP](../../../hyper_parallel/core/distributed_checkpoint/__init__.py)

Existing tests and single-device QAT runs provide component evidence for the compute strategies.
[Quantization tests](../../../tests/ut/components/quantization), [Quantization-Aware Training](quantization-aware-training.md)
