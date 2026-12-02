# Quantization-Aware Training

Quantization-aware training (QAT) exposes the model to quantization error during training while the
optimizer updates the live high-precision weights. A Trainer plan selects a dtype scheme for each
targeted dense Linear or packed MoE expert module.
[QAT RFC #1170 and source class diagram](https://github.com/mindspore-ai/hyper-parallel/issues/1170),
[earlier design #971](https://github.com/mindspore-ai/hyper-parallel/issues/971)

## Compute strategies

| Scheme | Weight / activation formats | Targets | Forward computation |
| --- | --- | --- | --- |
| MXFP8 W8A8 | `mxfp8` / `mxfp8` | Linear and experts | Quantize both operands to MXFP8 and run MXFP8 MM or grouped MM (GMM). |
| Native W4A8 | `mxfp4` / `mxfp8` | Experts | Pass packed MXFP4 weight data and scales with MXFP8 activations to native W4A8 GMM. |
| Fake W4A8 | `mxfp4` / `mxfp8` with `is_fake_quantize: true` | Experts | Quantize weights to MXFP4, then convert to MXFP8 data and scales for device MXFP8 GMM. The weights retain the FP4 quantization error. |
| HiFloat8 W8A8 | `hif8` / `hif8` | Linear and experts | Use dedicated HiFloat8 quantization and MM or GMM. |

MX schemes require Block32, the default, and matrix dimensions aligned to the block. Fake W4A8
also requires at least one matrix dimension divisible by 64 on each packed expert weight for
CANN's MXFP4-to-MXFP8 conversion. HiFloat8 uses its own scale granularity. The gated expert path
requires `TP=CP=EP=PP=1`. Reject invalid format pairs, dense W4A8, unsupported MX blocks, incompatible
types and shapes, and unavailable operators. Cross-family schemes, HiFloat4, and fake HiFloat QAT
are outside the compute contract.
[Dense strategy factory](../../../hyper_parallel/components/quantization/functional/linear_strategy_factory.py),
[grouped strategy factory](../../../hyper_parallel/components/quantization/functional/strategy_factory.py)

## Configuration and replacement

`training.low_precision.enabled` defaults to `false`. It controls rules with `when: low_precision`.
`LowPrecisionConfig` resolves each named `LowPrecisionDtypeScheme` from the rule's
`low_precision_dtype_scheme` or `default_dtype_scheme`. With a named catalog, an applicable rule
requires one of those selections. `match` targets fully qualified module names, and `source_type`
with `exact_type: true` enforces source type identity. Modules outside the selected rules use their
original implementation. An active rule whose pattern matches no compatible module raises an error.
[Dtype configuration](../../../hyper_parallel/components/quantization/config.py),
[plan configuration](../../../hyper_parallel/trainer/config/parallelism.py),
[replacement planner](../../../hyper_parallel/models/replacement.py)

The example enables MXFP8 for dense projections and fake W4A8 for packed experts. It uses the
nested replacement schema from verified master `e1b3c06c`. The source RFC records the earlier
flattened syntax and uses a compatibility adapter that re-exports the same factories.
[Verified master](https://github.com/mindspore-ai/hyper-parallel/commit/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8),
[shared factories](../../../hyper_parallel/components/quantization/modules/replacement.py),
[compatibility imports](../../../hyper_parallel/models/deepseek_v3/adapter/conversion/module_replacement.py)

```yaml
training:
  low_precision:
    enabled: true
    dtype_schemes:
      dense_mxfp8:
        weight_format: mxfp8
        act_format: mxfp8
        block_size: 32
      experts_fake_w4a8:
        weight_format: mxfp4
        act_format: mxfp8
        block_size: 32
        is_fake_quantize: true

plan_overrides:
  - match: "model.layers.*.mlp.*_proj"
    when: low_precision
    low_precision_dtype_scheme: dense_mxfp8
    replace:
      kind: module
      source_type: torch.nn.Linear
      exact_type: true
      implementation:
        _target_: hyper_parallel.components.quantization.modules.replacement.replace_linear
  - match: "model.layers.*.mlp.experts"
    when: low_precision
    low_precision_dtype_scheme: experts_fake_w4a8
    replace:
      kind: module
      source_type: transformers.models.deepseek_v32.modeling_deepseek_v32.DeepseekV32Experts
      exact_type: true
      implementation:
        _target_: hyper_parallel.components.quantization.modules.replacement.replace_grouped_experts
```

```mermaid
flowchart TD
    YAML["Trainer YAML and named dtype schemes"] --> PLAN["Resolve schemes and compile the replacement plan"]
    PLAN -->|replace_linear| LINEAR["LowPrecisionLinear with a Linear strategy"]
    PLAN -->|replace_grouped_experts| EXPERTS["GroupedExperts with a grouped strategy"]
    LINEAR --> MM["Quantize operands and run the format-specific MM"]
    EXPERTS --> GMM["Quantize operands and run both expert GMMs"]
    MM --> GRAD["Compute input and main-weight gradients"]
    GMM --> GRAD
    GRAD --> OPT["Optimizer updates the live main weights"]
```

The factories preserve live parameter identities and training state. Linear uses the source 2D
weight and optional bias. The expert path adopts registered 3D `gate_up_proj` and `down_proj`
weights, uses expert token grouping for both GMMs, and preserves weighted top-k aggregation.
Autograd saves the physical quantized tensors used in backward. The lifetime contract covers repeated
first-order backward with a retained graph, activation checkpointing, and saved-tensor offload.
[Expert module](../../../hyper_parallel/components/quantization/modules/grouped_experts.py),
[saved-tensor tests](../../../tests/ut/components/quantization/test_saved_quantized.py)

At the verified master revision, the gated factories support every scheme in the table. The Linear
Family also accepts named MXFP8 and HiFloat8 schemes through `replace.implementation`. The original
expert Family registers MXFP8 and both W4A8 variants. Select the gated expert factory for HiFloat8.
The qualified Family target and the standard-SwiGLU EP extension are documented with the fused path.
[Linear Family](../../../hyper_parallel/components/modules/linear/linear_family.py),
[original expert Family](../../../hyper_parallel/components/modules/grouped_experts.py),
[Fused MXFP8 for Grouped Experts](fused-mxfp8-grouped-experts.md)

## Reported validation

The targeted suite reported **44 tests and 146 subtests passed**. It covered configuration and type
checks, strategy dispatch and gradients, live weight updates, empty expert inputs, and quantized
tensor lifetime, including explicit rejection of double backward.
[Quantization tests](../../../tests/ut/components/quantization)

The training runs used one Ascend 950PR device, CANN 9.2.0, and Python 3.10. Each ran a cropped
DeepSeek V3.2 with up to 8,192 Dolly-15K records, sequence length 128, global and micro-batch sizes
of 8, and seed 42. Every configuration completed 100 optimizer steps with logs every ten steps.
The BF16 control used the original modules with low precision disabled.
[Training results](https://github.com/mindspore-ai/hyper-parallel/issues/1170)

| Scenario | Step 100 loss | Mean logged step time, steps 20–100 (ms) | Peak allocated / reserved (GB) |
| --- | ---: | ---: | ---: |
| BF16 control | 5.26274 | 41.601 | 0.111719 / 0.175781 |
| Mixed HiFloat8 | 5.26544 | 44.139 | 0.104708 / 0.164062 |
| Linear MXFP8 | 5.26341 | 43.023 | 0.104786 / 0.164062 |
| Expert MXFP8 | 5.26426 | 31.963 | 0.104883 / 0.164062 |
| Mixed MXFP8 | 5.26140 | 43.541 | 0.104785 / 0.164062 |
| Native W4A8 experts | 5.26802 | 38.013 | 0.104883 / 0.164062 |
| Fake W4A8 experts | 5.26572 | 39.854 | 0.104883 / 0.164062 |
| Linear HiFloat8 | 5.26492 | 43.330 | 0.104709 / 0.164062 |
| Expert HiFloat8 | 5.26320 | 36.178 | 0.104883 / 0.164062 |

## Functional acceptance

The proposed single-device smoke test runs each supported Linear, expert, and mixed configuration
for 1,000 optimizer steps. Verify the selected replacement and scheme, finite loss and gradient
norm, and normal exit. Record step time, tokens/s, and peak allocated and reserved memory.
Check the omitted or disabled switch, explicit scheme selection, and rejection of unsupported
formats, misalignment, and active model-parallel axes for the gated expert path. For fake W4A8,
the CANN `mx_to_block_mx_quant` JIT build needs `ninja` on `PATH`.

Pretraining quality, full-model coverage, CSA2 QAT, and low-precision communication across parallel
axes require separate validation. [Acceptance plan](https://github.com/mindspore-ai/hyper-parallel/issues/1170)
