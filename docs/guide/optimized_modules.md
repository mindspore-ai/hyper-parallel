# YAML Configuration for Optimized Modules

**English** | [简体中文](optimized_modules.zh.md)

`optimized_modules` is stored on the Transformers model config. Set each option under its module group. [Option definitions](../../hyper_parallel/components/modules/config.py)

## 1. Where to set the YAML options

The examples below show where to set the same options for two model construction entry points.

### AutoModel entry point

When using `HyperAutoModelForCausalLM.from_pretrained`, put `optimized_modules` under `model.config_overrides`.

```yaml
model:
  config_overrides:
    optimized_modules:
      shared_expert:
        activation_dtype: float32
      grouped_experts:
        activation_dtype: float32
```

### Model builder entry point

When the model builder accepts `optimized_modules` directly, put it under `model`.

```yaml
model:
  optimized_modules:
    shared_expert:
      activation_dtype: float32
    grouped_experts:
      activation_dtype: float32
```

## 2. Option reference

For each option, the root model config takes precedence, including values of `false` and `0`. If the root config omits the option or sets it to `null`, HyperParallel looks for the first non-`null` value in the current module's config and then its parent configs, starting with the nearest parent. If none is set, the default comes from `OptimizedModulesConfig`.

### SharedExpert

- `preserve_source_layout` controls whether the expert keeps separate `gate_proj`, `up_proj`, and `down_proj` projections. Set it to `true` for separate projections or `false` for packed projections. The default is `null`, which follows the SharedExpert construction rules.
- `swiglu_limit` sets the clipping threshold before activation. A positive value caps the gate at the threshold and clamps the up projection output to the range from the negative threshold to the positive threshold. A finite nonpositive value disables clipping. The default is `null`, which takes the value from the source layer or model config.
- `activation_dtype` sets the SwiGLU compute precision. Use `input` for the input dtype or `float32` for FP32. The default is `null`, which follows the SharedExpert precision rules. The activation result is cast back to the input dtype before the down projection.

### GroupedExperts

- `activation_dtype` sets the SwiGLU compute precision when standard GroupedExperts adopts a packed expert layer. Allowed values are `input` and `float32`. The default of `null` leaves the adoption path at its default of `input`. Clipping uses FP32 when enabled. Direct construction reads the setting from `GroupedExpertsConfig.activation_dtype`.

### Gate

- `implementation` selects the router implementation. The default is `local`, which uses `GateModule`. Set it to `mega` to use the fused `MegaGateModule` implementation.

### ScoreCorrectedTopKRouter

- `source_contract` selects the return values expected by the caller. The default is `ids_weights`, which returns `(indices, weights)`. `logits_weights_ids` returns `(logits, weights, indices)`. Choose the value that matches how the caller unpacks the result.

### PipelinedMhc

- `shifted` enables the shifted interface. The default is `false`, which uses `PipelinedMhcModule`. When enabled, the same boundary updates the residual from the preceding sublayer and computes the coefficients and normalized input for the next sublayer.
- `megakernel` selects the fused NPU implementation of the shifted interface. The default is `false`. Setting it to `true` requires `shifted: true` and selects `MegaShiftedPipelinedMhcModule`.
- `token_tile` sets the number of token rows processed per tile by the fused NPU kernel. It takes a positive integer and defaults to `32`.

### MegaMhc

- `backend` selects the MegaMhc backend. The default is `torch`, which uses `MegaMhcModule`. Set it to `fused` to use `FusedMegaMhcModule` with the HyperMulticore fused kernel.
