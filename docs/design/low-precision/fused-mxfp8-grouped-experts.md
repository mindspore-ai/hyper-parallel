# Fused MXFP8 Grouped Experts

Fuse SwiGLU and MXFP8 quantization between two grouped matrix multiplications (GMMs) to reduce
operator launches and intermediate tensor traffic on Ascend A5 with PyTorch.
[Design RFC #1168](https://github.com/mindspore-ai/hyper-parallel/issues/1168),
[low-precision roadmap #1158](https://github.com/mindspore-ai/hyper-parallel/issues/1158)

## Expert computation

```mermaid
flowchart TD
    INPUT["Expert-major tokens and counts"] --> GMM1["Quantize input and run MXFP8 Gate/Up GMM"]
    GMM1 --> MODE{"Fused variant?"}
    MODE -->|Separate| SWIGLU["SwiGLU then MXFP8 quantization"]
    MODE -->|Fused| FUSED["Fused SwiGLU and MXFP8 quantization"]
    SWIGLU --> GMM2["MXFP8 Down GMM"]
    FUSED --> GMM2
    GMM2 --> ROUTE["Apply routing weights once and combine outputs"]
```

The standard SwiGLU variants require bias-free, 3D packed weights. With `E` local experts, hidden size
`H`, and intermediate size `I`, persistent Gate/Up and Down weights use `[E, H, 2I]` and `[E, I, H]`.
Differentiable transposes supply the views required by each GMM. Both `H` and `I` must be divisible by 32.
An incompatible shape raises `ValueError` at replacement with the module FQN. Expert token counts can
be zero or unaligned. `forward_expert_major(x, counts, scores=None)` returns expert-major output for
the original routing pipeline. [Standard expert variants](../../../hyper_parallel/components/modules/mxfp8_grouped_swiglu.py)

Fused backward combines the SwiGLU derivative and gradient quantization after the Down GMM backward.
Autograd saves the physical quantized data and scale tensors for input and weight gradients.
Replacement reuses Parameters already in the target layout, including meta Parameters. Converted
weights preserve dtype, device, and `requires_grad`. Eager conversion copies the transposed values
and meta conversion leaves population to the normal load or initialization path.
[Weight conversion](../../../hyper_parallel/components/modules/grouped_experts.py),
[NPU operator wrapper](../../../hyper_parallel/components/quantization/ops/npu_mxfp8.py)

## Module selection and expert parallelism

Use `use_mxfp8: true` to select `MXFP8GroupedSwiGLU` and `fused: true` to choose
`FusedMXFP8GroupedSwiGLU`. Both selectors are strict Booleans and default to `false`, which selects
the baseline. `use_fused_mxfp8` is an alias for `fused`. In Boolean selection, requesting fusion with
MXFP8 disabled is an error. Module Family selects the variant before replacement.
[Module Family RFC #793](https://github.com/mindspore-ai/hyper-parallel/issues/793),
[unified replacement RFC #1126](https://github.com/mindspore-ai/hyper-parallel/issues/1126)

At verified master `e1b3c06c`, use the fully qualified `hyper_parallel.components.modules.grouped_experts.GroupedExperts`
target shown below. The package-level `hyper_parallel.components.modules.GroupedExperts` export
selects the staged family with its own `megakernel` and `moonep` selectors.
[Verified master](https://github.com/mindspore-ai/hyper-parallel/commit/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8),
[public exports](../../../hyper_parallel/components/modules/__init__.py),
[staged family](../../../hyper_parallel/components/modules/moe/grouped_experts/grouped_experts_family.py)

```yaml
plan_overrides:
  - match: "model.layers.*.mlp.experts"
    replace:
      kind: module
      source_type: transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeExperts
      implementation:
        _target_: hyper_parallel.components.modules.grouped_experts.GroupedExperts
        use_mxfp8: true
        fused: true
  - match: "*.mlp.forward"
    when: ep
    region_dispatch: false
    replace:
      kind: method
      implementation:
        _target_: hyper_parallel.models.qwen3_moe.adapter.distributed.expert_parallel.qwen3moe_ep_compute_fn
        use_grouped_gemm: true
```

The base path uses `TP=CP=EP=PP=1`. The grouped EP extension was validated at `EP=2` with
`TP=CP=PP=1`. Set `accelerator.ep_size: 2` to exercise the EP rule in the example. For either MXFP8
variant the binder requires an explicit `use_grouped_gemm: true`. An omitted or false value raises
`ValueError` before installing the expert forward because eager `F.linear` expects a different
weight layout. [Base implementation #1214](https://github.com/mindspore-ai/hyper-parallel/pull/1214),
[EP extension #1314](https://github.com/mindspore-ai/hyper-parallel/pull/1314),
[merged EP contract](https://github.com/mindspore-ai/hyper-parallel/issues/1168#issuecomment-6740141610),
[EP test fixture](../../../tests/torch/expert_parallel/_test_family_mxfp8_ep.py)

## Reported accuracy and performance

The base results use pre-merge revision `4dd71641`. The source reports 91 CPU tests, 207 subtests,
and all six A5 checks passed. The A5 checks exercised actual `float8_e4m3fn` GMM operands, recompute,
`save_on_cpu`, and repeated first-order backward.
[Base merge snapshot](https://github.com/mindspore-ai/hyper-parallel/commit/acf4bf5d1dd5f956693a7201520e4248aebf5821),
[single-device test](../../../tests/torch/expert_parallel/_test_family_mxfp8_local.py)

In the ten-step TinyMoE run, the three variants shared initial weights, 40 tokens, fixed routes
(top-k 2), and SGD at 0.1. The fixture used `E=4`, `H=128`, and `I=256`.

| Variant | Step 1 loss | Step 10 loss | Max. relative loss difference vs. BF16 |
| --- | ---: | ---: | ---: |
| BF16 | 0.229481772 | 0.052204069 | — |
| Separate MXFP8 | 0.226671070 | 0.052589841 | 1.749% |
| Fused MXFP8 | 0.226784289 | 0.052291058 | 1.175% |

Fused versus separate loss differed by at most 0.656% relative and 0.000670061 absolute over the ten
steps. The module benchmark used the same expert dimensions and 1,024 BF16 tokens evenly distributed
across experts. After three warmups, the median of ten synchronized forward, loss, and backward
samples was **2.84177 ms separate** and **2.43477 ms fused**, a **14.32% reduction (1.167× speedup)**.
The measurement covers expert compute, with routing and optimizer work outside the timed interval.
[Timing and accuracy follow-up](https://github.com/mindspore-ai/hyper-parallel/issues/1168#issuecomment-6562313853)

The EP source revision `08dd170f` reports 271 CPU tests and 639 subtests passed. Each MXFP8 variant
completed three EP=2 steps with two backward passes per step, covering cross-rank routing, empty
experts, and an empty receiving rank. Outputs, input and routing-score gradients, weight gradients,
and updates matched the same-precision reference exactly with identical grouping and reduction order.
Output NRMSE was 6.45%–6.76% versus BF16 and 1.05%–1.37% for fused versus separate MXFP8.
[Pinned EP test](https://github.com/yooooo00/hyper-parallel-fork/blob/08dd170f485e9082a0581579ed958db7c1406914/tests/torch/expert_parallel/_test_family_mxfp8_ep.py)

The single-device cross-precision tests require `RMSE ≤ 0.10 × reference_RMS + 1e-6` and
`max_abs_error ≤ 0.5 × reference_max_abs + 1e-6` for outputs, gradients, and valid dequantized values.
The EP cross-precision check applies to outputs. Same-path backward, recompute, offload, and EP
reference checks require exact equality under identical execution order.
[Accuracy criteria and test details](https://github.com/mindspore-ai/hyper-parallel/issues/1168)

## Clipped SwiGLU

The original clipped path used separate MXFP8, native W4A8, or fake W4A8. At `17aaea00`, 15 tests
and 61 subtests passed. Those three paths matched the source clamp outputs and gradients exactly,
and all four configurations including BF16 parsed. The earlier 40-layer regression used
`H=1280` and `I=576`. [Named schemes and clipped experts #1303](https://github.com/mindspore-ai/hyper-parallel/pull/1303),
[validation snapshot](https://github.com/mindspore-ai/hyper-parallel/commit/17aaea00),
[pinned regression setup](https://github.com/mindspore-ai/hyper-parallel/blob/5cae885dfd97ec062c7765cf892085ee9c7f53d7/examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml)

Master includes clipped MXFP8 fusion for DeepSeek V4/V4.1 with `TP=CP=EP=PP=1` and DP/FSDP
support. On the qualified expert Family, set `replace.implementation.low_precision_dtype_scheme` to
a native MXFP8 Block32 scheme and set `fused: true`. The kernel uses the source limit to clamp the gate
from above and the up projection on both sides. Both fused directions require the CANN
`cann_ops_nn` grouped dual-axis kernels, checked at construction. The verified stack used Ascend
950PR/950DT, CANN 9.2.1, and `cann_ops_nn` 1.0.1. Use `fused: false` for the separate MXFP8 path.
[Clipped fusion #1525](https://github.com/mindspore-ai/hyper-parallel/pull/1525),
[configuration and runtime requirements](../../../examples/training_demo/deepseek_v41/deepseek_v41_quick_start.md),
[Quantization-Aware Training](quantization-aware-training.md)

The clipped fusion PR reports 22 CPU tests and 85 subtests passed. A ten-step expert test ran both
fusion kernels with an empty expert and updated the weights. A cropped 40-layer text model with
`H=640`, `I=288`, and eight experts completed ten single-device steps with full recompute
(800 fused forward and 400 fused backward calls) and three steps with two-device FSDP.
[Reported clipped fusion results](https://github.com/mindspore-ai/hyper-parallel/pull/1525),
[expert test](../../../tests/torch/expert_parallel/_test_deepseek_qat_family.py)

## Remaining acceptance

Full-width training, convergence, and save/resume consistency for parameters, optimizer state, step,
and data progress require their own runs. Under matched workload and parallel settings, require
separate/fused expert time greater than 1.00 and fused/separate end-to-end effective tokens/s at least
1.00. Report warm steady-state step time, throughput, peak memory, and run-to-run variability.
[Acceptance follow-up](https://github.com/mindspore-ai/hyper-parallel/issues/1168#issuecomment-6562313853)
