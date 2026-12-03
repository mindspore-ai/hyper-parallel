# SmolLM2 native-boundary training

| Field | Value |
|---|---|
| Model | Full released SmolLM2-360M, HF Llama |
| Owner | Local model-integration experiment |
| Related PR / issue | No submission authorized; changes held locally |
| Target branch | feat/agent-framework-consolidation, base f8572d714007e52baad16b60096596a510d25114 |
| Status | Primary50 and supported single-node checks accepted; MFU20% target unmet; 1-to-4rank resume unsupported |

## 1. Feature/model description

Train all 32 released layers at GBS36, MBS9 and sequence length4096 on Ascend910B.
Attention stays native SDPA. The requested causal MFU target is above20%, using
270TFLOPS per device. Screening has not yet met that target.

The example `hf_text_bringup.native_llama.build_model` composes the existing
HF builder with `configure_native_training`. Its options are
`save_attention_layers: int = 2`, `rematerialize_up: bool = true` and
`rotary_layout: bool = true`. The underlying adapter defaults the two storage
options to false. It preserves Parameter identities, FQNs and tied weights.
The final example selects `NativeProjectionCausalLMLoss(chunk_size=256,
ce_backward="npu_triton")`, two whole-layer checkpoints, and
`retain_up_layers=0`. The row-head alternative is experimental and failed
the requested50step acceptance at update12; it is not the delivered default. Training loss binding returns
an FP32 scalar without retaining public training logits. Inference delegates
to the original HF forward, including masks and KV-cache continuation.

## 2. Migration and adaptation plan

Reuse the complete HF-native architecture and released checkpoint. Generic
materialization invokes the model-owned rebuildable rotary-buffer contract;
checkpoint-owned tensors retain their released ownership. Tied aliases survive
materialization and loading. No architecture conversion or layer crop is used.

The optional execution uses native FP32 RMS statistics and reduction order,
explicit BF16 product boundaries, paired-half rotary kernels, and native SDPA.
MLP GEMMs remain native. Saved product/layout tensors can be rebuilt, and the
up projection is reconstructed once for its backward consumers. Rotary writes
the forward attention layout and backward projection layout directly.
The delivered output head uses one complete native projection backward.
The experimental row-bounded output head uses native projection and hidden-gradient GEMMs,
FP32 log-softmax and explicitly rounded BF16 CE gradients. Head weight gradients
accumulate across groups in FP32: their reduction order differs from the full
head, so bitwise parameter-gradient equality is not claimed. The real-shape NPU
oracle measured exact hidden gradients, head-gradient relative L2 of0.00549%,
and global gradient-norm relative error of0.00000805%. Final trajectory
acceptance remains mandatory. Its final run failed at global_step13: relative
loss0.3791%, globalpreclipnorm2.2246%, exceeding the2%norm gate.
The full-head candidate is being accepted separately; the failure is retained.

The recipe retains FP32 initialization/main parameters/reductions, BF16 model
parameters, Muon plus the original AdamW parameter groups, full determinism and
unchanged input/LR schedules. No shared reduction precision policy was relaxed.

## 3. Code-change scope

| File/component | Change |
|---|---|
| `models/llama/adapter` | Lazy family registration, materialization, recompute selection, execution/loss providers |
| `models/_transformers` and `models/adapter_spec.py` | Generic provider lifecycle and tied-state preservation |
| `distributed/activation_checkpoint.py` | Optional attention-only cache on existing checkpoint regions |
| `components/functional/native_rounding.py` | Portable validation/fallback and lazy optional NPU dispatch |
| `components/functional/_native_rounding_kernels.py` | Explicit native-rounding first-order kernels |
| `components/losses/native_projection_cross_entropy.py` | Owned full-head fallback and optional CE backward backend |
| `components/losses/row_projection_cross_entropy.py` | Bounded BF16 row projection, native hidden GEMMs, FP32 head-gradient accumulation |
| `tools/model_integration` | Structured input identity and native-observation reporting |
| `.agent/examples/hf_text_bringup` | Native Llama builder, bounded plaintext cache, row collator, recipe and launcher |
| Focused UT files | Ownership, parity, inference/cache, reconstruction, batch boundaries and evidence contracts |

## 4. Usage constraints

Measured workload: one910B4, full32layers, hidden960, head dimension64,
query/KV heads15/5, GBS36/MBS9/SEQ4096. FP32 and BF16 module oracles ran on NPU.
The optional kernels support first-order training; RMS hidden size is at most1024,
SiLU activation and zero attention dropout are required. Rotary coefficients
must have duplicated halves; the model adapter verifies the native producer.
Masked, cached and inference attention retains HF behavior.

Final DP2/DP4 layout comparisons passed12 aligned steps from identical released
weights and fresh optimizer state. Same-DP recompute0/2/32 is exact over12steps.
The generic matrix initially routed recompute comparisons to the wrong world1
reference; the unchanged generic comparator was rerun against the declared DP2
reference in `recompute_same_dp2_generic_review.json`, preserving the old FAIL.
TP2/4/8 cannot divide the15/5 heads; TP5 also cannot divide vocabulary49152.
Ulysses CP2/4/8 cannot divide KV heads5; CP5 cannot divide sequence4096.
No Llama ring-CP or PP provider is supplied. Dense EP is not applicable.
Full recompute-off under the up-rematerialized full-head recipe OOMed requesting
3.38GiB with3.22GiB free. AC1 OOMed in backward; AC2 completed three updates. The row-head recipe
completed three updates with recompute off and eight retained up activations;
retaining ten or twelve exceeded memory in screening.

## 5. Validation report

### 5.1 Functionality

Evidence root for the local run is `/home/hzk/rsi-1130/exp/smollm2-1203-1034`.
Execution used held commit7faea648 plus the documented default-recipe recovery.
All Python training files remain byte-for-byte equal to the frozen source.
The final held commit and patch are recorded in the experiment deliverables.

| Check | Command / evidence | Result |
|---|---|---|
| Native components/provider UT | `bash run_promoted_native_rounding_ut.sh` | 24passed |
| Integration regression | `bash run_promoted_integration_regression.sh` | 34passed |
| Portable data/builder tests | `portable_recipe_check.sh` pytest command | 5passed |
| Native component lint | `bash run_promoted_native_lint.sh` | exit0 |
| Portable helper lint | `logs/portable_recipe_lint.log` | exit0 |
| NPU storage module parity | `bash run_formal_storage_module_validation.sh` | FP32/BF16 outputs and all tested gradients exact |
| Portable full-model screening | `bash run_q3r88-formal-rms-lifetime-ac2.sh` | three updates; precision and required kernel checks PASS |
| Combined focused regression | `bash final_focused_regression.sh` | 64passed |
| Complete local gates | `bash complete_local_gates.sh` | exit0; optional-tool warnings retained |
| Actual published launcher | `logs/launcher_smoke.log` | exit0; exactly3 updates, one profile at update3, no parameter probes |

### 5.2 Numerical correctness

The user's explicit policy overrides the repository's default primary window
and tolerances: final50 aligned optimizer updates, per-step relative loss<1%
and global preclip gradient norm<2%, finite scalars, identical inputs/checkpoint/LR.
No tensor dumps or per-parameter gradient/value acceptance is requested.

The three screening gradient norms matched the native reference exactly at
steps2/3/4: 0.46862828731536865, 0.4679454565048218, 0.5101752281188965.
Final50 completed over global_steps2..51 from the same native step1 checkpoint.
`primary50_fullhead_fallback/comparison.json` reports PRIMARY50_PASS: all inputs,
learning rates, optimizer and precision contracts match. Maximum relative loss
error was6.5243e-7 (0.000065243%); all50 globalpreclipnorms were exactly equal.
This is scalar acceptance; no per-parameter gradient equality is asserted.

Final secondary evidence under `final_validation_v4`:

| Requirement | Evidence | Result |
|---|---|---|
| DP2/DP4 from identical released weights | `matrix_released_fullhead/comparison.json` | 12steps PASS, loss exact, maxnormrelative1.3433e-7 |
| Recompute0/32 vs AC2, all DP2 | `recompute_same_dp2_generic_review.json` | 12steps exact PASS |
| Deterministic rerun | `matrix_released_fullhead/comparison.json` | 12steps exact PASS |
| Production/strictValidate | same matrix | 12steps PASS, no dispatcher bypass |
| Actual same-DP checkpoint restore | `resume_fullhead_verified/comparison.json` | PASS, including before/after layout and10 resumed exact steps |
| Cross-world1-to-4resume | original matrix execution | FAIL: checkpoint lacks new ranks' progress state; not accepted |

The original matrix aggregate FAIL/BLOCKED records remain intact. The supported
requirements above use the correctly scoped generic judgments and the focused
resume rerun; no failed cell or threshold was rewritten. The row-head candidate
failed the final norm gate at update12 and is excluded from delivered defaults.

### 5.3 Performance

The delivered full-head code measured8.375474s and19.0775% causal MFU in the
three-update protocol (precision, performance, one-step profile), with no extra
optimizer warmup. The faster19.2085% row-head candidate failed final accuracy.

The matched full50 runs used the same physicalNPU0. Accuracy retains all50steps.
Steady paired timing excludes the cold first update2 and the actually saved
checkpoint26 on both sides, leaving48 measured updates:

| Scope | Native HF | Delivered model |
|---|---|---|
| Mean training latency | 12.728342s | 8.556717s |
| Useful causal MFU | 12.5533% | 18.6734% |
| 49updates including checkpoint I/O, excluding cold first | 12.5544% | 18.2604% |

The48step training window reduces mean latency32.7743% and raises MFU48.7526%
relatively, or6.1201percentage points. MFU above20% was **not achieved**.
Useful original-architecture FLOPs remain431413694300160/update, divided by
actual worldsize and270e12FLOPS/device. Recompute never inflates the numerator.
`performance_fullhead_fallback_summary.json` retains all windows and percentiles.

## 6. Dependencies and compatibility

Observed environment: hzk-1201, CANN9.0.0 on910B4, Python3.10,
torch2.9.0+cpu, torch_npu2.9.0.post2, transformers5.13.0 and triton-ascend3.2.1.
Torchvision0.24.1 is present by operator request but this text path does not use it.
Other hardware/version combinations are not validated by these results.

Activate the intended environment and editable checkout before launching:

```bash
bash .agent/examples/hf_text_bringup/run_smollm2_native.sh \
  /local/SmolLM2-360M /local/uniform.jsonl 50
```

The default `model_integration.mode=build` performs construction checks without
step-level parameter probes. Full numerical acceptance uses an explicit
scalar-only runtime harness. The launcher accepts model/data paths and trainer overrides, does not download
assets, and uses repository-relative import paths. Reproducing screening from
the protected step1DCP requires its checkpoint override and train_iters4;
training directly from released weights starts a new trajectory.

## 7. Change log

| Date | Author | Change |
|---|---|---|
| 2026-12-04 | Local integration run | Primary50 and supported secondary acceptance; explicit MFU/cross-world-resume limitations |
