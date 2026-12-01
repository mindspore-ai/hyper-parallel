# LoRA development log

Scope: ordinary Linear LoRA through the existing Hyper model build, checkpoint and FSDP interfaces.
Validation model: the existing Qwen3-MoE family. No model assets or machine-specific training code are included.

## Step 1: configuration and injection

Add optional configuration validation and in-place PEFT injection before sharding. Preserve the base parameters,
freeze their gradients, and record canonical adapter names rather than pre-FSDP parameter references.
CPU UT checks an independent low-rank formula, gradients, zero-B equivalence, disabled behavior and errors.
Validation: 5 CPU UT passed. The independent formula also checks an SGD update and frozen base values.
Environment: Torch/torch_npu 2.12.0, Transformers 5.24.1, PEFT 0.18.1; editable checkout.
Command: `python -m pytest tests/ut/components/peft/test_injection.py -q`.
Load the Ascend toolkit environment before running on an Ascend host to avoid recursive CANN discovery.
Pylint uses the project line limit of 120 columns. Later lifecycle, checkpoint and accelerator validation are pending.

## Step 2: deferred construction and initialization

Inject after replacement/freezing and before layout/FSDP. Compose exact base-layer renames using existing weight
conversion rules. Extend only the private loading finalizer with optional exact-name CPU factories; copying uses
existing layout-aware storage operations. Missing base keys still fail; loaded adapter values are never reset.
Regular and meta builds use the same isolated adapter RNG. Existing materialization protections remain intact.
Codegen and unvalidated non-FSDP parallel combinations fail explicitly.

Validation: 40 CPU UT passed, including both HF readers, adapter/base preservation, deterministic initialization,
replacement/deferred-loading regressions and recovery bootstrap regressions.
Command: `python -m pytest tests/ut/components/peft tests/ut/models/test_replacement_initialization.py
 tests/ut/auto_models/_transformers/test_deferred_pretrained.py tests/ut/high_availability/test_bootstrap.py -q`.
Pylint reports three W0212 diagnostics on existing `_hp_*` assignments in model_builder; these lines are unchanged.
No new pylint diagnostic was introduced. Standard adapter export and accelerator precision validation remain pending.

## Step 3: adapter transport and checkpoint compatibility

Add adapter-only export in the standard PEFT wrapper namespace, in-place loading, and a versioned manifest.
The manifest checks adapter settings, canonical targets/shapes, base configuration and declared base source.
It does not hash full base weight contents; callers must retain the same base checkpoint/revision.
Native DCP restore additionally checks persisted adapter tensor keys rather than allowing incomplete adapters.
The existing callback writes the manifest for synchronous native LoRA checkpoints and optionally exports an
adapter with `checkpoint.save_peft_adapter=true`. This switch requires `save_ckpt=true`; the standalone export
function is available for manual adapter-only export. Async native LoRA checkpointing remains unsupported.

Add `peft` as an optional installation extra. No optional dependency is imported by an unselected build.
Feature UT are skipped only when PEFT is absent; the validation environment has PEFT and runs every feature case.
Validation: 58 CPU UT passed, including standard PEFT wrapper interoperability, malformed/missing adapters,
alpha/base-source mismatch, exact DCP key checks and existing checkpoint callback regressions.
Command: `python -m pytest tests/ut/components/peft tests/ut/trainer/test_checkpoint_callback.py -q`.
NFS-safe adapter reads use byte deserialization so files can be replaced/removed without mmap lifetimes.
Distributed Qwen3-MoE numerical alignment and native DCP continuation are the next acceptance gate.
The final state-dict run has 7 passing tests, including the native callback's trainable-only payload,
manifest publication and adapter export. The feature-component pylint check passes.

## Step 4: Qwen3-MoE rotary constructor compatibility

The first real-NPU build exposed a removed `device` keyword in the Transformers 5.24.1 rotary constructor.
Use the existing CPU device context instead of passing that keyword. The registered materialization contract
and rebuildable-buffer lifecycle are unchanged. The regression test covers CPU/meta construction, both FP32
and BF16 buffers, both materialization reasons, parameter identity and exact native RoPE outputs.

Validation: the rotary regression failed before the fix and passes after it. The current acceptance UT gate
has 11 passing cases, including ten-step CPU Qwen3-MoE/PEFT alignment and real DCP progress restoration.
Pylint passes for the rotary adapter and acceptance files. Distributed continuation is still being validated.

## Step 5: Qwen3-MoE reference and checkpoint regression tests

Build the existing Qwen3-MoE family through `HyperAutoModelForCausalLM.from_config`, with Q/K/V/O LoRA,
and compare against upstream `get_peft_model` from identical starting tensors and token batches. Use learned
top-2 routing, not a fixed routing substitute. Ten CPU AdamW steps compare losses, gradient norms and every
parameter; the test also verifies that B actually updates. A separate real local DCP test restores every
adapter tensor and an explicit progress skeleton. The test creates and tears down its own Gloo group.

Validation: 11 CPU UT passed with no skips, including the rotary regression and lightweight ST collection
check. Commands: `python -m pytest tests/ut/components/peft/test_state_dict.py
 tests/ut/components/peft/test_qwen3_moe.py tests/ut/components/peft/test_validation_launcher.py
 tests/ut/auto_models/models/qwen3_moe/test_materialization.py -q`.
The collection check and accelerator worker will be committed together after the NPU acceptance gate.

## Step 6: frozen-input recomputation

Pass the existing normalized `ActivationCheckpointConfig(mode="full")` through the real model facade.
Compare ten CPU updates with the non-recomputed upstream PEFT reference, including losses, norms, every
parameter and a nonzero B update. This covers the gradient path with frozen embeddings/base layers.
No activation-checkpoint implementation or interface is modified.

Validation: both the ordinary and full-recomputation Qwen3-MoE UT passed. This does not qualify selective
swap, graph compilation or every distributed recomputation topology.

## Step 7: two-rank accelerator precision and continuation

The lightweight launcher runs two Ascend ranks with the existing Hyper model facade, native `fully_shard`,
AdamW, FP32-main-parameter optimizer, gradient clipping, DCP and adapter export. No model-specific training
implementation is added. The candidate uses local batches of two; each upstream PEFT reference uses the
identical global batch of four. Both run 20 updates with learned routing and exact common initial tensors.
The input SHA-256 is recorded for every step. Checkpoint at step 10, finish 20, reload adapter/optimizer/
progress/RNG and replay steps 10–19; compare resumed losses, norms and final adapter values.

Configuration: two layers, hidden size 32, four attention heads/two KV heads, four experts/top-2,
vocabulary 128, sequence length 16, Q/K/V/O rank 4, alpha 4, dropout zero. AdamW uses lr 1e-3,
betas (0.9, 0.95), weight decay 0.01 and gradient clipping 1.0. The BF16 route verifies actual BF16
projection inputs, FP32 loss, FP32 optimizer main parameters/gradients and FP32 AdamW moments.

Acceptance on Ascend 910B, 2026-12-01:

| Compute | Maximum absolute loss difference | Maximum relative loss difference | Maximum absolute norm difference | Maximum relative norm difference |
| --- | --- | --- | --- | --- |
| FP32 | 9.536743e-7 | 1.976277e-7 | 1.490116e-8 | 1.151737e-7 |
| BF16 | 1.420975e-4 | 2.944574e-5 | 1.624003e-4 | 1.330868e-3 |

Both cases pass 20-step loss/norm alignment and 10-step same-topology continuation; resumed loss/norm
and final A/B use rtol 1e-6, atol 1e-7. Full CPU regression: 93 passed, no skips. Accelerator launcher:
2 passed. The early failed runs exposed the rotary constructor issue and a missing explicit extra-state
skeleton in the test's DCP load call; both were fixed and retested, without changing checkpoint semantics.
Pylint passes for all new PEFT components and feature tests, the shared fixture and the rotary regression.

Commands: `python -m pytest tests/torch/peft/test_qwen3_moe_lora.py -q -s` on two selected idle NPUs;
`python -m pytest tests/ut/components/peft tests/ut/trainer/test_checkpoint_callback.py
 tests/ut/models/test_replacement_initialization.py tests/ut/auto_models/_transformers/test_deferred_pretrained.py
 tests/ut/high_availability/test_bootstrap.py tests/ut/auto_models/models/qwen3_moe/test_materialization.py -q`.
Workers write per-step `precision.json`, native DCP and standard adapter files under
`HYPER_LORA_EVIDENCE_DIR` (default `logs/lora_qwen3_moe`); generated files are not committed.

This is small scratch Qwen3-MoE interface validation, not full pretrained convergence or a performance
benchmark. TP/CP/EP/PP, HSDP, swap, full graph compilation and cross-topology recovery remain unqualified.
The configuration and integration boundaries are documented in [peft_lora.md](peft_lora.md).

## Step 8: automatic meta/layout/FSDP construction

Add a third two-rank case that supplies the existing `DistributedSetup`, `MeshContext` and `FSDP2Config`
directly to the model facade. Unlike the earlier explicit post-build wrapping cases, this exercises adapter
injection on meta, layout planning, `FSDP2Manager` wrapping, materialization and adapter initialization inside
one build. Only the tiny validation model gathers its full initial state to create an exact PEFT reference;
production adapter export still gathers A/B only. No additional production interface or implementation changes
were needed.

The automatic BF16 case passes 20 loss/norm comparisons, the actual dtype checks and ten resumed updates
plus the final A/B comparison. Maximum differences against upstream PEFT:

| Compute/construction | Absolute loss | Relative loss | Absolute gradient norm | Relative gradient norm |
| --- | --- | --- | --- | --- |
| BF16, automatic meta/FSDP | 1.440048e-4 | 2.975760e-5 | 2.040416e-4 | 1.555358e-3 |

The prerequisite feature UT gate passed 22 cases before launching the expanded accelerator suite. Final
full regression: 93 UT passed, no skips. Final accelerator launcher: all 3 cases passed, each with 20 aligned
steps and 10-step continuation. Pylint passes for the modified shared fixture and accelerator tests.
Run the same commands from step 7 to reproduce all three cases; the added evidence directory is
`facade_bf16/` alongside `fp32/` and `bf16/`. Tests use idle selected cards; the execution wrapper polls
every 60 seconds if fewer than two suitable cards are available. This wrapper and machine-local evidence
are not part of the pushed source.
