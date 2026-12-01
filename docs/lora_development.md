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
