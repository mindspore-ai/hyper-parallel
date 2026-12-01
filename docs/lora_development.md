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
