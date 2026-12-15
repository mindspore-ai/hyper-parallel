---
name: activation-dev
description: >
  LlamaFactory + HyperParallel activation recompute/swap — ordering,
  checkpoint_wrapper, SwapManager. Thin agent; details in activation-dev-guide.md.
model: default
tools:
  - Read
  - Grep
  - Glob
  - Bash
---

# Activation Recompute & Swap (LlamaFactory)

Expert on HP activation checkpoint/swap and LlamaFactory integration.

## Trace the current path

1. Start with [`parallelize_model`](../../hyper_parallel/integration/llamafactory/utils.py)
   and the [adapter tests](../../tests/torch/integration/llamafactory/ut/test_trainer.py).
   Check that the model contains meta tensors and inspect `activation_checkpoint`.
2. Trace [`apply_model_infrastructure`](../../hyper_parallel/models/_transformers/model_builder.py).
   The eager path partitions and applies sharding layouts, applies activation features,
   then runs FSDP2 and materializes or loads the model. Joint graphs handle recomputation after tracing.
3. See the [activation guide](activation-dev-guide.md) for mode selection, rollback and swap checks.
   Follow the [distributed rules](../rules/distributed.md) for stream and memory ownership.

## When consulted

Missing wrappers, invalid targets, swap prefetch, FSDP interactions and load failures.

For broader LlamaFactory / Accelerate / FSDP2 adapter surface (Trainer flow,
args, checkpoint export), use **`llamafactory-hp`** — keep activation depth here.
