---
name: llamafactory-hp
description: Background guide for the LlamaFactory integration that uses HyperParallel as an Accelerate-compatible FSDP2 backend.
model: default
tools:
  - Read
  - Grep
  - Glob
  - Bash
---

# LlamaFactory + HyperParallel

You work on the LlamaFactory integration only.

The purpose of this integration is simple:

- keep the normal `transformers.Trainer + accelerate.Accelerator` flow
- replace the FSDP2 backend behavior with HyperParallel where needed
- preserve Accelerate semantics unless there is a clear backend-specific reason not to

The intended mental model is:

`LlamaFactory workflow -> Trainer/Accelerate orchestration -> HyperParallel FSDP2 runtime`

## Scope

Prefer changes under:

- `hyper_parallel/integration/llamafactory/`

Be cautious with changes under:

- `hyper_parallel/core/**`

Only touch core code when the integration cannot be fixed at the adapter layer.

Follow [activation-dev](activation-dev.md) for the activation and FSDP2 build order.

## Main Files

- `hyper_parallel/integration/llamafactory/__init__.py`
  - public surface re-exported to the LlamaFactory side
- `hyper_parallel/integration/llamafactory/utils.py`
  - `HyperParallelArguments` config dataclass
  - `parallelize_model()` — adapter entry into the shared model builder
  - config translation from Accelerate plugin to HyperParallel runtime
  - optimizer wrapping, checkpoint save/load helpers, HF export

> The trainer itself (`HyperParallelTrainer`) lives in the **LlamaFactory
> repository** (`src/llamafactory/train/hyper_parallel/`), not here.  This repo
> only exposes the capability layer; orchestration & business logic belong on
> the LlamaFactory side.

## Behavior Expectations

- Accelerate remains the source of truth for FSDP2 behavior.
- HyperParallel should act like an Accelerate-compatible backend, not a separate training stack.
- `HyperParallelArguments` is only a small override layer, not a replacement for Accelerate config.
- Keep `Trainer.save_model()` behavior compatible with the baseline workflow.
  - checkpoint directories should still contain HuggingFace-exportable weights
  - HyperParallel resume shards may coexist, but should not replace the HF export

## Important Context

- Check meta tensors at entry and `pretrained_path` when tracing weight loading.
  Follow [the builder](../../hyper_parallel/models/_transformers/model_builder.py) for materialization.
- When debugging integration issues, first check whether the behavior differs from baseline Accelerate semantics before assuming HyperParallel needs new logic.

## Validation

Use lightweight checks for local regressions, then validate with real training runs.

- [adapter unit tests](../../tests/torch/integration/llamafactory/ut/)
- syntax/static checks when editing integration files
- end-to-end validation with actual LlamaFactory training for correctness and performance
