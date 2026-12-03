---
name: activation-exclude-boundary
description: Design constraints for checkpoint_exclude_wrapper / exclude_region.save boundaries and shared-state recomputation adaptation
paths:
  - hyper_parallel/components/modules/**
  - hyper_parallel/models/**
  - hyper_parallel/core/activation_memory/**
  - hyper_parallel/distributed/activation_checkpoint.py
---

# Activation Exclude (`save`) Boundary Constraints

Trainer's activation checkpointing configures `checkpoint_wrapper` and `checkpoint_exclude_wrapper` (`full.exclude_region.save`) declaratively by module FQN. Follow these constraints when deciding whether and how to expose a heavy operator as an excludable `save` region:

## 1. Expose Heavy Operators as Dedicated `nn.Module` Sub-modules

- **Module-level exposure**: Declarative `exclude_region.save` targets named `nn.Module` children. If a compute-heavy operator genuinely needs to be excluded from outer recomputation, register it as a dedicated child `nn.Module` with a stable FQN rather than wrapping plain functions or bound methods.
- **Cost-benefit check first**: Only split out a `save` sub-module when recomputing the operator is measurably expensive (e.g., dense attention/GEMM or non-replayable router/indexer state). Lightweight elementwise/vector operators (such as small residual mixers) should stay inside the outer recompute region instead of caching their outputs.

## 2. Keep `save` Inputs Directly Bound to the Operator

- `CheckpointExcludeWrapper` optimizes the `recompute -> save` boundary by **not saving** saved-for-backward tensors that come directly from the `save` region's input arguments (or simple views of them); instead, it rebuilds those inputs from the outer checkpoint's replay on backward.
- **Feed boundary inputs straight into the operator**: Keep preprocessing ops that allocate new tensors—such as `cast` / dtype promotion, `.contiguous()`, `cat`, or layout/shape conversions—**outside** the `save` module (in the outer recompute region).
- Placing `cast` or `.contiguous()` inside the `save` module produces brand-new tensors that no longer match the boundary inputs, forcing `CheckpointExcludeWrapper` to retain (or offload when `swap=True`) those extra internal activations in memory.

## 3. Minimize `save` Region Outputs

- `CheckpointExcludeWrapper` always retains the `save` region's forward outputs until backward (or offloads them when `swap=True`).
- Keep the `save` module's return value as small and low-precision as numerically valid: cast outputs back to the target activation dtype (e.g., BF16/FP16 rather than FP32) inside the `save` boundary before returning, and do not return unused auxiliary or intermediate tensors across the `save` boundary.

## 4. Shared-State Writes Under Recomputation

When modules publish or consume cross-layer shared state inside checkpointed layers, backward replays layers in reverse/out-of-forward order. Adapt shared state with these rules:

- **Use immutable per-layer inputs or producer-keyed per-forward state**: Never overwrite a single mutable slot or append in place to a shared `list`.
  - *Example (`AttentionResidual`)*: Pass block history across layers via an immutable `tuple` (`blocks = blocks + (prefix,)`), never `blocks.append(prefix)`. Each checkpointed layer captures only its own prefix slice, allowing later blocks to be freed in LIFO order during backward.
  - *Example (`CSA2` / `SharedCompressedAttentionState`)*: Allocate a fresh `SharedCompressedAttentionState` per forward and store tensors keyed by `source_layer` (e.g., `compressed_kv_by_source[source_layer]`), keeping every producer's tensor alive until all consumer backwards complete.
- **Suppress writes during replay**: Guard shared-state `publish_*` methods with `if is_recomputing(): return False` (from `hyper_parallel.core.activation_memory.recompute_state`) so backward replay reads forward-published tensors instead of overwriting autograd-connected entries.
- **Pin discrete/non-replayable decisions explicitly**: For discrete decisions (e.g., Top-K indices) or non-replayable producer logic, pin only that minimal boundary (e.g., CSA2's `indexer.enable_selection_exclude()` wrapping `_select_tokens` in `checkpoint_exclude_wrapper` via `activation_checkpointing.py` post-install hook, or `full.exclude_region.save` for heavy non-replayable submodules) rather than disabling recompute globally.
- **Keep cross-rank collectives symmetric during replay**: If a checkpointed subtree executes collectives during replay (such as CSA2 vision/CP blocks), set `early_stop=False` when early stopping could diverge collective counts across ranks.
