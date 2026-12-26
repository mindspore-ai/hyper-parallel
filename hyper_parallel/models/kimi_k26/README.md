# Kimi-K2.6 Model-Family Integration

**English** | [简体中文](README.zh.md)

Kimi-K2.6 is Moonshot's multimodal (image-text) MoE model. Its text tower uses a DeepSeek-V3-style MLA + MoE architecture,
with a separate vision tower and projector. This directory contains HyperParallel's integration for this family: module replacement factories, CP/sharding rules,
loss adapters, data transformation entry points, and training recipes.

## Registration Identity

| Item | Value |
|---|---|
| HyperParallel family name (`models/<family>/` directory and registration identity) | `kimi_k26` |
| HF `config.model_type` (actual K2.6 checkpoint value) | `kimi_k25` |
| HF `architectures` | `KimiK25ForConditionalGeneration` |
| Implementation source | Native Transformers implementation (`transformers.models.kimi_k25`), `trust_remote_code: false` |

K2.6 checkpoints retain K2.5's native implementation and configuration names. The directory and registration identity therefore use `kimi_k26` to match the
user-facing product version, while `hyper_parallel/models/registry.py` maps the HF spelling `kimi_k25` through
`_FAMILY_DIR_ALIASES` (`kimik25 → kimi_k26`). `get_model_adapter()` resolves all three spellings:
`kimi_k26`, `kimi_k25`, and `KimiK25ForConditionalGeneration`.

## Directory Structure

```text
models/kimi_k26/
├── __init__.py                      # get_adapter_spec() entry point
├── adapter/
│   ├── __init__.py                  # KIMI_MODEL_TYPES: model_type spellings accepted by runtime guards
│   ├── chunk_loss.py                # Training Chunk Loss forward replacement, bound to model.forward
│   ├── distributed/
│   │   └── context_parallel.py      # CP input sharding: inputs_embeds windows, global position_ids, offset masks
│   ├── data/
│   │   └── transform_fn.py          # Omni transforms using native image_grid_thw: eager and packing
│   ├── validation/
│   │   └── cropped_model.py         # build_cropped_kimi_vlm model builder (recipe model._target_)
│   └── registration.py              # ModelAdapterSpec: sharding_rules + loss
└── recipes/
    ├── train.yaml                   # GroupedExperts training recipe for 4 SuperPoDs / 512 devices
    ├── run_kimi_k26_4sn.sh          # Multinode launcher: 64 nodes × 8 devices by default
    └── prepare_kimi_vlm_data.py     # Generate demo image-text data for offline self-tests
```

Data transformations also reside in this family: `adapter/data/transform_fn.py` (`KimiVLMChatTransform` /
`KimiOmniTransform` / `KimiPackingOmniTransform` plus two builders), following the placement used by
`models/deepseek_v41/adapter/data/`. The recipe references them directly through
`dataset.data_transform._target_`; `ModelAdapterSpec` does not register data adapters, so registration needs no changes.

## Integration Details

- **Sharding rules** (`adapter/registration.py`): The nested text tower uses MLA, but low-rank down projections
  (`q_a_proj` / `kv_a_proj_with_mqa`) remain replicated, without sharding the LoRA rank dimension. Up projections
  (`q_b_proj` / `kv_b_proj`) are column-sharded along heads. The vision tower and `mm_projector` remain fully replicated: their native attention
  rearranges heads over the full hidden dimension and cannot compose with TP sharding. The DeepSeek-V3 MLA naming rules therefore cannot be applied directly.
- **Chunk Loss** (`adapter/chunk_loss.py`): An atomic forward replacement binds chunked cross-entropy to
  `model.forward`, avoiding resident full-sequence logits. It activates only when `chunk_loss_targets` is present.
  Currently requires `tp_size=1`: the core `ChunkedCausalLMLoss` rejects chunk loss with vocabulary sharding (TP)
  during `bind_model`. The recipe accordingly uses only preshifted targets: Omni batches default
  `labels_are_shifted` to `True`, and their published `shift_labels` are the required chunk-loss targets.
- **CP input sharding** (`adapter/distributed/context_parallel.py`): The dataloader partitions samples by `dp_rank`.
  CP ranks in the same DP group receive identical samples and each run the vision tower. Before the text tower, `inputs_embeds` is sliced into
  `[cp_rank*L, (cp_rank+1)*L)` windows. RoPE `position_ids` are reconstructed from the global window, and a 4-D offset
  causal-plus-padding mask is supplied. This is a no-op when `cp_size <= 1`, so it can be called unconditionally.
- **Model construction** (`adapter/validation/cropped_model.py`): Check that `config.model_type` belongs to
  `KIMI_MODEL_TYPES`, truncate text-tower layer/expert counts, then parallelize through HyperParallel's model builder. Supports
  `freeze_patterns` before plan/FSDP inference; freezing the vision tower also removes its backward computation and activations.
- **GroupedExperts**: The main recipe keeps the native router and shared expert and replaces the text tower's routed experts.
- **Legacy benchmark EP compute factory** (`adapter/distributed/ep_compute.py`): The family composes its own
  `deepseekv3_sigmoid_group_shared` prototype, colocated as in `models/qwen3_moe/adapter/distributed/`,
  through the public `build_ep_compute` interface, requiring no framework changes. `fix_router: true` selects the framework's
  **balanced routing** (`routing.make_balanced_router`, resolved by the shared skeleton): measured token skew with real routing loads the busiest rank to 6.3 times the mean,
  a major cause of OOM. Balanced routing gives every destination rank exactly the same number of slots,
  allowing comparable benchmark measurements to stabilize within 2–3 steps.
  ⚠️ This mode is **benchmark-only**: gate scores are ignored, and `loss`, `grad_norm`, and expert-hit distributions are meaningless.
  Set it to `false` for correctness and convergence validation, restoring the framework's real sigmoid-group routing.
- **Data transformation** (`adapter/data/transform_fn.py`): Uses the native processor's
  `image_grid_thw` protocol, supporting eager mode padded to `max_seq_len` and token-budget packing.

## Validation Scope and Limitations

### Input Swapping with Chunk Loss

On a single node with eight Ascend 910B3 NPUs, Kimi-K2.6 completed 10 training steps with
`activation_checkpoint.full.swap_inputs` enabled and 10 with it disabled. Both runs used `KimiChunkedCausalLMLoss`.
The test used a randomly initialized, cropped model with 21 decoder layers, 8 routed experts, EP=8,
8 FSDP shards, sequence length 4096, and global batch size 8. Both runs used `mode: full` to recompute
layers 0–20 and saved each layer's `self_attn` output via `full.exclude_region.save`.

A two-SuperPoD (2SN) run on 2026-09-24 raised
`RuntimeError: SwapGroup 'swap_group_0' wait_offload() called before launch_offload()`
during recomputation in the first backward pass. The eight-device test did not reproduce the error.

### Input Swapping Limitations

- The last layer of a prefetch chain keeps its inputs on the device. If you select only the final decoder layer
  for recomputation, enabling `swap_inputs` has no effect.
- The Trainer's `full` recomputation mode does not support `torch.compile`. When calling the low-level
  `checkpoint` function directly, `swap_inputs=True` requires `use_reentrant=False`.

### Other Limitations

- **Earlier 2SN tests required optimizer-state swapping.** At `ep=128`, parameters, gradients, and optimizer states occupy
  about twice as much memory per device on 2SN (`edp=2`) as on 4SN (`edp=4`). The 2SN tests used **56.59 GB** without swapping,
  with step times of 24.9–41.0 s and occasional out-of-memory errors. Swapping optimizer states reduced memory use to
  **41.49 GB** and step times to 21.06–22.84 s. A 2SN run with EP=128, sequence length 8192, and global batch size 4096
  ran out of memory during backward at about 55.4 GiB without optimizer-state swapping.
  The Trainer uses `optimizer.swap.enabled` for optimizer states, `activation_checkpoint.full.swap_inputs` for
  recomputation inputs, and `fsdp_config.enable_offload` for parameters and gradients.
  The main recipe targets 4SN, where earlier tests measured the best performance with swapping disabled.
- **Multimodal batches contain only raw `labels`**: The framework's `ChunkedCausalLMLoss` requires preshifted `shift_labels`,
  so `loss_fn` must use the family subclass `adapter/loss.py::KimiChunkedCausalLMLoss`, as this recipe does.

## Dependencies and Asset Prerequisites

- **Transformers supplies the native model architecture; this family ships no modeling code**. Construction reads checkpoint `config.json` through
  `AutoConfig(trust_remote_code=False)` and resolves classes from the **configuration class**:
  the top-level class is Transformers' `Kimi_K25ForConditionalGeneration`, with nested `DeepseekV3ForCausalLM`
  (`text_config.architectures` is declared by the checkpoint and is not rewritten here).
  Transformers must provide native `kimi_k25` / `deepseek_v3`; the validated version is **5.13.0**. If unavailable, the builder
  reports the required version instead of falling back to remote code in the checkpoint directory.
- Although checkpoint directories include remote code such as `modeling_kimi_k25.py`, `modeling_deepseek.py`, and
  `kimi_k25_processor.py`, supplied by the official repository for older Transformers versions and referenced by `config.json`'s
  `auto_map`, this family **deliberately does not use it**. It differs from the native implementation in class names and processor protocols,
  requires executing Python from the model directory, and would require redoing the entire integration.
- **Weights must be BF16**: The official HF release uses 4-bit compressed-tensors quantization
  (`text_config.quantization_config`), while the builder clears that field to match dequantized BF16 weights.
  Combining quantized weights directly with BF16 configuration causes shape mismatches. Dequantize first—the repository has validated Ascend msModelSlim w4a8 →
  BF16 per-tensor dequantization—or use a quantized loading path.
- Weight loading is **strict** (`load_pretrained_weights(..., strict=True)`): key or shape mismatches raise errors.
  This also validates at runtime that the native implementation matches the official weight structure.

## Using the Recipe

`recipes/train.yaml` targets the **main scale of 4 SuperPoDs / 512 devices**, with
`cp 1 × dp_shard 512 (= edp 4 × ep 128)`, `GBS 512 = 512 × MBS 1`, and sequence length 8192.
The previous balanced-routing benchmark at this topology measured a minimum step time of **18.2617 s**,
padded throughput of **228,873 tok/s**, and peak allocated memory of **39.19 GB** without activation swap.

```bash
# Run once on each node, with NODE_RANK from 0 to NNODES-1.
NNODES=64 NODE_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=6100 \
    bash hyper_parallel/models/kimi_k26/recipes/run_kimi_k26_4sn.sh /path/to/Kimi-K2.6
```

Prerequisites and notes:

- A Kimi-K2.6 multimodal checkpoint is required, with configuration, processor, and weights in one directory. For local/offline use, the launcher
  sets `model.*` and `dataset.model_assets.*` to that directory through dotted overrides and enables
  `local_files_only=true`. Recipe defaults point to the public `moonshotai/Kimi-K2.6`.
- Keep `trust_remote_code` set to `false` for both model and `dataset.model_assets`, using Transformers'
  native `kimi_k25` implementation. The VLM Trainer forwards `model.trust_remote_code` to `AutoProcessor`.
- `recipes/prepare_kimi_vlm_data.py` generates demo data: eight records by default, with 1024 used by the launcher.
  Override `--dataset.data_path` for real data such as COCO.
- Other scales (1SN/2SN/3SN) require coordinated changes to `accelerator.ep_size` and `fsdp_config`'s
  `dp_shard_size` / `edp_shard_size`. By default, the launcher rejects world sizes other than 512.

## Tests

| Test | Coverage |
|---|---|
| `tests/ut/auto_models/test_kimi_k26_chunk_loss.py` | Chunk Loss binding, idempotence, guards, and numerical agreement |
| `tests/ut/auto_models/distributed/test_kimi_k26_cp_input.py` | CP input sharding contract: windows, position_ids, and masks |
| `tests/ut/data/vlm/test_dynamic_padding.py` | Dynamic padding and packing paths |
| `tests/ut/data/vlm/test_image_max_pixels.py` | Image pixel budgets and media token counts |
| `tests/ut/data/vlm/test_truncate_mode.py` | Truncation policies and sequence-length inference |
| `tests/ut/data/vlm/test_get_batch_cp.py` | CP batch sharding |
