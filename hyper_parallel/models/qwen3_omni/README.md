# Qwen3-Omni Model-Family Integration

**English** | [简体中文](README.zh.md)

Qwen3-Omni is Alibaba's any-to-any multimodal MoE model (text / image / audio / video input, with an
optional speech-generation talker). Its thinker nests a vision tower, an audio tower and a sparse-MoE
decoder; audio output is disabled for training (`enable_audio_output=false`), leaving the thinker as
the trainable module. This directory contains HyperParallel's integration for this family:
stock-modeling fixes, derived-buffer materialization, vision FSDP2 unit declarations, the audio/video
data transformation, and training recipes.

## Registration Identity

| Item | Value |
|---|---|
| HyperParallel family name (`models/<family>/` directory) | `qwen3_omni` |
| HF `config.model_type` | `qwen3_omni_moe` |
| HF `architectures` | `Qwen3OmniMoeForConditionalGeneration` |
| Implementation source | Family modeling source (`modeling_qwen3_omni.py`, stock Transformers 4.57.1 + the four NPU fixes inline), distributed as a codegen `generated/` bundle; the stock Transformers classes serve only the `force_hf: true` path |

The HF checkpoint's `model_type` carries the MoE suffix the family directory does not;
`hyper_parallel/models/registry.py` maps it through `_FAMILY_DIR_ALIASES`
(`qwen3omnimoe → qwen3_omni`). `get_model_adapter()` resolves all three spellings:
`qwen3_omni`, `qwen3_omni_moe`, and `Qwen3OmniMoeForConditionalGeneration`.

## Directory Structure

```text
models/qwen3_omni/
├── __init__.py                      # get_adapter_spec() entry point
├── modeling_qwen3_omni.py           # Family modeling source: stock 4.57.1 qwen3_omni_moe with the four
│                                    #   NPU-training defects fixed inline (training forward, packed audio,
│                                    #   patch-embed Conv3d-to-Linear, deepstack 2-D masks); the codegen
│                                    #   source of truth for the generated/ bundle
├── generated/                       # Codegen bundle built from the modeling source:
│   ├── modeling_Qwen3_Omni_Moe_gen_npu.py   # banner + the modeling body verbatim (the default built path)
│   └── modeling_Qwen3_Omni_Moe_gen_npu.py.diff
├── adapter/
│   ├── __init__.py                  # QWEN3_OMNI_MODEL_TYPES: model_type spellings accepted by runtime guards
│   ├── model_patches.py             # Stock-Transformers fixes for the force_hf path (training forward,
│   │                                #   packed audio, patch-embed Linear routing, deepstack 2-D masks)
│   ├── materialization.py           # Rebuild recipes for derived positional buffers (rotary inv_freq,
│   │                                #   audio sinusoids) — stock CPU fp32 values, declared before sharding
│   ├── omni_randinit.py             # Random-init builder (HyperAutoModelForMultimodalLM.from_config)
│   ├── policies/
│   │   └── sharding.py              # Family planner rules: talker shared_expert_gate REPLICATED,
│   │                                #   isolated modality-subtree roots
│   ├── encoder_parallel.py          # EncoderParallelAdapterSpec: isolated_subtrees for the planner
│   │                                #   (encoder-parallel runtime fails fast — unimplemented)
│   ├── conversion/
│   │   ├── __init__.py              # Exports the family replacement factories
│   │   └── module_replacement.py    # Sparse-MoE block replacement onto the shared GroupedExperts
│   ├── data/
│   │   └── transform_fn.py          # Qwen3OmniTransform: audio/video/image SFT record transform
│   └── registration.py              # ModelAdapterSpec + register_custom_model: replacements +
│                                    #   materialization + stock_model_patches + fsdp_wrap_modules
│                                    #   + sharding_rules + encoder_parallel
└── recipes/
    └── train.yaml                   # Single-node 8-device SFT recipe (optional plan_overrides MoE override)
```

## Integration Details

- **Family modeling source + codegen bundle** (`modeling_qwen3_omni.py` →
  `generated/`): the stock Transformers 4.57.1 `qwen3_omni_moe` modeling with the four
  defects that break NPU training fixed inline — generation-only wrappers without a
  training `forward`, a packed-audio dead branch, a patch-embed Conv3d whose NPU
  backward segfaults (routed through an equivalent Linear — bit-identical forward, same
  weight storage gradient), and a deepstack 3-D-mask joint-branch crash. The codegen
  pipeline compiles this source into the `generated/` bundle (banner + body verbatim,
  `.diff` banner-only); the non-`force_hf` default resolves the family modeling source
  through the custom-model registration. `adapter/model_patches.py` carries the same fixes for the
  `force_hf: true` stock path only; every patch guards on the buggy stock pattern, so
  the fixed modeling is left untouched and the set is idempotent.
- **Strict-plan coverage** (`adapter/policies/sharding.py` + `adapter/encoder_parallel.py`,
  declared through the `sharding_rules` / `encoder_parallel` providers): the omni
  modality periphery (audio tower, vision tower, talker codec stack, waveform decoder)
  has no boundary-template semantics, so the planner would leave 843 trainable
  parameters uncovered. The family rules mark the 20 talker `shared_expert_gate`
  parameters REPLICATED and declare the 8 modality-subtree roots as
  `isolated_subtrees` — each root gets an explicit whole-subtree all-Replicate spec
  (440 module specs total, strict coverage pass).
- **Derived-buffer materialization** (`adapter/materialization.py`, declared through the
  `materialization` provider): `to_empty()` erases non-persistent buffers the checkpoint
  does not store (thinker/vision rotary `inv_freq`, audio sinusoid
  `positional_embedding`). The provider registers rebuild recipes capturing the exact
  stock `__init__` CPU fp32 values; the generic dtype path restores fp32-sourced
  rebuildable buffers after the `model_init_dtype` cast, preserving byte-parity with a
  plain `from_pretrained` model (stock Transformers computes them with explicit
  `.float()`).
- **Vision FSDP2 units** (`fsdp_wrap_modules` provider): the omni `visual` branch lives
  outside the HF decoder-container convention; `patch_embed` and `merger` are declared
  as explicit FSDP2 child units so their all-gather hooks fire on their own `__call__`.
- **Data transformation** (`adapter/data/transform_fn.py`, `Qwen3OmniTransform` +
  `build_qwen3_omni_transform`): audio/video/image SFT records through the shared
  Omni pipeline (`hyper_parallel.data.omni.build_online_omni_mapping_dataset` +
  `data.batching` collation/batching); only the family-specific rendering/encoding
  and the Qwen3-Omni batch fields (`adapter/data/chat_transform.py`,
  `adapter/data/collate_fn.py`) live in the family. The recipe references the
  transform directly through `dataset.data_transform._target_`, so registration
  needs no changes.
- **Sparse-MoE replacement** (`adapter/conversion/module_replacement.py`, declared through the
  `replacements` provider, applied by uncommenting the `plan_overrides` section in
  `recipes/train.yaml`): the stock block routes experts through a per-expert Python loop. The
  declarative override swaps the whole block for a family block that keeps the stock router math
  verbatim (the `gate` Linear instance is reused) and routes the expert compute through the shared
  `components.modules.GroupedExperts` grouped-GEMM module — packed `gate_up_proj` / `down_proj`
  3-D parameters, NPU kernels from `components.functional`. The block's checkpoint converters pack
  the per-expert Linear weights at load time, so the original HF checkpoint loads unchanged. The
  family ships no kernel code of its own; without the override the stock eager loop runs.
- **Compile containers**: the family declares `get_compile_layers()` on the model class
  (`thinker.model.layers` / `talker.model.layers`), satisfying the model-owned contract
  in `distributed.compile`.

## Known Hardware Validation Boundaries (Single-Node 910B2 Measurements, 2026-11)

- **The stock patch-embed `Conv3d` segfaults in NPU backward and is routed through an equivalent
  `Linear`**: the family patch rewrites the vision patch embedding to a mathematically identical
  linear formulation (bit-identical forward, same weight-storage gradient). The stock path must not
  be restored on Ascend; the patch guards on the buggy stock pattern and leaves an already-fixed
  modeling untouched.
- **CPU offload is required at 30B scale on 64 GB devices**: with FSDP2 full sharding over 8 devices
  but no offload, bf16 parameters, gradients and fp32 AdamW states together with activations exceed
  the 64 GB device budget. The recipe enables `fsdp_config.enable_offload: true`; measurements on
  8 × Ascend 910B2 (64 GB) show a peak of roughly 9 GB per device with offload, versus OOM without.
- **`max_seq_len` is bounded by memory, not correctness**: the validated SFT runs used
  `max_seq_len: 1024` with `micro_batch_size: 1` / `global_batch_size: 8`. Longer sequences are
  expected to fit at this scale but are not validated; raise before enlarging batch.
- **The sparse-MoE grouped-GEMM replacement is off by default**: it is applied by uncommenting the
  `plan_overrides` section in `recipes/train.yaml` and routes the expert compute through the shared
  `GroupedExperts` module. The default eager per-expert path is the numerically validated
  configuration; the replacement path was validated for step 0 loss parity (bit-identical against
  the eager path), not for end-to-end convergence.

## Dependencies and Asset Prerequisites

- **The family ships its own modeling source derived from the native Transformers
  implementation**. The bundled `modeling_qwen3_omni.py` is the stock Transformers
  4.57.1 `qwen3_omni_moe` modeling with `trust_remote_code: false` semantics (the
  checkpoint `auto_map` remote code is deliberately not used) plus the four NPU fixes;
  the codegen `generated/` bundle built from it is the default construction path.
  The stock Transformers classes are used directly only under `force_hf: true`.
  Regenerating the bundle after editing the modeling source requires a transformers
  version whose stock classes match the source's baseline.
- **Weights must be BF16**: the integration is validated against the official
  `Qwen/Qwen3-Omni-30B-A3B-Instruct` BF16 release. Loading is strict — key or shape mismatches
  raise errors, which also validates at runtime that the native implementation matches the
  official weight structure.
- **Audio output is disabled for training** (`enable_audio_output: false`): only the thinker
  (vision tower + audio tower + sparse-MoE decoder) is trainable. The talker / code2wav speech
  generation stack is inference-only in this integration.
- The recipe defaults to public Hugging Face resources (`Qwen/Qwen3-Omni-30B-A3B-Instruct`);
  local or offline checkpoints and datasets are passed through dotted overrides on the command
  line, as the launcher does.

## Using the Recipe

`recipes/train.yaml` targets a **single node with 8 Ascend NPUs**: FSDP2 `dp_shard_size: 8`
(`tp = cp = ep = pp = 1`), `GBS 8 = 8 × MBS 1`, `max_seq_len: 1024`, bf16, AdamW 1e-5 cosine.
The end-to-end ScienceQA SFT example bundles the same recipe with a launcher:

```bash
# Single node, 8 devices. Local or offline resources are set through env vars.
MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
DATA_PATH=/path/to/scienceqa/train.json \
CKPT_DIR=/path/to/checkpoints \
    bash hyper_parallel/models/qwen3_omni/recipes/run_train.sh
```

Prerequisites and notes:

- A Qwen3-Omni-30B-A3B BF16 checkpoint (configuration, processor and weights in one directory)
  and a ScienceQA-format annotation file are required. `MODEL_PATH` / `DATA_PATH` / `CKPT_DIR`
  override the recipe defaults without editing the yaml; `N_EPOCHS` scales
  `training.train_iters` (`256 × N_EPOCHS` for the 2048-record subset the launcher comment
  assumes).
- Keep `trust_remote_code` at `false` — the family targets the native Transformers
  implementation.
- The VLM data pipeline requires `tp = cp = pp = 1`; only FSDP2 sharding varies the parallel
  plan at this scale.

## Tests

| Test | Coverage |
|---|---|
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_adapter_contracts.py` | Adapter contract: identity resolution for all three spellings, provider declaration, vision FSDP2 unit naming, patch idempotency, fp32 buffer restoration across dtype casts |
| 8-card step-0 / 16-iter NPU parity runs | Codegen-bundle path vs runtime-patch path: same seed/optimizer/data, step-1 loss dev within bf16 noise (-0.58%), 0 NaN, no step-time regression |
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_moe_replacement_contracts.py` | Sparse-MoE replacement contract: stock-layout validation, packed GroupedExperts construction, checkpoint packing converters, registration marker |
| `tests/ut/auto_models/models/qwen3_omni/test_qwen3_omni_full_network.py` | Full-network: tiny real thinker over both MoE paths — stock eager forward/backward/grad reach, replacement-path packed topology + logits parity + packed gradients, checkpoint converter round-trip (CPU reference kernels; NPU parity via the 8-card step-0 run) |

## Recipes

See [recipes/train.yaml](recipes/train.yaml) for the single-node eight-device SFT recipe.
An end-to-end ScienceQA SFT training launcher lives in
[recipes/run_train.sh](recipes/run_train.sh).
