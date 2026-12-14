# GLM-5.3-Flash training on Ascend A5

This recipe starts the 371,822,658-parameter crop through the standard VLM Trainer.
The crop preserves 34 KDA blocks, 11 indexed attention blocks, the additional MTP
block, the 24-block vision tower, four mHC streams and all 288 routed experts.
The official tokenizer and processor are shared with the released model.
[Crop configuration](config_a5.json) · [Z.ai release](https://huggingface.co/zai-org/GLM-5.3-Flash)

Use Transformers 5.24.1 or a compatible release with native `glm5_next` support.
For single-device cached inference, import `Glm5NextForConditionalGeneration`
directly from `transformers`. The HyperParallel class in
`hyper_parallel.models.glm5_next.modeling_glm5_next` directly constructs the
complete training model, including MTP, packed KDA, KPool attention, grouped
experts, optimized vision projections, mHC and clamped SwiGLU. Decoder, vision
and media-fusion forwards are explicit in that file. Thin GLM wrappers live
beside the model; the recurrent KDA, Ulysses and sparse-attention algorithms live in `components/`.
The training implementation rejects KV-cache decoding.

Use `hyper_parallel.models.glm5_next.modeling_glm5_next.load_model` for Trainer builds.
It passes the job context into model construction before layout and FSDP binding.
The same recipe supports single-device, CP, EP and FSDP training at TP1/PP1.
The model file also declares sharding ownership and FSDP execution units.
The A5 recipe, batch preparation, loss aggregation and replay reader live with
this example.

The recipe configures topology, precision, loss options and operator backends.
`model.indexer_loss_coeff` and `model.query_chunk_size` configure the GLM sparse-attention family directly.
The native packed convolution, KDA and weighted token restoration remain the
portable operator defaults. The visual patch projection retains Conv3d weight
shapes while using linear computation to avoid the CANN convolution-backward
issue. The module selection alone does not establish an accelerator speedup;
performance must be measured on the selected hardware and operator backends.

Supply a local processor directory with the tokenizer payload, and a JSONL file
of `messages` records that end in an assistant reply. Image and video blocks
may refer to local files. The preparation command resolves paths relative to
the source JSONL and uses the native HF processor for images, videos and text.

```bash
python examples/training_demo/glm5_next/prepare_replay.py \
  --input /path/to/train.jsonl \
  --processor /path/to/GLM-5.3-Flash \
  --output /path/to/replay.safetensors \
  --documents-per-record 3 \
  --repeat 24
```

For a decoder with four tokens per KPool, independent document boundaries are
kept even if a pool crosses the CP cut. To launch the fixed replay, run from the
repository root. The recipe initializes in FP32, uses BF16 FSDP parameters,
reduces gradients in FP32 and enables FP32 optimizer main parameters.
With two packed records, repeating them 24 times supplies batches for the
default 12 steps at global batch size four.

```bash
HCCL_DETERMINISTIC=true torchrun --standalone --nproc_per_node=1 \
  --module scripts.train_vl examples/training_demo/glm5_next/train_a5.yaml \
  --dataset.data_path=/path/to/replay.safetensors \
  --dataset.model_assets.pretrained_model_name_or_path=/path/to/GLM-5.3-Flash \
  --checkpoint.checkpoint_dir=/path/to/run
```

| Topology | Processes | Trainer overrides |
| --- | --- | --- |
| Single device | 1 | Recipe defaults |
| CP2 | 2 | `--accelerator.cp_size=2 --fsdp_config.dp_shard_size=2` |
| EP2 | 2 | `--accelerator.ep_size=2 --fsdp_config.dp_shard_size=2` |
| CP2 × EP2 | 4 | `--accelerator.cp_size=2 --accelerator.ep_size=2 --fsdp_config.dp_shard_size=4 --fsdp_config.edp_shard_size=2` |

To save a continuation point, set `--checkpoint.save_steps=2` and keep the same
training and scheduler limits in the prepare and restore launches. Restore from
the written step directory with `--checkpoint.restore_from=/path/to/global_step_2`.
Keep `restore_dataloader_state` enabled for a true continuation. Copy the
[Trainer recipe](train_a5.yaml)
with concrete data and asset paths before running it.

For Online SFT, replace the three dataset targets with
`hyper_parallel.data.omni.build_dataset.build_online_omni_mapping_dataset`,
`hyper_parallel.data.omni.omni_transform.build_auto_processor` and
`hyper_parallel.data.omni.omni_transform.AutoProcessorTransform` respectively.
Point `dataset.data_path` to the JSONL and set
`dataset.model_assets.local_files_only: true`. The same model, media fusion and
target alignment run for both dataset sources.

## Model validation

The [validation manifest](validation.yaml) selects
`Glm5NextTrainingForConditionalGeneration` explicitly. The `glm5_next` model
type also serves the HF-based GLM-5.3-Flash entry. Use the training architecture
as `model.adapter` when updating an existing precision matrix manifest.

Run the structure check and BF16 module comparison from the repository root:

```bash
python -m hyper_parallel.tools.model_integration check \
  --manifest examples/training_demo/glm5_next/validation.yaml
python -m hyper_parallel.tools.model_integration parity \
  --manifest examples/training_demo/glm5_next/validation.yaml --dtype bfloat16 --device cpu
```

The [optimization handoff](analysis/optimization_plan.yaml) records the
operator choices and production precision plan.

## Training objectives

- Main LM predicts the next token. The separate MTP layer uses the next
  position's media-fused embedding and predicts two tokens ahead through the
  same vocabulary projection. Label shifting never crosses document boundaries.
- The model constructs NoPE in the text decoder and MTP using the model-owned
  `GlmNoPEAttention` family. It reuses public KPool routing and latent KV
  communication, but expands KV locally and preserves HF projection, softmax
  and value-matmul order for BF16 gradient compatibility. `model.indexer_loss_coeff` defaults to `0.01`. Set it to zero to disable indexer distillation. The module
  distills the selected complete pools and injects the KL gradient during
  backward. The reported LM and MTP losses are the two cross-entropies.
- The mixed decoder passes global `cu_seq_lens` to both attention types. KDA
  resets convolution and recurrence at document boundaries. KPool uses the
  same boundaries and skips padding via `document_lengths`.

Trainer weights the LM and MTP loss by valid input tokens. With CP, the loss
adapter sums the contributions before token weighting so the injected KL
follows the full sample weight, even when a rank has only padding. The recipe
selects native pooled indexer and KL backends. GLM NoPE uses query-chunked
masked Torch attention; the shared absorbed block-sparse backend is not used.
Expanding KV preserves HF rounding boundaries but increases local activation
storage; no memory or throughput improvement is claimed for this correction.
The upstream [GLM-5.3-Flash recipe](../../../hyper_parallel/models/glm5_3_flash/README.md)
provides the separate HF-based sparse attention reference.

For pretrained-weight validation with the DCP loader, use a local copy of the
[official BF16 checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16).
Set `--model.config_path=null` and
`--model.checkpoint_path=/path/to/GLM-5.3-Flash-BF16`.
The crop validates training and structure at reduced width.
