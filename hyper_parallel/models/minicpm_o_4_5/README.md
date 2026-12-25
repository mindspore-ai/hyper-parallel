# MiniCPM-o 4.5

This directory integrates [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5)
training into HyperParallel, following LlamaFactory's `minicpm_o` chat template and
`MiniCPMVPlugin` multimodal preprocessing. The training entry constructs HyperParallel's
locally registered `MiniCPMO` model (`model_type=minicpmo`, `architectures=["MiniCPMO"]`),
which wraps the upstream Qwen3 text decoder, SigLIP vision encoder, perceiver resampler,
Whisper audio encoder, and TTS branch.

## Layout

```text
hyper_parallel/models/minicpm_o_4_5/
├── __init__.py                          # adapter-spec accessor (model_type minicpmo)
├── minicpm_o_4_5_spec.py                # identity/custom-model registration + providers
├── materialization.py                   # Qwen3 RoPE + Resampler pos_embed rebuild recipes
├── sharding.py                          # planner-isolated multimodal periphery
├── modeling/                            # local copy of upstream modeling (HP-compatible)
├── data/
│   ├── chat_transform.py                # ChatML rendering + multimodal encoding
│   ├── transform_fn.py                  # OmniDataTransform adapter + path resolution
│   ├── collate_fn.py                    # per-sample media + ragged audio feature alignment
│   ├── duplex_transform.py              # EmiliaDuplex 80 ms -> 100 ms full-duplex timeline
│   ├── duplex_collate_fn.py             # full-duplex inputs/labels/yield alignment
│   └── duplex_dataset.py                # lazy parquet row-group dataset
└── recipes/
    ├── train.yaml                       # single-node, 8-device FSDP SFT recipe
    ├── run.sh
    ├── train_duplex_interleaved.yaml    # EmiliaDuplex full-duplex audio recipe
    └── run_duplex.sh
```

## Source and compatibility changes

`modeling/` copies upstream `openbmb/MiniCPM-o-4_5` at revision
`fb09628e98b1f55d8d5b863e0eccfcdd11bff499` and keeps the upstream Apache-2.0 notice.
HyperParallel-specific changes:

1. `MiniCPMO.forward` accepts both the upstream `data` dictionary and HyperParallel's flat
   Omni keyword batch.
2. `MiniCPMWhisperEncoderLayer` tolerates Transformers 5.x `WhisperAttention` returning the
   two-tuple `(attn_output, attn_weights)`.
3. `MiniCPMWhisperEncoder` keeps `embed_positions.weight` trainable instead of accepting the
   Transformers 5.x freeze, matching the released 4.51/LlamaFactory training contract.
4. Fixed the non-streaming audio branch indentation in `get_omni_embedding`, which upstream
   only wrote back for the last batch element, so audio gradients now reach every sample.
5. Added `MiniCPMO.from_config` (removed from Transformers 5.x `PreTrainedModel`), calls
   `post_init()` from `__init__`, and initializes the resampler's raw parameters so the
   meta → `to_empty` build path stays finite.
6. `MiniCPMOConfig` defaults `architectures` to `["MiniCPMO"]` for config-first builds.

The checkpoint directory must still contain the upstream remote-code files
(`configuration_minicpmo.py`, `processing_minicpmo.py`, `tokenization_minicpmo_fast.py`);
`trust_remote_code: true` is used for config/processor loading while the model class itself
comes from HyperParallel's registered local `MiniCPMO`.

## Adapter providers

| Provider | Location | Role |
| --- | --- | --- |
| `materialization` | `materialization.py` | Rebuilds the Qwen3 `inv_freq` / `original_inv_freq` and resampler 2D sincos `pos_embed` non-persistent buffers after `to_empty()` |
| `fsdp_wrap_modules` | `minicpm_o_4_5_spec.py` | Decoder/vision/audio repeated layers are discovered generically; patch embedding, resampler, audio projections stay on the root FSDP unit |
| `encoder_parallel` | `sharding.py` | Declares `vpm`, `resampler`, `apm`, `audio_projection_layer`, `tts` as planner-isolated all-Replicate modality subtrees; the encoder-parallel runtime is not implemented and fails fast |

The Qwen3 decoder uses the generic planner naming rules. The current recipe exercises only
FSDP2 data parallelism (TP=CP=EP=PP=1); TP/CP/EP and multi-node topologies are not
numerically validated yet.

## Data pipeline

- `chat_transform.py` renders the LlamaFactory `minicpm_o` ChatML template (same default
  system prompt), expands `<image>` / `<audio>` / `<video>` into the processor's slice/audio
  token spans, and supervises only assistant replies plus their trailing `<|im_end|>`.
  Both top-level media lists and content-list messages are accepted.
- Images are size-regularized like LlamaFactory. Audio is decoded to 16 kHz mono float32
  (`soundfile`/`librosa` when installed, standard-library WAV fallback, scipy resampling).
  Video is sampled at `video_fps` with OpenCV and encoded with `max_slice_nums=2` and
  `use_image_id=False`; mixing images and videos in one conversation is rejected.
- `transform_fn.py` anchors relative media paths to the online source file.
- `collate_fn.py` keeps `pixel_values`, `tgt_sizes`, `image_bound`, `audio_bounds`, and
  `audio_feature_lens` as per-sample lists and right-pads ragged audio features to the
  batch's longest mel length before concatenating audio segments.

## Single-node training

Prepare a local HF checkpoint (including remote-code files, processor, and all weights) and
a JSON/JSONL SFT file with `messages` and optional `images` / `audios` / `videos`. Replace
`/path/to/...` in `recipes/train.yaml`, then from the repository root:

```bash
bash hyper_parallel/models/minicpm_o_4_5/recipes/run.sh
```

`NPROC_PER_NODE` overrides the default 8 workers. The recipe uses single-node FSDP
(`dp_shard_size: 8`), parameter offload, full activation checkpointing, BF16 initialization,
and `init_tts: false` (matching LlamaFactory's training configuration). `max_steps: 16` is a
short bring-up run, not numerical acceptance.

## Full-duplex audio training (EmiliaDuplex)

`data/duplex_transform.py` consumes the schema of
`EmiliaDuplex/data/qa/p000/training-*.parquet`:

- each row's `audio` is a 16 kHz stereo FLAC (left = user channel, right = assistant channel);
  training takes the user channel (`audio_channel: 0`). FLAC decoding requires the optional
  `soundfile` package (`pip install soundfile`).
- `turns[].assistant_text` and `reply_decision_frame` / `assistant_start_sample` /
  `assistant_end_sample` locate each reply on the 80 ms clock. Parquet `token_id`s belong to the
  AmphionLive tokenizer, so prompt and assistant text are re-encoded with the MiniCPM-o tokenizer.
- MiniCPM-o's Whisper encoder + projector emits 10 Hz audio tokens (one per 100 ms). Assistant
  tokens are assigned to audio-token steps by timestamp; the 80 ms `yield_labels` are resampled
  onto the 100 ms grid (positive if any covered frame is `1`, masked when all covered frames are
  `-1`).
- each sample is serialized as `prompt + (audio_token, output_tokens)*`: text tokens use causal
  next-token CE with optional per-token `duplex_frame_weights`, while the LLM hidden state at
  every audio token scores the existing `<|listen|>` / `<|speak|>` vocabulary rows and applies
  a pos-weighted BCE against the yield target.
- by default the sequence is processed in `duplex_chunk_size: 128` chunks with a persistent
  `_ChunkSnapshotCache` KV cache and `duplex_bptt: 4` truncated-BPTT windows (cache and previous
  hidden are detached at window boundaries while cache history values are kept). Text loss is
  aggregated from per-window means weighted by token counts. `duplex_streaming: false` falls
  back to the single-pass padded forward for comparison; `duplex_yield_loss_weight: 0.1`
  controls the yield family. These knobs are passed through `config_overrides`.

Launch:

```bash
bash hyper_parallel/models/minicpm_o_4_5/recipes/run_duplex.sh
```

Replace the checkpoint, processor, and `data_path` placeholders in `recipes/train_duplex.yaml`
with local paths. The recipe uses single-node FSDP2 (TP=CP=EP=PP=1) aligned with duplex_stream:
FP32 initialization, parameter offload disabled, `comm_fusion` enabled, weight decay 0.01 and
warmup 1; `max_steps: 16` is a short bring-up. `duplex_dataset.py` indexes only aligned rows
(`timing_status=training_aligned`, non-zero `sampling_weight`) and lazily reads one parquet row
group at a time. The p000 shards supervise assistant text CE plus yield decision BCE (with
per-token `duplex_frame_weights`); they carry no audio-code targets, so the audio-code CE
family is not enabled.

## Validation status

CPU unit tests cover spec resolution/provider contracts, local flat-batch forward/backward
with vision/audio/text gradient paths, `HyperAutoModelForMultimodalLM.from_config` with
derived-buffer rebuild, assistant-only label masking/padding, and collator audio alignment.

- full-duplex transform/collator timeline construction, yield resampling, and padding;
- chunked streaming forward/backward with KV cache/BPTT detachment and loss equivalence to
  the full-sequence forward;
- full-duplex forward/backward updating the LLM, audio encoder, and `<|listen|>`/`<|speak|>` rows.

The real 9B checkpoint has not been run on an 8-device Ascend NPU; full numerical and
checkpoint-resume acceptance must follow the
[model integration validation guide](../../../docs/guide/trainer/model_integration_validation.md).
