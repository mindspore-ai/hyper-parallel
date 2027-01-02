# Integrating a multimodal model with LEGO and Encoder Parallel

**English** | [简体中文](multimodal_integration.zh.md) | [Model training](README.md)

Suppose one optimizer update contains four microbatches of images, audio, and text. The vision tower should process two microbatches at a time, the audio tower should process all four together, and the language model should train on one microbatch at a time. Three decisions control this setup.

| Decision | Responsible component | Qwen3-Omni example |
| --- | --- | --- |
| Which ranks work on the same input? | [Encoder Parallel](../distributed/encoder_parallel/README.md) distributes media and routes features back to their consumers. | Two ranks work on one image. Short audio clips travel intact. |
| Which microbatches share an encoder call? | [LEGO](../lego/lego_schedule.py) schedules encoder passes and decoder steps. | Two vision forwards, one audio forward, four decoder steps. |
| Which weights must a call gather and reduce? | The [FSDP configuration guide](fsdp_configuration.md) explains parameter ownership and communication. | With separate roots, vision backward enters only the vision root. |

For a supported model, start with the complete recipe in section 1. For a new model, first verify ordinary end-to-end training, then follow sections 2 through 5.

## 1. Start with a working recipe

Copy the [complete Qwen3-Omni recipe](qwen3_omni/recipe/train_lego.yaml). Set local paths for the model, processor, and samples. Keep the rest of the trainer, data, loss, and optimizer settings. This excerpt focuses on scheduling and parallelism.

```yaml
training:
  global_batch_size: 16
  micro_batch_size: 1
  manual_gc: true
  gc_steps: 100

accelerator:
  tp_size: 2
  cp_size: 1
  ep_size: 1
  pp_size: 1
  sequence_parallel: false
  loss_parallel: false
  encoder_parallel:
    vision:
      enabled: true
      encoder_cp_size: 2
    audio:
      enabled: true
      encoder_cp_size: 1

lego:
  schedule: interleaved_1f1b
  group_size:
    vision: 2
    audio: 4
```

1. On eight devices, decoder TP is 2 and CP and PP are 1, giving DP 4. Each DP replica sees `16 / (4 × 1) = 4` microbatches per update. LEGO group sizes count microbatches. By default each size must divide the count. Set `lego.allow_partial_groups: true` to allow a smaller final group.
2. Each replica has `CP × TP = 2` ranks available for each modality. Each `encoder_cp_size` must divide 2. Vision CP 2 lets the ranks cooperate. Audio CP 1 lets them work on separate clips. An audio group size of 4 determines how many microbatches share a call.
3. Keep the sharding settings in the original recipe. Use the [FSDP guide by model type](fsdp_configuration.md) when changing the device layout. Vision grouping can change independently.
4. Qwen3-Omni requires decoder `cp_size: 1` and `sequence_parallel: false`. For long clips with independent attention windows, try audio CP 2. A single short clip may leave the second rank with no window to process.

## 2. Follow the stages through one update

[VLMTrainer](../trainer/vlm_trainer.py) binds the adapter during model construction. [LegoRuntime.from_model](../lego/lego_runtime.py) retrieves it. The scheduler decides when to run each stage.

For section 1, [compile_plan](../lego/lego_schedule.py#L148) produces this sequence. Numbers are zero-based microbatch indices. Each decode includes forward and backward for that microbatch.

```text
vision forward(0,1) → audio forward(0,1,2,3) → decode(0) → decode(1) → vision backward(0,1)
vision forward(2,3) → decode(2) → decode(3) → audio backward(0,1,2,3) → vision backward(2,3)
end of window → one optimizer update
```

After decode 1, the first pair of images has all its gradients. Audio still needs contributions from decodes 2 and 3.

1. On an encoder call, `stage.forward(group, upstream)` receives a microbatch group and upstream features.
2. For decoding, the [trainer](../trainer/vlm_trainer.py) passes inputs with the injected features to `adapter.decoder_forward` or calls the original model when there is no separate decoder entry point.
3. All ranks use the same declarations. If a rank has no image, its peers may still have gradients. Keep zero-gradient dependencies for empty shards and the stage’s zero-contribution reductions.

## 3. Register three entry points for a new model

First run a forward pass, backward pass, and update using the same data in ordinary training. Add three fields to the model's [ModelAdapterSpec](adapter_spec.py), keeping the existing loading, sharding, and loss settings. This helper assumes the decoder already accepts `RoutedVision`. Register the returned spec under the model's `model_type` in the [registry](registry.py).

```python
from dataclasses import replace
from functools import partial

from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def add_multimodal_support(spec, get_encoder_parallel_spec):
    return replace(
        spec,
        encoder_parallel=get_encoder_parallel_spec,
        fsdp_plan=spec.fsdp_plan or transformer_fsdp_plan,
        lego=partial(bind_routed_vision, module_paths=("model.visual",)),
    )
```

[Qwen3.5](qwen3_5/qwen3_5_spec.py) supplies a custom wrapping plan. See the [FSDP configuration guide](fsdp_configuration.md) to choose or customize `fsdp_plan`.

### Choose an Encoder Parallel adapter

The `encoder_parallel` factory returns an [EncoderParallelAdapterSpec](../distributed/encoder_parallel/contracts.py#L85). Supply the isolated encoder subtrees, vision attention path pattern, expected attention type, and a `bind` function for the built model. Match the bridge to the model's handling of media.

| Model behavior | Reference | Implementation |
| --- | --- | --- |
| The tower emits hidden states for a separate projector. | [QwenVisionBridge](qwen3_5/components/encoder_parallel.py), [bind_routed_vision](../lego/routed_vision.py) | Parse media, pack shards, and implement `encode_local` and `project`. Insert features from `RoutedVision` by media ID and row offset. |
| The tower projects internally and may emit several levels of features. | [OmniVisionBridge](qwen3_omni/encoder_parallel.py), [parallel registration](qwen3_omni/sharding.py#L66) | Set `integrated_projection=True`. Implement `encode_vision` and `restore_features` to recover each modality's main features and the DeepStack features injected at successive decoder layers. |
| The native tower accepts only complete media. | [WholeMediaBridge](whole_media.py), [Qwen3-VL-MoE registration](qwen3_vl_moe/adapter/registration.py) | Implement `encode_group` and use vision CP 1. Ranks can divide whole images. Splitting one image additionally requires distributed attention, correct positions and padding, projection, and row restoration. |
| The model has an audio tower. | [bind_audio](qwen3_omni/encoder_parallel.py#L52), [audio dispatch](../distributed/encoder_parallel/audio.py) | Return an `AudioLayout` with the mel bin count, mapping from frames to output token counts, and independent window length. Use audio CP 1 when the attention windows depend on each other. |

When Ulysses splits a vision sequence, the number of heads in each of Q, K, and V must be divisible by vision CP. This is the attention override from the [Qwen3.5 recipe](qwen3_5/recipes/train_lego.yaml). Use your model's own paths and implementation and keep its other overrides. A model that constructs compatible attention directly can keep doing so.

```yaml
plan_overrides:
  - match: model.visual.blocks.*.attn
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.models.qwen3_5.components.encoder_parallel.replace_vision_attention
```

The [vision exchange helper](../distributed/encoder_parallel/vision_exchange.py) can batch equal-shaped Q, K, and V and several images in a bucket. For rows arriving as `[A0, B0, A1, B1]`, it computes attention separately for `[A0, A1]` and `[B0, B1]`, then returns rows to their source ranks. With `packed_attention`, each microbatch has its own tail padding. The common vision adapter runs each plan separately in that case, so a LEGO group may require several kernel calls.

### Implement the LEGO entry point

The `lego` factory receives the built model and returns a [LegoAdapter](../lego/lego_stage.py) that binds existing model calls to stages. See the [Omni adapter](qwen3_omni/lego_adapter.py#L110) for a two-tower implementation. This helper takes a model and three callbacks. Each encoder callback has the signature `encode(model, batches, upstream)`.

```python
from functools import partial

from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage


def bind_towers(model, *, encode_vision, encode_audio, build_decoder_inputs):
    return LegoAdapter(
        stages=(
            LegoStage("vision", partial(encode_vision, model), module_paths=("thinker.visual",)),
            LegoStage("audio", partial(encode_audio, model), module_paths=("thinker.audio_tower",)),
        ),
        build_decoder_inputs=build_decoder_inputs,
        supports_encoder_parallel=True,
    )
```

- Bind the three callbacks with `partial` so the factory takes only `model`. Skip encoder computation when the decoder receives prepared features. Custom loops should call `adapter.decoder_forward` when available and use the original model otherwise.
- List the complete parameter subtrees relative to the root in `module_paths`. Include external projectors. For example, [Kimi K3](kimi_k3/kimi_k3_spec.py) uses `("vision_tower", "mm_projector")`. One stage can use several smaller FSDP units.
- Remaining subtrees belong to the decoder. If only the decoder uses the direct parameters of a shared parent, list their full names in `ModelAdapterSpec.lego_decoder_params` as in [DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py). Unknown or overlapping paths raise an error. Missing declarations, tied parameters across stages, or undeclared direct parameters on a split parent keep whole-model wrapping. In that case, call the encoder through `model(...)` to enter the whole-model root. If a stage borrows another stage’s weights without registering an alias, leave the paths empty and use this whole-model entry point.
- Return a list with one mapping of names to tensors per input microbatch, in input order. Keep empty entries. Empty distributed shards must preserve the framework's zero-gradient dependency and collective participation so peers can finish backward. Set `supports_encoder_parallel=True` only after the adapter can consume distributed inputs.

## 4. Trace one microbatch's features and gradients

For Omni microbatch 0, suppose the image yields two merged tokens with one DeepStack level, audio yields two tokens, and H is the hidden width.

| Event | Data flow |
| --- | --- |
| Prepare a microbatch | The [input adapter](../distributed/encoder_parallel/batch_input.py) and model batch processor prepare media plans and local shards. Vision uses `encoder_parallel_plan` and `encoder_parallel_inputs`. Distributed audio uses `encoder_audio`. |
| Return encoder outputs | Vision returns `{"image": [2, 2, H]}`. The middle dimension holds the main and DeepStack features in order. Audio returns `{"audio": [2, H]}`. Brackets denote tensor shapes. |
| Hand features to the decoder | [FeatureBridge.publish / consume](../lego/lego_bridge.py) store features and original gradient edges by stage and microbatch, then supply independent leaf tensors. `build_decoder_inputs(batch, features)` assembles `lego_features` and preserves grid and position metadata. |
| Finish decoder backward | `collect` reads the leaves' `.grad` values and accumulates contributions from all consumers. |
| Run encoder backward | `backward` sends the collected gradients through the saved edges into the original encoder. Frozen parameters need no reduction. A frozen layer can still transmit gradients to an earlier trainable stage. |

Start with `lego.feature_policy: keep`. When memory is tight, evaluate `cpu_offload` and `recompute` separately. This setting manages features and their computation graph. `fsdp_config.enable_offload` manages sharded state.

## 5. Validate the integration

Run from the repository root after following the [installation guide](../../docs/installation.md) and preparing the complete recipe with enough samples. The commands measure ordinary training, LEGO training, and a grouping sweep. Both comparison runs enable Encoder Parallel.

```bash
recipe=hyper_parallel/models/qwen3_omni/recipe/train_lego.yaml
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" --baseline
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe"
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" --vision-groups 1 2 4 --training.max_steps=28
```

| Check | How to verify |
| --- | --- |
| Wrapping and fusion | Follow the [FSDP guide](fsdp_configuration.md) to check parameter ownership, actual calls and fused units for each stage. |
| Schedule and inputs | Inspect `runtime.plan(4).operations`. Record a timeline with `lego.trace_dir`. Cover multiple images, variable-length audio, text-only microbatches, a rank with no media, padding, and DeepStack. Check feature row order and placeholder counts. |
| Numerics and freezing | Start independent processes with the same initial weights, seed, and sample order. If needed, add `--training.enable_full_determinism=true` to both runs. Compare loss, per-parameter gradients before optimizer preparation, and weights after several updates. Test full training, frozen towers, a frozen decoder, and projector-only training. Check that frozen weights stay fixed and the target parameters receive gradients. |
| Performance | The [benchmark](../../examples/training_demo/lego/benchmark.py) reports the slowest rank per update. Examine peak memory and profiler counts for AllGather, ReduceScatter, and AllToAll. The sweep continuously updates weights. Repeat numerical checks independently for the selected group size. For manual GC every 100 steps, run at least 200 steps and include the cost of both collections. |

See the tests for [recipes and schedules](../../tests/ut/lego/test_training_recipes.py), [wrapping plans](../../tests/ut/auto_models/distributed/fsdp/test_fsdp_plan.py), [independent roots](../../tests/ut/lego/test_stage_roots.py), and [two-device audio and FSDP gradient comparisons](../../tests/st/lego/test_lego_hccl.py). The [recipe notes in Chinese](../../docs/design/lego/lego_training_recipes.md) cover additional models and measurement limits.
