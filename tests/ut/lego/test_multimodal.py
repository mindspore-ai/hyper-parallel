# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Check real multimodal forwards, not only the presence of a factory."""

import json
from collections.abc import Callable
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import pytest
import torch

from hyper_parallel.components.ops import ops
from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
from hyper_parallel.data.parallel import TPBatchBroadcaster
from hyper_parallel.distributed.encoder_parallel import EncoderParallelConfig, build_encoder_parallel_runtime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.models.registry import get_model_adapter, resolve_model_adapter


@pytest.mark.parametrize("name", [
    "deepseek_v41", "glm5_next", "kimi_k3", "qwen3_5", "qwen3_5_moe", "qwen4_exp",
    "kimi_k26", "qwen4_moe", "qwen3_vl_moe", "qwen3_omni_moe",
])
def test_registered(name):
    spec = get_model_adapter(name)
    assert spec is not None and spec.lego is not None and spec.encoder_parallel is not None


def _qwen_vl():
    from transformers import Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration

    config = Qwen3VLMoeConfig(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=4,
                         num_experts_per_tok=2, moe_intermediate_size=16, max_position_embeddings=128,
                         rope_parameters={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
                           patch_size=2, temporal_patch_size=2, num_position_embeddings=16,
                           spatial_merge_size=2, deepstack_visual_indexes=[0]),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
    )
    config._attn_implementation = "eager"
    return Qwen3VLMoeForConditionalGeneration(config)


def _whole_batches(name):
    if name == "kimi":
        from tests.ut.auto_models.test_kimi_k26_chunk_loss import _tiny_model
        model = _tiny_model()
        image, video = model.config.image_token_id, model.config.video_token_id
        shape = (3, 14, 14)
    else:
        model = _qwen_vl()
        image, video = 120, 121
        shape = (24,)
    ids = torch.tensor([[1, image, image, video, 2]])
    mixed = dict(input_ids=ids, image_grid_thw=torch.tensor([[1, 2, 4]]),
                 pixel_values=torch.randn(8, *shape), video_grid_thw=torch.tensor([[1, 2, 2]]),
                 pixel_values_videos=torch.randn(4, *shape))
    single = dict(input_ids=torch.tensor([[1, image, 2]]), image_grid_thw=torch.tensor([[1, 2, 2]]),
                  pixel_values=torch.randn(4, *shape))
    batches = [mixed, single, {"input_ids": torch.tensor([[1, 2]])}]
    for batch in batches:
        batch["use_cache"] = False
        batch["position_ids"] = torch.arange(batch["input_ids"].size(1)).unsqueeze(0)
    return model.eval(), batches


def _transport_single(model, batches, config=None):
    mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=(0,), init_backend=False)
    context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                              pp_size=1, sequence_parallel=False, loss_parallel=False,
                              tp_world_size=1, tp_source_rank=None)
    runtime = build_encoder_parallel_runtime(config=config or EncoderParallelConfig(enabled=True),
                                            mesh_context=context,
                                            model=model, model_adapter_spec=resolve_model_adapter(model),
                                            execution_options={"micro_batch_size": 1})
    transport = EncoderParallelBatchTransport(runtime=runtime)
    broadcaster = TPBatchBroadcaster(context, torch.device("cpu"))
    prepared = []
    for batch in batches:
        inputs, shards = transport(batch, broadcaster)
        prepared.append({**inputs, **shards})
    return prepared


def _reference(model, batches):
    outputs = []
    for batch in batches:
        scores = model(**batch).logits
        scores.square().mean().backward()
        outputs.append(scores.detach())
    gradients = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return outputs, gradients


def _run(model, prepared, outputs, gradients, world=1):
    runtime = LegoRuntime.from_model(model, LegoConfig("interleaved_1f1b", {"vision": len(prepared)}))

    def _decode(index, features):
        inputs = runtime.adapter.build_decoder_inputs(prepared[index], features)
        logits = model(**inputs).logits
        torch.testing.assert_close(logits, outputs[index], atol=2e-6, rtol=2e-5)
        logits.square().mean().backward()

    runtime.run_window(prepared, _decode)
    for key, param in model.named_parameters():
        if key in gradients:
            assert param.grad is not None, key
            if world > 1:
                torch.distributed.all_reduce(param.grad)
            torch.testing.assert_close(param.grad / world, gradients[key], atol=2e-6, rtol=1e-4, msg=key)
    model.zero_grad(set_to_none=True)


def test_deepstack_survives_decoder_input_rebuild():
    """FSDP must see, rebuild and differentiate every level for both images."""
    from torch.utils._pytree import tree_map

    from hyper_parallel.models.whole_media import WholeMediaBridge

    bridge = WholeMediaBridge(_qwen_vl())
    batch = {"image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 4]])}
    rows = torch.randn(3, 2, 32, requires_grad=True)
    inputs = bridge.decoder_inputs(batch, {"image": rows})
    rebuilt = tree_map(torch.clone, inputs)["mm_encoder_outputs"]["image"]
    main = torch.cat(rebuilt.pooler_output)
    deep = torch.cat(rebuilt.deepstack_features[0])
    torch.testing.assert_close(main, rows[:, 0])
    torch.testing.assert_close(deep, rows[:, 1])
    (main.sum() + deep.sum()).backward()
    torch.testing.assert_close(rows.grad, torch.ones_like(rows))


@pytest.mark.parametrize("name", ["qwen", "kimi"])
def test_whole_media(name):
    torch.manual_seed(11)
    model, batches = _whole_batches(name)
    expected = _reference(model, batches)
    try:
        prepared = _transport_single(model, batches)
        for batch, scores in zip(prepared, expected[0]):
            torch.testing.assert_close(model(**batch).logits, scores, atol=2e-6, rtol=2e-5)
        _run(model, prepared, *expected)
        _run(model, batches, *expected)
    finally:
        _DEVICE_MESH_MAP.clear()


@pytest.mark.parametrize("moe", [False, True])
def test_qwen35_routed(moe):
    from tests.ut.auto_models.models.qwen3_5.test_encoder_parallel import (
        TestQwenEncoderTransport, _tiny_model, _batch, OmniParallelBatch, DataLoaderParallelContext,
    )
    model = _tiny_model(moe=moe)
    try:
        runtime = TestQwenEncoderTransport()._runtime(model)
        # The replacement-only fixture does not supply Trainer's model_spec.
        model._hp_model_adapter_spec = get_model_adapter(model.config.model_type)
        get_batch = OmniParallelBatch(mesh_context=runtime.mesh_context, device="cpu",
                                      dataloader_context=DataLoaderParallelContext())
        get_batch.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        batches = [_batch(True), _batch(True), _batch(False)]
        prepared = [get_batch(iter([batch]))[0] for batch in batches]
        for batch in [*batches, *prepared]:
            batch["use_cache"] = False
        _run(model, prepared, *_reference(model, batches))
    finally:
        _DEVICE_MESH_MAP.clear()


def _qwen4_moe():
    pytest.importorskip("transformers.models.qwen4_moe")
    import transformers
    from tests.ut.models.qwen4_moe_exp.test_registration import build_model, _text_config

    config = transformers.AutoConfig.for_model(
        "qwen4_moe", text_config=_text_config().to_dict(),
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
                       "out_hidden_size": 32, "patch_size": 4, "spatial_merge_size": 1,
                       "temporal_patch_size": 2, "num_position_embeddings": 16},
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
        architectures=["Qwen4MoeForConditionalGeneration"],
    )
    model = build_model(config, attn_implementation="eager").eval()
    ids = torch.tensor([[1, 122, 120, 120, 120, 120, 123, 2]])
    batches = [dict(input_ids=ids, pixel_values=torch.randn(4, 96), image_grid_thw=torch.tensor([[1, 2, 2]]),
                    mm_token_type_ids=(ids == 120).long(), use_cache=False) for _ in range(2)]
    return model, batches


def test_qwen4_moe():
    """Check pooled image rows with the optional Qwen4-MoE dependency."""
    model, batches = _qwen4_moe()
    try:
        expected = _reference(model, batches)
        _run(model, _transport_single(model, batches), *expected)
    finally:
        _DEVICE_MESH_MAP.clear()


def _deepseek():
    from hyper_parallel.models.deepseek_v41.data.image_processor import image_token_types
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
    from tests.ut.auto_models.models.deepseek_v41.test_modeling_deepseek_v41 import _config

    config = _config()
    config.v41_vision_enabled = True
    # Disable the unrelated Engram asset dependency for this CPU crop.
    with patch("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
               mock_open(read_data='{"layer_ids": []}')):
        model = DeepseekV41ForCausalLM(config)
    batch = dict(input_ids=torch.zeros(1, 8, dtype=torch.long), token_types=image_token_types(2, 2)[None],
                 pixel_values=torch.randn(4, 3, 2, 2), image_patch_offsets=torch.tensor([0, 4]),
                 image_vit_grid_hw=torch.tensor([[2, 2]]), image_llm_grid_hw=torch.tensor([[2, 2]]),
                 image_batch_indices=torch.tensor([0]), image_token_starts=torch.tensor([0]))
    return model, batch


def _glm():
    from transformers import Glm5NextConfig
    from hyper_parallel.models.glm5_next import Glm5NextForConditionalGeneration
    from tests.ut.auto_models.models.glm5_next import test_glm5_next_encoder_parallel_ut as glm

    # Use the documented crop, with one recurrent and one indexed layer.
    readme = files("hyper_parallel.models.glm5_next").joinpath("README.md").read_text(encoding="utf-8")
    params = json.loads(readme.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0])
    text = params["text_config"]
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        text[key] = text[key][2:4]
    text.update(num_hidden_layers=2, n_routed_experts=8, vocab_size=128, pad_token_id=0,
                index_topk=8, use_grouped_experts=False, mtp_weight=0, indexer_loss_coeff=0)
    config = Glm5NextConfig(**params)
    config.image_token_id = 99
    model = Glm5NextForConditionalGeneration.from_config(config, attn_implementation="eager").float()
    batch = glm._make_batch(config.vision_config, [(1, 4, 4)], sequence_length=16)
    batch["input_ids"][:, :4] = config.image_token_id
    return glm._install_replacement(model), batch


def _qwen4_exp():
    from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from tests.common.qwen4_exp_config import tiny_config
    from tests.ut.auto_models.models.qwen4_exp.test_encoder_parallel import install_replacement

    model = install_replacement(Qwen4ExpForConditionalGeneration(tiny_config()))
    ids = torch.tensor([[10, 502, 500, 503] + list(range(11, 23))])
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(4, 1536),
                 image_grid_thw=torch.tensor([[1, 2, 2]]), mm_token_type_ids=ids.eq(500).int(),
                 image_token_starts=torch.tensor([2]), use_cache=False)
    return model, batch


def _kimi_k3():
    from tests.ut.auto_models.models.kimi_k3.conftest import k3_config
    from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration

    model = KimiK3ForConditionalGeneration(k3_config.__wrapped__())
    batch = dict(input_ids=torch.ones(1, 16, dtype=torch.long), pixel_values=torch.randn(48, 3, 2, 2),
                 image_grid_thw=torch.tensor([[2, 4, 4], [1, 4, 4]]), image_token_starts=torch.tensor([3, 11]))
    return model, batch


_ROUTED_MODELS = {"deepseek_v41": _deepseek, "glm5_next": _glm, "qwen4_exp": _qwen4_exp, "kimi_k3": _kimi_k3}


def check_routed_group(name: str, transport: Callable) -> None:
    """Compare full decoders and local gradients on identical Encoder Parallel layouts."""
    previous = ops.get_backends()
    try:
        ops.set_backends({"pooled_indexer": "native", "block_sparse_mla": "native",
                          "pooled_indexer_kl": "native", "rms_norm": "native"})
        torch.manual_seed(55)
        model, batch = _ROUTED_MODELS[name]()
        model._hp_model_adapter_spec = get_model_adapter(name)
        model.eval()
        pair = [batch, dict(batch, pixel_values=batch["pixel_values"] * -0.5)]
        prepared = transport(model, pair)
        expected = _reference(model, prepared)
        _run(model, prepared, *expected)
    finally:
        ops.set_backends(previous)


@pytest.mark.parametrize("name", _ROUTED_MODELS)
def test_routed_model(name):
    """Verify the routed features reach each model's own decoder once."""
    try:
        check_routed_group(name, _transport_single)
    finally:
        _DEVICE_MESH_MAP.clear()


def test_independent_audio_windows():
    """An attention window is indivisible, even when CP exceeds the window count."""
    from hyper_parallel.distributed.encoder_parallel.audio import assign_audio

    assert assign_audio([80, 50, 20], 2, 2, 200) == ((80, 50, 20), (0, 1, 1))
    assert assign_audio([80], 2, 2, 200, first_rank=1) == ((80,), (1,))
    assert assign_audio([317, 100], 4, 2, 200) == ((200, 117, 100), (0, 1, 2))
    assert assign_audio([317, 100], 2, 1, 0) == ((317, 100), (0, 1))
    with pytest.raises(ValueError, match="independent attention windows"):
        assign_audio([317], 2, 2, 0)
    with pytest.raises(ValueError, match="divide"):
        assign_audio([317], 2, 3, 200)


def test_audio_policy_validation():
    """A vision-only model cannot silently accept audio parallelism."""
    from hyper_parallel.distributed.encoder_parallel.audio import pack_audio

    config = EncoderParallelConfig.from_mapping({"audio": {"encoder_cp_size": 2}})
    assert config.enabled and not config.vision_enabled
    try:
        with pytest.raises(ValueError, match="does not provide an audio encoder"):
            _transport_single(_qwen_vl(), [], config=config)
    finally:
        _DEVICE_MESH_MAP.clear()
    with pytest.raises(ValueError, match="encoder_cp_size"):
        EncoderParallelConfig.from_mapping({"audio": {"encoder_cp_size": 0}})
    with pytest.raises(ValueError, match="Unknown audio"):
        EncoderParallelConfig.from_mapping({"audio": {"cp": 2}})
    with pytest.raises(ValueError, match="cover"):
        pack_audio({"input_features": torch.ones(16, 8), "audio_feature_lengths": [10, 7]})
