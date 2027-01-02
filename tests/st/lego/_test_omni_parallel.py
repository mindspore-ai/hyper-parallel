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
"""Run real Qwen3-Omni towers with TP source transport and encoder DP/CP."""

from types import SimpleNamespace

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.data.parallel.batch_parallel import TPBatchBroadcaster
from hyper_parallel.distributed.encoder_parallel import EncoderParallelConfig, build_encoder_parallel_runtime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.models.registry import get_model_adapter, resolve_model_adapter
from tests.ut.auto_models.models.qwen3_omni.test_lego_adapter import _build_thinker


def _batches():
    return [
        {
            "input_ids": torch.tensor([[1, 120, 122, 121, 121, 2]]),
            "use_cache": False,
            "pixel_values": torch.randn(4, 24),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values_videos": torch.randn(8, 24),
            "video_grid_thw": torch.tensor([[2, 2, 2]]),
            "input_features": torch.randn(8, 8),
            "audio_feature_lengths": torch.tensor([8]),
        },
        {
            "input_ids": torch.tensor([[1, 120, 120, 120, 122, 122, 2]]),
            "use_cache": False,
            "pixel_values": torch.randn(12, 24),
            "image_grid_thw": torch.tensor([[1, 2, 6]]),
            "input_features": torch.randn(16, 8),
            "audio_feature_lengths": torch.tensor([16]),
        },
        {
            "input_ids": torch.tensor([[1, 121, 2]]),
            "use_cache": False,
            "pixel_values_videos": torch.randn(4, 24),
            "video_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        {
            "input_ids": torch.tensor([[1, 2]]),
            "use_cache": False,
        },
    ]


def _transport(model, batches, cp_degree, packed, config=None):
    size = dist.get_world_size()
    mesh = init_device_mesh("cpu", (size // 2, 1, 2), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=tuple(range(size)), init_backend=True)
    rank = mesh["tp"].get_local_rank()
    context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=2, cp_rank=0, tp_rank=rank,
                              pp_size=1, sequence_parallel=False, loss_parallel=False,
                              tp_world_size=2, tp_source_rank=0, tp_group=mesh["tp"].get_group())
    runtime = build_encoder_parallel_runtime(
        config=config or EncoderParallelConfig(enabled=True, encoder_cp_size=cp_degree, packed_attention=packed),
        mesh_context=context, model=model, model_adapter_spec=resolve_model_adapter(model),
        execution_options={"micro_batch_size": 1},
    )
    transport = EncoderParallelBatchTransport(runtime=runtime, chunk_bytes=64)
    broadcaster = TPBatchBroadcaster(context, torch.device("cpu"))
    prepared = []
    for batch in batches:
        inputs, shards = transport(batch if rank == 0 else None, broadcaster)
        if runtime.config.vision_enabled:
            assert "pixel_values" not in inputs and "pixel_values_videos" not in inputs
        if "encoder_audio" in shards:
            assert "input_features" not in inputs
            assert shards["encoder_audio"].frames.size(0) == sum(
                n for n, owner in zip(shards["encoder_audio"].lengths, shards["encoder_audio"].owners)
                if owner == rank
            )
        prepared.append({**inputs, **shards})
    return prepared


def _check_schedule(model, prepared, schedule, expected, gradients, policy="keep", group=None):
    model.zero_grad(set_to_none=True)
    runtime = LegoRuntime.from_model(model, LegoConfig(schedule, {"vision": 2, "audio": 4}, feature_policy=policy))

    def _decode(index, features):
        logits = model(**runtime.adapter.build_decoder_inputs(prepared[index], features)).logits
        torch.testing.assert_close(logits, expected[index], atol=2e-6, rtol=2e-5)
        if logits.requires_grad:
            logits.square().mean().backward()

    runtime.run_window(prepared, _decode)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None, name
        if name in gradients:
            assert parameter.grad is not None, name
            dist.all_reduce(parameter.grad, group=group)
            torch.testing.assert_close(parameter.grad / 2, gradients[name], atol=2e-6, rtol=1e-4, msg=name)


def _compare_parallel_training(batches, frozen):
    model = _build_thinker(frozen)
    expected = []
    for batch in batches:
        logits = model(**batch).logits
        expected.append(logits.detach())
        if logits.requires_grad:
            logits.square().mean().backward()
    gradients = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
    assert gradients
    for cp_degree, packed in ((1, False), (2, False), (2, True)):
        prepared = _transport(model, batches, cp_degree, packed)
        with torch.no_grad():
            for batch, reference in zip(prepared, expected):
                torch.testing.assert_close(model(**batch).logits, reference, atol=2e-6, rtol=2e-5)
        for schedule in ("grouped_encoder", "interleaved_1f1b"):
            _check_schedule(model, prepared, schedule, expected, gradients)
    for policy in ("recompute", "cpu_offload"):
        _check_schedule(model, prepared, "interleaved_1f1b", expected, gradients, policy)


def _check_audio_partition():
    """Split a real attention window boundary, then test an idle peer and padded inputs."""
    model = _build_thinker()
    tower = model.thinker.audio_tower
    assert tower.n_window == 50
    tower.n_window_infer = 200
    batches = _batches()
    batches[1]["audio_feature_lengths"] = torch.tensor([8, 8])
    frames = torch.randn(1, 8, 320)
    mask = torch.arange(320)[None, :] < 317
    batches[0] = {
        "input_ids": torch.tensor([[1] + [122] * 42 + [2]]),
        "input_features": frames, "feature_attention_mask": mask.long(), "use_cache": False,
    }
    expected = []
    for batch in batches:
        logits = model(**batch).logits
        expected.append(logits.detach())
        logits.square().mean().backward()
    gradients = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
    for audio_cp in (1, 2):
        config = EncoderParallelConfig.from_mapping({"vision": {"encoder_cp_size": 2},
                                                     "audio": {"encoder_cp_size": audio_cp}})
        prepared = _transport(model, batches, 2, False, config)
        shard = prepared[0]["encoder_audio"]
        assert shard.lengths == ((317,) if audio_cp == 1 else (200, 117))
        assert shard.owners == ((0,) if audio_cp == 1 else (0, 1))
        assert prepared[1]["encoder_audio"].owners == (1, 0)
        with torch.no_grad():
            torch.testing.assert_close(model(**prepared[0]).logits, expected[0], atol=2e-6, rtol=2e-5)
        _check_schedule(model, prepared, "interleaved_1f1b", expected, gradients)

    # Only one worker receives audio. Both participate in forward and backward collectives.
    single = [batches[0], batches[2], batches[3], batches[3]]
    model.zero_grad(set_to_none=True)
    from tests.ut.lego.test_multimodal import _reference
    expected, gradients = _reference(model, single)
    config = EncoderParallelConfig.from_mapping({"audio": {"encoder_cp_size": 1}})
    prepared = _transport(model, single, 1, False, config)
    assert "encoder_parallel_plan" not in prepared[0]
    _check_schedule(model, prepared, "grouped_encoder", expected, gradients)


def test_parallel_omni():
    """Exercise full training, frozen towers and frozen text with an empty media batch."""
    dist.init_process_group("gloo")
    try:
        torch.manual_seed(8)
        from tests.ut.lego.test_multimodal import _whole_batches, _reference, _run

        for family in ("qwen", "kimi"):
            model, media = _whole_batches(family)
            expected = _reference(model, media)
            prepared = _transport(model, media, 1, False)
            assert all(prepared[0]["encoder_parallel_plan"].buckets)
            _run(model, prepared, *expected, world=2)
        from tests.ut.lego.test_multimodal import _ROUTED_MODELS, check_routed_group

        for family in _ROUTED_MODELS:
            check_routed_group(family, lambda model, pair: _transport(model, pair, 2, False))

        _check_qwen35()
        _check_audio_partition()
        batches = _batches()
        for frozen in ([], ["thinker.visual", "thinker.audio_tower"], ["thinker.model", "thinker.lm_head"]):
            _compare_parallel_training(batches, frozen)
    finally:
        dist.destroy_process_group()


def _check_qwen35():
    """Use a real two-rank ViT CP domain with complete local text decoders."""
    from tests.ut.auto_models.models.qwen3_5.test_encoder_parallel import (
        _tiny_model, _batch, ModuleReplacementRequest, replace_vision_attention, prepare_model_components,
    )
    from tests.ut.lego.test_multimodal import _reference, _run

    for moe in (False, True):
        model = _tiny_model(moe=moe).eval()
        request = ModuleReplacementRequest(match=("model.visual.blocks.*.attn",), target=replace_vision_attention)
        model, _ = prepare_model_components(model, {
            "module_replacement_requests": (request,), "model_spec": get_model_adapter(model.config.model_type),
        })
        batches = [_batch(True), _batch(True), _batch(False)]
        for batch in batches:
            batch["use_cache"] = False
        expected = _reference(model, batches)
        _run(model, _transport(model, batches, 2, False), *expected, world=2)


def test_parallel_qwen4_moe():
    """Run separately under the optional Qwen4-MoE Transformers version."""
    from tests.ut.lego.test_multimodal import _qwen4_moe, _reference, _run

    torch.manual_seed(50)
    model, batches = _qwen4_moe()
    dist.init_process_group("gloo")
    try:
        expected = _reference(model, batches)
        _run(model, _transport(model, batches, 1, False), *expected, world=2)
    finally:
        dist.destroy_process_group()


def test_audio_empty_replica():
    """One decoder group processes only text while the other has a long clip."""
    from tests.ut.lego.test_multimodal import _reference

    dist.init_process_group("gloo")
    try:
        torch.manual_seed(33)
        model = _build_thinker().eval()
        assert model.thinker.audio_tower.n_window_infer == 800
        config = EncoderParallelConfig(audio={"encoder_cp_size": 2})
        audio = {"input_ids": torch.tensor([[1] + [122] * 221 + [2]]), "input_features": torch.randn(1700, 8),
                 "audio_feature_lengths": torch.tensor([1700]), "use_cache": False}
        text = {"input_ids": torch.tensor([[1, 2]]), "use_cache": False}
        for owner in (0, 1):
            model.zero_grad(set_to_none=True)
            has_audio = dist.get_rank() // 2 == owner
            batches = [audio if has_audio else text, text, text, text]
            expected = _reference(model, batches)
            prepared = _transport(model, batches, 1, False, config)
            shard = prepared[0]["encoder_audio"]
            assert shard.lengths == ((800, 800, 100) if has_audio else ())
            assert shard.owners == ((0, 1, 0) if has_audio else ())
            _check_schedule(model, prepared, "grouped_encoder", *expected, group=shard.runtime.mesh.get_group())
            if not has_audio:
                for param in model.thinker.audio_tower.parameters():
                    assert param.grad is not None and not param.grad.count_nonzero()
    finally:
        dist.destroy_process_group()


def test_audio_hccl():
    """Use real Ascend scatter and ragged gather, including an idle audio rank."""
    import os
    import torch_npu  # pylint: disable=unused-import
    from hyper_parallel.distributed.encoder_parallel.audio import AudioParallel
    from hyper_parallel.models.qwen3_omni.encoder_parallel import bind_audio

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        device = torch.device("npu", rank)
        mesh = init_device_mesh("npu", (2,), mesh_dim_names=("tp",), rank_list=(0, 1), init_backend=True)
        torch.manual_seed(31)
        model = _build_thinker().to(device)
        model.thinker.audio_tower.n_window_infer = 200
        frames = torch.randn(317, 8)

        def _encode(mel, lengths):
            return model(lego_encoder="audio", input_features=mel, audio_feature_lengths=lengths)

        reference = _encode(frames.to(device), torch.tensor([317], device=device))
        reference.square().mean().backward()
        gradients = {key: p.grad for key, p in model.named_parameters() if p.grad is not None}
        assert gradients
        model.zero_grad(set_to_none=True)
        for cp, sizes in ((2, (200, 117)), (1, (317, 0))):
            parallel = AudioParallel(bind_audio(model), cp, mesh)
            shard = parallel.distribute(frames if rank == 0 else None, ((317,), torch.float32),
                                        SimpleNamespace(device=device), chunk_bytes=16384)
            assert len(shard.frames) == sizes[rank]
            runtime = LegoRuntime.from_model(model, LegoConfig("grouped_encoder"))

            def _decode(_index, features):
                output = features["audio"]["audio"]
                torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-4)
                output.square().mean().backward()

            runtime.run_window([{"encoder_audio": shard}], _decode)
            for key, param in model.named_parameters():
                if key in gradients:
                    dist.all_reduce(param.grad)
                    torch.testing.assert_close(param.grad / 2, gradients[key], atol=1e-5, rtol=1e-4, msg=key)
            model.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()
