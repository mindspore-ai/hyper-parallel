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
"""Gloo workers for packed visual execution, feature exchange and resource domains."""

import copy
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from hyper_parallel.components.modules.vision.axial_vision_transformer import AxialVisionTransformer
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.data.parallel import DataLoaderParallelContext, TPBatchBroadcaster
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.models.deepseek_v41.components.vision_transformer import (
    VisionTransformer, get_deepseek_v41_encoder_parallel_spec, replace_vision_attention
)
from hyper_parallel.models.deepseek_v41.vision import (
    DeepseekV41VisionAligner, DeepseekV41VisionAttention, DeepseekV41VisionTower
)
from hyper_parallel.models.qwen3_5.qwen3_5_spec import get_encoder_parallel_spec as get_qwen_encoder_parallel_spec
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec, apply_module_replacements, compile_module_replacements
)


def _build_model_and_runtime(rank):
    """Create the tiny ViT+aligner model and the E0 encoder-parallel runtime."""
    torch.manual_seed(10)
    cfg = SimpleNamespace(
        v41_vision_hidden_size=8, v41_vision_patch_size=2, v41_vision_num_attention_heads=2,
        v41_vision_rope_theta=10000.0, v41_vision_intermediate_size=16,
        v41_vision_num_hidden_layers=2, v41_vision_downsample_ratio=3, hidden_size=8,
    )
    model = nn.Module()
    model.model = nn.Module()
    model.model.vision = DeepseekV41VisionTower(cfg)
    model.model.aligner = DeepseekV41VisionAligner(cfg)
    model.model.image_start = nn.Parameter(torch.zeros(8))
    model.model.image_end = nn.Parameter(torch.zeros(8))
    model.model.image_newline = nn.Parameter(torch.zeros(8))
    rule = ModuleReplacementSpec(
        match=("model.vision.blocks.*.attn",), factory=replace_vision_attention,
        module_type=DeepseekV41VisionAttention,
    )
    apply_module_replacements(model, compile_module_replacements(model, (rule,)), weights_mapping=[])
    mesh = init_device_mesh(
        "cpu", (1, 2, 4), mesh_dim_names=("dp", "cp", "tp"),
        rank_list=tuple(range(8)), init_backend=True,
    )
    context = SimpleNamespace(
        device_mesh=mesh, cp_size=2, tp_size=4, cp_rank=rank // 4, tp_rank=rank % 4,
        pp_size=1, sequence_parallel=True, loss_parallel=False,
    )
    runtime = EncoderParallelRuntime(
        config=EncoderParallelConfig(enabled=True, encoder_cp_size=2),
        mesh_context=context, model=model, spec=get_deepseek_v41_encoder_parallel_spec(),
        execution_options={"micro_batch_size": 1, "compile_enabled": False, "validate_placement": False},
    )
    return model, runtime


def _reference_aligner_output(model, batch, pixels, item_id):
    """Recompute one image's single-card vision+aligner features."""
    start = int(batch["image_patch_offsets"][item_id])
    stop = int(batch["image_patch_offsets"][item_id + 1])
    height, width = (int(value) for value in batch["image_vit_grid_hw"][item_id])
    return model.model.aligner(
        model.model.vision(pixels[start:stop], height, width), height, width,
    )


def _check_routed_records(rank, model, batch, pixels, records, expected):
    """Compare routed features against single-card references under no_grad."""
    with torch.no_grad():
        for item_id, record in zip(expected, records):
            reference = _reference_aligner_output(model, batch, pixels, item_id)
            candidate = record[1]
            assert torch.allclose(candidate, reference, atol=1e-5, rtol=1e-5), (
                f"rank={rank}; item={item_id}; max_abs={(candidate - reference).abs().max().item()}; "
                f"candidate_first={candidate[0]}; reference_first={reference[0]}"
            )


def _check_visual_gradients(rank, model, batch, pixels, records, anchor, expected):
    """Backprop routed features and compare visual gradients with references."""
    loss = sum((feature.sum() for _, feature in records), anchor)
    loss.backward()
    assert all(param.grad is not None for param in model.model.vision.parameters()), f"vision grad missing: rank={rank}"
    assert all(param.grad is not None for param in model.model.aligner.parameters()), (
        f"aligner grad missing: rank={rank}"
    )
    visual_parameters = tuple(model.model.vision.parameters()) + tuple(model.model.aligner.parameters())
    candidate_gradients = [parameter.grad.detach().clone() for parameter in visual_parameters]
    for parameter in visual_parameters:
        parameter.grad = None
    reference_losses = [
        _reference_aligner_output(model, batch, pixels, item_id).sum() for item_id in expected
    ]
    reference_loss = sum(reference_losses) if reference_losses else sum(
        parameter.sum() * 0.0 for parameter in visual_parameters
    )
    reference_loss.backward()
    for parameter, candidate_gradient in zip(visual_parameters, candidate_gradients):
        expected_gradient = parameter.grad.detach().clone()
        dist.all_reduce(candidate_gradient)
        dist.all_reduce(expected_gradient)
        assert torch.allclose(candidate_gradient, expected_gradient, atol=1e-4, rtol=1e-4), (
            f"rank={rank}; candidate_grad={candidate_gradient.flatten()[:4]}; "
            f"reference_grad={expected_gradient.flatten()[:4]}; "
            f"max_abs={(candidate_gradient - expected_gradient).abs().max().item()}"
        )


def test_e0_runtime():
    """Feature: E0 Encoder-DP/CP execution with an empty bucket.

    Description: Execute packed ViT, producer aligner, and parent A2A on eight ranks.
    Expectation: Exact destination records and non-missing visual gradients.
    """
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    model, runtime = _build_model_and_runtime(rank)
    torch.manual_seed(20)
    pixels = torch.randn(976, 3, 2, 2)
    batch = {
        "input_ids": torch.zeros(1, 128, dtype=torch.long),
        "token_types": torch.zeros(1, 128, dtype=torch.long),
        "pixel_values": pixels,
        "image_patch_offsets": torch.tensor([0, 576, 832, 976]),
        "image_vit_grid_hw": torch.tensor([[24, 24], [16, 16], [12, 12]]),
        "image_llm_grid_hw": torch.tensor([[8, 8], [6, 6], [4, 4]]),
        "image_batch_indices": torch.zeros(3, dtype=torch.long),
        "image_token_starts": torch.tensor([96, 32, 200]),
    }
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    records, anchor = plan.encode_and_route(batch)
    expected = ((), (1,), (1,), (0,), (0,), (0,), (2,), ())[rank]
    actual = tuple(item.decoder_token_start for item, _ in records)
    expected_starts = tuple((96, 32, 200)[item] for item in expected)
    assert actual == expected_starts, f"rank={rank}; actual={actual}; expected={expected_starts}"
    _check_routed_records(rank, model, batch, pixels, records, expected)
    _check_visual_gradients(rank, model, batch, pixels, records, anchor, expected)
    if rank == 0:
        print("E0 full runtime forward/backward passed", flush=True)
    dist.destroy_process_group()


def _domain_models(family: str, device: torch.device) -> tuple:
    """Copy one exact initial state into native and partitioned computations."""
    model = nn.Module()
    model.model = nn.Module()
    if family == "qwen":
        config = Qwen3_5VisionConfig.from_dict({
            "depth": 2, "hidden_size": 16, "intermediate_size": 32, "num_heads": 4,
            "out_hidden_size": 12, "num_position_embeddings": 16, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2,
        })
        config._attn_implementation = "eager"
        source = Qwen3_5VisionModel(config).to(device)
        model.config = SimpleNamespace(image_token_id=32)
        model.model.visual = AxialVisionTransformer(module=copy.deepcopy(source), module_fqn="model.visual")
        return model, source, get_qwen_encoder_parallel_spec()
    config = SimpleNamespace(v41_vision_hidden_size=16, v41_vision_patch_size=2,
                             v41_vision_num_attention_heads=4, v41_vision_rope_theta=10000.0,
                             v41_vision_intermediate_size=32, v41_vision_num_hidden_layers=2,
                             v41_vision_downsample_ratio=1, hidden_size=12)
    source = nn.Module()
    source.vision = DeepseekV41VisionTower(config).to(device)
    source.aligner = DeepseekV41VisionAligner(config).to(device)
    model.model.vision = VisionTransformer(module=copy.deepcopy(source.vision), module_fqn="model.vision")
    model.model.aligner = copy.deepcopy(source.aligner)
    return model, source, get_deepseek_v41_encoder_parallel_spec()


def _batch(family: str, dp_rank: int, step: int, cp: int, empty: bool) -> dict:
    """Replay distinct DP images while keeping every decoder CP/TP replica identical."""
    generator = torch.Generator().manual_seed(1000 + dp_rank * 100 + step)
    ids = torch.ones((1, cp * 16), dtype=torch.long)
    if empty:
        return {"input_ids": ids[:, :16], "vlm_global_input_ids": ids}
    if family == "qwen":
        # A two-row image crosses the decoder CP boundary; the next image starts later.
        start = 15 if cp > 1 else 2
        ids[0, start:start + 2] = 32
        ids[0, start + 3] = 32
        return {"input_ids": ids[:, :16], "vlm_global_input_ids": ids,
                "pixel_values": torch.randn(12, 24, generator=generator),
                "image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 2]])}
    return {"input_ids": ids[:, :16], "token_types": ids[:, :16] * 0,
            "pixel_values": torch.randn(8, 3, 2, 2, generator=generator),
            "image_patch_offsets": torch.tensor([0, 6, 8]),
            "image_vit_grid_hw": torch.tensor([[2, 3], [1, 2]]),
            "image_llm_grid_hw": torch.tensor([[2, 3], [1, 2]]),
            "image_batch_indices": torch.tensor([0, 0]),
            "image_token_starts": torch.tensor([12, 0] if cp > 1 else [6, 0])}


def _reference_records(source: nn.Module, family: str, batch: dict, items: tuple,
                       device: torch.device) -> list:
    """Compute full images independently of candidate segmentation and communication."""
    if not items:
        return []
    pixels = batch["pixel_values"].to(device)
    if family == "qwen":
        values = source(pixels, grid_thw=batch["image_grid_thw"].to(device)).pooler_output
        return list(zip(items, values.split([item.output_rows for item in items])))
    return [(item, source.aligner(source.vision(pixels[item.payload_start:item.payload_stop],
                                               *item.metadata["vit_hw"]), *item.metadata["llm_hw"]))
            for item in items]


def _loss(records: list, anchor: torch.Tensor, layout: object, family: str) -> torch.Tensor:
    """Consume each visual row only on its decoder owner, accounting for replicated TP."""
    result = anchor.float()
    for item, value in records:
        rows = torch.arange(item.output_rows, device=value.device)
        positions = item.decoder_token_start + rows
        if family == "deepseek":
            width = item.metadata["llm_hw"][1]
            positions = positions + 1 + rows // width
        mask = (positions >= layout.global_start) & (positions < layout.global_stop)
        result = result + (value.float()[mask].square().sum() / 16)
    return result / (1 if layout.sequence_parallel else layout.tp_size)


def _parameter_pairs(candidate: nn.Module, reference: nn.Module, family: str) -> list:
    """Compare matching logical names even when adoption changes child registration order."""
    prefix = "model.visual." if family == "qwen" else "model."
    actual = {name.removeprefix(prefix): parameter for name, parameter in candidate.named_parameters()}
    expected = dict(reference.named_parameters())
    assert actual.keys() == expected.keys()
    return [(actual[name], expected[name]) for name in actual]


def _optimizers(model: nn.Module) -> tuple:
    """Use Muon on logical matrices and AdamW on remaining norm/bias/convolution state."""
    matrix = [p for p in model.parameters() if p.ndim == 2]
    other = [p for p in model.parameters() if p.ndim != 2]
    return Muon(matrix, lr=1e-4, weight_decay=0.0), torch.optim.AdamW(other, lr=1e-4, weight_decay=0.0)


def _global_gradients(model: nn.Module) -> torch.Tensor:
    """Aggregate replicated parameter gradients once; compare before clipping or updates."""
    square = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.dtype == torch.float32
        dist.all_reduce(parameter.grad)
        square += parameter.grad.square().sum()
    return square.sqrt()


def _run_encoder_domain(family: str, cp: int, tp: int, encoder_cp: int, scope: str) -> None:
    """Compare routed records, losses and gradients across repeated optimizer updates."""
    rank, world = dist.get_rank(), dist.get_world_size()
    dp_rank, remainder = divmod(rank, cp * tp)
    cp_rank, tp_rank = divmod(remainder, tp)
    device = torch.device("cpu")
    torch.manual_seed(2026)
    candidate, reference, spec = _domain_models(family, device)
    pairs = _parameter_pairs(candidate, reference, family)
    for left, right in pairs:
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    mesh = init_device_mesh("cpu", (world // (cp * tp), cp, tp), mesh_dim_names=("dp", "cp", "tp"))
    context = SimpleNamespace(device_mesh=mesh, cp_size=cp, tp_size=tp, cp_rank=cp_rank, tp_rank=tp_rank,
                              pp_size=1, sequence_parallel=False, loss_parallel=False)
    runtime = EncoderParallelRuntime(config=EncoderParallelConfig(True, encoder_cp, scope), mesh_context=context,
                                     model=candidate, spec=spec, execution_options={"micro_batch_size": 1})
    transport = EncoderParallelBatchTransport(runtime=runtime, chunk_bytes=28)
    broadcaster = TPBatchBroadcaster(
        DataLoaderParallelContext(tp_world_size=tp, tp_rank=tp_rank, tp_group=mesh["tp"].get_group(),
                                  cp_world_size=cp, cp_rank=cp_rank), device,
    )
    optimizers = (*_optimizers(candidate), *_optimizers(reference))
    for step in range(10):
        empty = step % 3 in (0, 1) and dp_rank > 0
        batch = _batch(family, dp_rank, step, cp, empty)
        if family == "qwen":
            batch["input_ids"] = batch["vlm_global_input_ids"][:, cp_rank * 16:(cp_rank + 1) * 16]
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        _, inputs = transport(batch if tp_rank == 0 else None, broadcaster)
        plan = inputs["encoder_parallel_plan"]
        records, anchor = plan.encode_and_route(inputs["encoder_parallel_inputs"])
        expected = sorted(
            ((item, value) for item, value in _reference_records(
                reference, family, batch, runtime.bridge.parse_images(batch), device,
            ) if max(item.decoder_token_start, plan.decoder_layout.global_start)
             < min(item.decoder_token_start + item.decoder_token_length, plan.decoder_layout.global_stop)),
            key=lambda record: record[0].decoder_token_start,
        )
        starts = [item.decoder_token_start for item, _ in records]
        expected_starts = [item.decoder_token_start for item, _ in expected]
        assert starts == expected_starts, f"{family} rank {rank}: routed starts {starts}, expected {expected_starts}"
        if step == 0:
            for (_, actual), (_, value) in zip(records, expected):
                torch.testing.assert_close(actual, value, rtol=3e-5, atol=2e-6)
        loss = _loss(records, anchor, plan.decoder_layout, family)
        reference_anchor = sum(parameter.sum() * 0 for parameter in reference.parameters())
        reference_loss = _loss(expected, reference_anchor, plan.decoder_layout, family)
        loss.backward()
        reference_loss.backward()
        norm, reference_norm = _global_gradients(candidate), _global_gradients(reference)
        losses = torch.stack([loss.detach(), reference_loss.detach()])
        dist.all_reduce(losses)
        torch.testing.assert_close(losses[0], losses[1], rtol=3e-5, atol=2e-6)
        torch.testing.assert_close(norm, reference_norm, rtol=5e-4, atol=3e-6)
        if step == 0:
            for left, right in pairs:
                torch.testing.assert_close(left.grad, right.grad, rtol=2e-3, atol=2e-5)
        for optimizer in optimizers:
            optimizer.step()


def test_encoder_domain_precision() -> None:
    """Compare both encoder resource domains in one four-rank Gloo launch."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        _run_encoder_domain("deepseek", 2, 1, 4, "auto")
        _run_encoder_domain("qwen", 1, 2, 2, "global")
    finally:
        dist.destroy_process_group()
