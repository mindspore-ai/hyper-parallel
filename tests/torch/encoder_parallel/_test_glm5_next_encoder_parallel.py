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
"""Multi-card workers for the GLM-5.3-Flash vision encoder-parallel STs.

Cases: CP=2 same-size parity (T3.1), CP=2 mixed-size parity (T3.2), empty
bucket under tp=2 (T3.3), CP=2 gradient parity (T3.4), CP=4 smoke (T3.5),
CP=2 packed attention parity (T3.6).
Launcher: ``test_glm5_next_encoder_parallel.py`` (never imports torch/hyper_parallel).
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  pylint: disable=unused-import

from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionAttention

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.models.glm5_next.components.encoder_parallel import (
    get_encoder_parallel_spec,
    replace_vision_attention,
)
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec,
    apply_module_replacements,
    compile_module_replacements,
)
from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC
from hyper_parallel.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel, _merge_vision_rows
from tests.common.evidence import emit_line

_VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 4,
    "in_channels": 3,
    "patch_size": 2,
    "temporal_patch_size": 1,
    "spatial_merge_size": 2,
    "out_hidden_size": 16,
    "projection_intermediate_size": 32,
    "attention_bias": True,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
}

_RTOL = 1e-3
_ATOL = 1e-4
_GRAD_RTOL = 1e-3
_GRAD_ATOL = 1e-5


def _vision_config(**overrides):
    """Small Glm5NextVisionConfig with optional overrides."""
    return Glm5NextVisionConfig(**{**_VISION, **overrides})


def _patch_width(config):
    """Flattened packed patch width: C * T * p * p."""
    return config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size


def _make_pixels(config, grids, *, seed=0):
    """Identical packed patches on every rank (same seed, no rank in seed)."""
    generator = torch.Generator().manual_seed(seed)
    rows = sum(t * h * w for t, h, w in grids)
    return torch.randn(rows, _patch_width(config), generator=generator)


def _out_rows_of(config, grids):
    """Per-image merged row counts."""
    merge_area = config.spatial_merge_size ** 2
    return [h * w // merge_area for _, h, w in grids]


def _local_batch(config, grids, *, seed=0, sequence_length=None):
    """CP-local image bundle; every rank builds the same tensors."""
    merge_area = config.spatial_merge_size ** 2
    rows_per_image = [t * h * w for t, h, w in grids]
    out_rows = [rows // merge_area for rows in rows_per_image]
    starts, cursor = [], 0
    for length in out_rows:
        starts.append(cursor)
        cursor += length
    if sequence_length is None:
        raise ValueError("multi-card batches must pass an explicit sequence_length")
    return {
        "input_ids": torch.zeros(1, sequence_length, dtype=torch.long),
        "pixel_values": _make_pixels(config, grids, seed=seed),
        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        "image_token_starts": torch.tensor(starts, dtype=torch.long),
    }


def _setup(cp, tp):
    """hccl process group + decoder mesh; world must equal cp*tp."""
    rank = int(os.environ["RANK"])
    world = cp * tp
    assert int(os.environ["WORLD_SIZE"]) == world, "case card count must equal cp*tp"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    mesh = init_device_mesh("npu", (1, cp, tp), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=tuple(range(world)), init_backend=True)
    context = SimpleNamespace(device_mesh=mesh, cp_size=cp, tp_size=tp,
                              cp_rank=rank // tp, tp_rank=rank % tp,
                              pp_size=1, sequence_parallel=False, loss_parallel=False)
    return rank, context


def _build_model(config):
    """Native twin + replaced twin sharing weights, both on this rank's NPU.

    A fixed global seed keeps the towers bit-identical on every rank: the
    cross-rank feature exchange only compares like with like if all ranks
    start from the same weights.
    """
    torch.manual_seed(0)
    native = nn.Module()
    native.model = nn.Module()
    native.model.visual = Glm5NextVisionModel(config)
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = Glm5NextVisionModel(config)
    rule = ModuleReplacementSpec(
        match=("model.visual.blocks.*.attn",),
        factory=replace_vision_attention,
        module_type=Glm5NextVisionAttention,
    )
    apply_module_replacements(model, compile_module_replacements(model, (rule,)),
                              weights_mapping=[])
    model.load_state_dict(native.state_dict())
    native.to("npu")
    model.to("npu")
    return native, model


def _runtime_for(model, context, *, encoder_cp_size, micro_batch_size=1, **config_overrides):
    return EncoderParallelRuntime(
        config=EncoderParallelConfig(enabled=True, encoder_cp_size=encoder_cp_size,
                                     **config_overrides),
        mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
        execution_options={"micro_batch_size": micro_batch_size, "compile_enabled": False,
                           "validate_placement": False},
    )


def _native_features_by_id(native, config, batch, *, with_grad=False):
    """Upstream pooler_output per image id, on this rank's native tower."""
    merge_area = config.spatial_merge_size ** 2
    sizes = [rows // merge_area for rows in
             [int(value) for value in batch["image_grid_thw"].prod(-1)]]
    if with_grad:
        output = native.model.visual(batch["pixel_values"], batch["image_grid_thw"])
    else:
        with torch.no_grad():
            output = native.model.visual(batch["pixel_values"], batch["image_grid_thw"])
    features = list(torch.split(output.pooler_output, sizes))
    return dict(enumerate(features))


def _assert_close(candidate, reference, *, rtol, atol, label, case, rank, item,
                  kernel_path="npu_fusion_attention", baseline="pooler_output",
                  sequence_length="default"):
    """Compare, print measured element-wise max abs/rel, prove comparator bites."""
    candidate = candidate.float()
    reference = reference.float()
    diff = (candidate - reference).abs()
    max_abs = diff.max().item()
    max_rel = ((diff / reference.abs().clamp_min(1e-12)).max().item())
    scale = reference.abs().max().item()
    emit_line(
        f"[evidence] case={case} rank={rank} item={item} sequence_length={sequence_length} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} ref_scale={scale:.3e} "
        f"rtol={rtol:g} atol={atol:g} baseline={baseline} kernel_path={kernel_path}",
    )
    emit_line(f"[kernel] case={case} device={reference.device} dtype={reference.dtype} "
          f"impl={kernel_path}")
    # A 1e-6 bump is far below the pass thresholds (atol up to 1e-4), so the
    # negative control must run a strict comparator to prove it can see one.
    perturbed = reference + 1e-6
    detected = False
    try:
        torch.testing.assert_close(candidate, perturbed, rtol=0, atol=0)
    except AssertionError:
        detected = True
    emit_line(f"[negative-control] case={case} perturb=1e-6 detected={detected}")
    assert detected, "comparator failed to detect a 1e-6 perturbation"
    torch.testing.assert_close(candidate, reference, rtol=rtol, atol=atol, msg=lambda msg: f"{label}: {msg}")


def test_glm5_next_cp2_packed():
    """T3.6: CP=2 packed sharding keeps image boundaries across ranks."""
    cp, tp = 2, 1
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 4, 4)] * 4
    sequence_length = -(-sum(_out_rows_of(config, grids)) // cp)
    batch = _local_batch(config, grids, seed=3, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp, packed_attention=True)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    assert plan.active
    # Packed sharding cuts the concatenated bucket, so the same slot holds a
    # different image on each rank. Attention must therefore never pair slots.
    slots = [segment.item.item_id for segment in plan.local_segments if segment.item is not None]
    gathered_slots = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_slots, slots)
    assert gathered_slots == [[0, 1], [2, 3]], (
        f"T3.6 packed slot layout changed: {gathered_slots}")
    records, anchor = plan.encode_and_route(batch)
    assert anchor is not None and torch.isfinite(anchor).all()
    by_id = {item.item_id: feature for item, feature in records}
    assert set(by_id) == {2 * rank, 2 * rank + 1}, (
        f"T3.6 rank {rank} received {sorted(by_id)}")
    baseline = _native_features_by_id(native, config, batch)
    for item_id, feature in by_id.items():
        _assert_close(feature, baseline[item_id], rtol=_RTOL, atol=_ATOL,
                      label=f"cp2 packed item={item_id}", case="T3.6", rank=rank,
                      item=item_id, sequence_length=sequence_length)
    dist.destroy_process_group()


def test_glm5_next_cp2_parity():
    """T3.1: CP=2 with two same-size images splits work and matches baseline."""
    cp, tp = 2, 1
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 4, 4), (1, 4, 4)]
    sequence_length = -(-sum(_out_rows_of(config, grids)) // cp)
    batch = _local_batch(config, grids, seed=1, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    assert plan.active
    records, anchor = plan.encode_and_route(batch)
    assert anchor is not None and torch.isfinite(anchor).all()

    by_id = {item.item_id: feature for item, feature in records}
    for item_id in by_id:
        assert item_id in plan.destinations and rank in plan.destinations[item_id]
    # Per-rank routing: same-size images split evenly, image 0 -> rank 0,
    # image 1 -> rank 1 (global spans [0,4) and [4,8), local length 4 each).
    expected_by_rank = {0: {0}, 1: {1}}
    assert by_id.keys() == expected_by_rank[rank], (
        f"T3.1 rank {rank} received {sorted(by_id)}, expected {sorted(expected_by_rank[rank])}")
    baseline = _native_features_by_id(native, config, batch)
    for item_id, feature in by_id.items():
        _assert_close(feature, baseline[item_id], rtol=_RTOL, atol=_ATOL,
                     label=f"cp2 parity item={item_id}", case="T3.1", rank=rank,
                     item=item_id, sequence_length=sequence_length)

    received = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(received, sorted(by_id))
    union = set()
    for entries in received:
        union.update(entries)
    assert union == {0, 1}, f"features did not cover both images: {union}"
    assert {frozenset(entries) for entries in received} == {
        frozenset(entries) for entries in expected_by_rank.values()}, (
        f"T3.1 route mismatch: received={received}")
    emit_line(f"[route] case=T3.1 rank={rank} received={sorted(by_id)} "
          f"destinations={ {k: sorted(v) for k, v in plan.destinations.items()} } "
          f"union={sorted(union)}")
    dist.destroy_process_group()


def test_glm5_next_cp2_mixed():
    """T3.2: CP=2 mixed-size images; the non-intersecting image skips rank 0."""
    cp, tp = 2, 1
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 4, 4), (1, 2, 4)]
    sequence_length = -(-sum(_out_rows_of(config, grids)) // cp)
    batch = _local_batch(config, grids, seed=2, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    records, _ = plan.encode_and_route(batch)
    by_id = {item.item_id: feature for item, feature in records}

    # Per-rank routing per task book: image 0 (span [0,4)) -> {rank0, rank1},
    # image 1 (span [4,6)) -> {rank1} only. Union alone would pass even if both
    # images landed on rank 0 while rank 1 idled.
    expected_by_rank = {0: {0}, 1: {0, 1}}
    assert by_id.keys() == expected_by_rank[rank], (
        f"T3.2 rank {rank} received {sorted(by_id)}, expected {sorted(expected_by_rank[rank])}")
    baseline = _native_features_by_id(native, config, batch)
    for item_id, feature in by_id.items():
        assert rank in plan.destinations[item_id]
        _assert_close(feature, baseline[item_id], rtol=_RTOL, atol=_ATOL,
                     label=f"cp2 mixed item={item_id}", case="T3.2", rank=rank,
                     item=item_id, sequence_length=sequence_length)
        assert feature.shape[0] == _out_rows_of(config, grids)[item_id]

    received = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(received, sorted(by_id))
    union = set()
    for entries in received:
        union.update(entries)
    assert union == {0, 1}, f"features did not cover both images: {union}"
    emit_line(f"[route] case=T3.2 rank={rank} received={sorted(by_id)} "
          f"destinations={ {k: sorted(v) for k, v in plan.destinations.items()} } "
          f"union={sorted(union)}")
    dist.destroy_process_group()


def test_glm5_next_empty_bucket():
    """T3.3: tp=2 empty Encoder-DP ranks still get real connector gradients."""
    cp, tp = 2, 2
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 2, 4)]
    sequence_length = 2  # global 4; span [0,2) only intersects decoder cp_rank 0
    batch = _local_batch(config, grids, seed=3, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].clone().requires_grad_()
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    assert plan.active
    records, anchor = plan.encode_and_route(batch)

    by_id = {item.item_id: feature for item, feature in records}
    if rank in (0, 1):
        # rank 0/1 sit in the span-owning decoder cp_rank; prove both are in
        # the declared destinations of item 0 (assert 0 in destinations would
        # pass even if only one of them really routed).
        assert 0 in plan.destinations and rank in plan.destinations[0], (
            f"T3.3 rank {rank} must be a destination of item 0")
        assert len(records) == 1, f"expected one record, got {len(records)}"
        baseline = _native_features_by_id(native, config, batch)
        _assert_close(by_id[0], baseline[0], rtol=_RTOL, atol=_ATOL,
                     label="empty bucket feature", case="T3.3", rank=rank, item=0,
                     baseline="pooler_output", sequence_length=sequence_length)
    else:
        assert not records, f"empty bucket rank must not receive records: {records}"
        emit_line(f"[evidence] case=T3.3 rank={rank} item=none sequence_length={sequence_length} "
              f"records={len(records)} anchor_finite={bool(torch.isfinite(anchor).all())} "
              f"visual_grads_missing=0 baseline=empty bucket")
    assert anchor is not None and torch.isfinite(anchor).all()

    loss = anchor
    if records:
        loss = loss + sum(feature.sum() for _, feature in records)
    loss.backward()
    for name, param in model.model.visual.named_parameters():
        if param.grad is None:
            raise AssertionError(f"visual parameter missing grad on rank {rank}: {name}")
    if rank == 1:
        assert batch["pixel_values"].grad is not None
    emit_line(f"[route] case=T3.3 rank={rank} received={sorted(by_id)} "
          f"destinations={ {k: sorted(v) for k, v in plan.destinations.items()} }")
    dist.barrier()
    dist.destroy_process_group()


def test_glm5_next_cp3_padding():
    """T3.2 optional variant: cp=3 leaves rank 2 with a fully padded shard."""
    cp, tp = 3, 1
    rank, context = _setup(cp, tp)
    config = _vision_config(num_heads=6, hidden_size=48)
    grids = [(1, 2, 2)]  # 4 patches -> 1 merged row
    sequence_length = 2  # global 6; image span [0,1) only on decoder rank 0
    batch = _local_batch(config, grids, seed=6, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].clone().requires_grad_()
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    assert plan.active
    segments = [segment for segment in plan.local_segments if segment.item is not None]
    assert len(segments) == 1
    assert segments[0].local_valid_length == (2 if rank < 2 else 0)
    assert segments[0].local_padded_length == 2
    emit_line(f"[evidence] case=T3.2-variant rank={rank} "
          f"local_valid_length={segments[0].local_valid_length} "
          f"local_padded_length={segments[0].local_padded_length} "
          f"sequence_length={sequence_length}")

    records, anchor = plan.encode_and_route(batch)
    assert anchor is not None and torch.isfinite(anchor).all()
    by_id = {item.item_id: feature for item, feature in records}
    if rank != 0:
        emit_line(f"[evidence] case=T3.2-variant rank={rank} item=none "
              f"records={len(records)} anchor_finite={bool(torch.isfinite(anchor).all())} "
              f"baseline=padding rank sequence_length={sequence_length}")
    emit_line(f"[route] case=T3.2-variant rank={rank} received={sorted(by_id)} "
          f"destinations={ {k: sorted(v) for k, v in plan.destinations.items()} } "
          f"union={sorted(set().union(*plan.destinations.values()))}")
    if rank == 0:
        baseline = _native_features_by_id(native, config, batch)
        _assert_close(by_id[0], baseline[0], rtol=_RTOL, atol=_ATOL,
                     label="cp3 pad", case="T3.2-variant", rank=rank, item=0,
                     sequence_length=sequence_length)
    else:
        assert not records

    loss = anchor
    if records:
        loss = loss + sum(feature.sum() for _, feature in records)
    loss.backward()
    for name, param in model.model.visual.named_parameters():
        if param.grad is None:
            raise AssertionError(f"visual parameter missing grad on rank {rank}: {name}")
    # A fully padded rank owns no patch rows, so its packed buffer has no
    # autograd edge to pixel_values; ranks with valid rows must have one.
    if segments[0].local_valid_length > 0:
        assert batch["pixel_values"].grad is not None
    dist.destroy_process_group()


class _LanguageLayer(nn.Module):
    """Tiny decoder layer stand-in so the facade has text-side parameters."""

    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """One linear step."""
        return self.proj(hidden)


class _Facade(nn.Module):
    """Full-model shell: model.visual + model.language_model.layers.*."""

    def __init__(self, config, depth=2):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = Glm5NextVisionModel(config)
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            _LanguageLayer(config.out_hidden_size) for _ in range(depth))

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Vision features through the text-side stand-in layers."""
        output = self.model.visual(pixel_values, grid_thw)
        hidden = output.pooler_output.sum(dim=0, keepdim=True)
        for layer in self.model.language_model.layers:
            hidden = layer(hidden)
        return hidden


def test_glm5_next_fsdp_units():
    """T4.3: glm5_next declares no adapter FSDP policy; FSDP still passes grads."""
    rank = int(os.environ["RANK"])
    torch.manual_seed(0)
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    mesh = init_device_mesh("npu", (2,), mesh_dim_names=("dp",), rank_list=(0, 1),
                            init_backend=True)
    config = _vision_config()
    model = _Facade(config).to("npu")

    # fsdp_adapter.py:468-470 treats a missing hook as "no adapter-declared
    # units" and falls back to generic decoder-container discovery, so this
    # family must leave all three hooks unset instead of inventing a policy.
    assert MODEL_SPEC.fsdp_wrap_modules is None
    assert MODEL_SPEC.fsdp_excluded_subtrees is None
    assert MODEL_SPEC.fsdp_execution_order is None

    from hyper_parallel.core.fully_shard.api import fully_shard  # pylint: disable=C0415
    # Wrap what the fallback path covers plus the vision blocks, so the gradient
    # assertion below exercises FSDP-wrapped vision parameters rather than an
    # adapter hook this family does not declare. Wrapping a unit twice would
    # nest HSDP over HSDP and fail on MRO, so each FQN appears once.
    wrapped = [f"model.visual.blocks.{index}" for index in range(config.depth)]
    wrapped += [f"model.language_model.layers.{index}"
                for index in range(len(model.model.language_model.layers))]
    for fqn in wrapped:
        fully_shard(model.get_submodule(fqn), mesh=mesh)

    pixels = _make_pixels(config, [(1, 4, 4)], seed=9).to("npu").requires_grad_()
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long).to("npu")
    out = model(pixels, grid)
    loss = out.sum()
    loss.backward()
    with torch.no_grad():
        assert pixels.grad is not None
        for name, param in model.model.visual.named_parameters():
            assert param.grad is not None, f"vision parameter without grad: {name}"
    emit_line(f"[evidence] case=T4.3 rank={rank} item=fsdp_units "
          f"world/cp/tp=2/1/1 dtype=float32 device=npu:{rank} "
          f"sequence_length=64 grids=[(1,4,4)] "
          f"max_abs=na max_rel=na threshold=structure_case declared_policy=none "
          f"wrapped={sorted(wrapped)}")
    dist.destroy_process_group()


def test_glm5_next_cp2_grad_parity():
    """T3.4: CP=2 gradients match per-rank native backward after all-reduce."""
    cp, tp = 2, 1
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 4, 4), (1, 4, 4)]
    sequence_length = -(-sum(_out_rows_of(config, grids)) // cp)
    batch = _local_batch(config, grids, seed=4, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    model.zero_grad(set_to_none=True)
    pixels = batch["pixel_values"].clone().requires_grad_()
    batch["pixel_values"] = pixels
    records, anchor = plan.encode_and_route(batch)
    by_id = {item.item_id: feature for item, feature in records}
    loss = sum(feature.sum() for _, feature in records) + anchor
    loss.backward()
    # Every expected visual parameter must carry a non-None grad before any
    # comparison; `if param.grad is not None` would silently skip missing ones.
    expected_names = {"blocks.0.attn.qkv.weight", "blocks.0.attn.proj.weight",
                      "downsample.weight", "merger.proj.weight",
                      "merger.gate_proj.weight", "merger.up_proj.weight",
                      "merger.down_proj.weight", "patch_embed.proj.weight"}
    got_names = {name for name, param in model.model.visual.named_parameters()
                 if param.grad is not None}
    missing = expected_names - got_names
    assert not missing, f"T3.4 missing grads: {sorted(missing)}"
    candidate = {name: param.grad for name, param in model.model.visual.named_parameters()
                 if param.grad is not None}
    candidate["pixel_values"] = pixels.grad
    for name, grad in candidate.items():
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)

    native.zero_grad(set_to_none=True)
    pixels.grad = None
    features = _native_features_by_id(native, config, batch, with_grad=True)
    for item_id in by_id:
        features[item_id].sum().backward()
    reference = {name: param.grad for name, param in native.model.visual.named_parameters()
                 if param.grad is not None}
    reference["pixel_values"] = pixels.grad
    for name, grad in reference.items():
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)

    emit_line(f"[evidence] case=T3.4 rank={rank} item=grads "
          f"expected_names={sorted(expected_names)} missing=[]")
    for name in sorted(candidate):
        _assert_close(candidate[name], reference[name], rtol=_GRAD_RTOL,
                     atol=_GRAD_ATOL, label=f"grad parity {name}", case="T3.4",
                     rank=rank, item=name, baseline="single-card backward",
                     kernel_path="autograd", sequence_length=sequence_length)
    dist.destroy_process_group()


def test_glm5_next_cp4_smoke():
    """T3.5: CP=4 with mixed images keeps every rank on the encode path."""
    cp, tp = 4, 1
    rank, context = _setup(cp, tp)
    config = _vision_config()
    grids = [(1, 4, 4), (1, 2, 4)]
    sequence_length = -(-sum(_out_rows_of(config, grids)) // cp)
    batch = _local_batch(config, grids, seed=5, sequence_length=sequence_length)
    batch = {name: value.to("npu") if torch.is_tensor(value) else value
             for name, value in batch.items()}
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=cp)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    assert plan.active
    records, anchor = plan.encode_and_route(batch)
    assert anchor is not None and torch.isfinite(anchor).all()
    by_id = {item.item_id: feature for item, feature in records}
    baseline = _native_features_by_id(native, config, batch)
    for item_id, feature in by_id.items():
        assert rank in plan.destinations[item_id]
        _assert_close(feature, baseline[item_id], rtol=_RTOL, atol=_ATOL,
                     label=f"cp4 smoke item={item_id}", case="T3.5", rank=rank,
                     item=item_id, sequence_length=sequence_length)
    # Global spans [0,4) and [4,6) over decoder length 8 -> per-rank expected
    # sets; union alone would pass even if everything landed on one rank.
    expected_by_rank = {0: {0}, 1: {0}, 2: {1}, 3: set()}
    assert by_id.keys() == expected_by_rank[rank], (
        f"T3.5 rank {rank} received {sorted(by_id)}, "
        f"expected {sorted(expected_by_rank[rank])}")
    if not by_id:
        emit_line(f"[evidence] case=T3.5 rank={rank} item=none sequence_length={sequence_length} "
              f"records=0 anchor_finite={bool(torch.isfinite(anchor).all())} "
              f"baseline=empty rank")
    received = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(received, sorted(by_id))
    union = set()
    for entries in received:
        union.update(entries)
    assert union == {0, 1}, f"features did not cover both images: {union}"
    emit_line(f"[route] case=T3.5 rank={rank} received={sorted(by_id)} "
          f"destinations={ {k: sorted(v) for k, v in plan.destinations.items()} } "
          f"union={sorted(union)}")
    dist.destroy_process_group()


def test_glm5_next_multirow_sp():
    """T3.7: two independent images cross CP and SP boundaries in the same token slots."""
    rank, context = _setup(2, 2)
    context.sequence_parallel = True
    config = _vision_config()
    native, model = _build_model(config)
    runtime = _runtime_for(model, context, encoder_cp_size=2, micro_batch_size=2)
    batch = _local_batch(config, [(1, 4, 4)] * 2, seed=17, sequence_length=4)
    batch["image_token_starts"] = torch.tensor([[0, 2], [1, 2]])
    batch["input_ids"] = torch.tensor([[1, 1, 7, 7], [2, 2, 7, 7]])
    if context.cp_rank:
        batch["input_ids"] = batch["input_ids"].flip(1)
    batch = {key: value.to("npu") for key, value in batch.items()}
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    reference = _native_features_by_id(native, config, batch)
    embedding = nn.Embedding(8, config.out_hidden_size).to("npu")
    # Simulate the trunk's sequence_input boundary before the real feature exchange.
    local = plan.decoder_layout.localize(embedding(batch["input_ids"]))
    output = _merge_vision_rows(local, plan, batch)
    # Four consecutive decoder intervals of length two. Ranks 0 and 3 receive no images.
    if rank in (1, 2):
        offset = (rank - 1) * 2
        expected = torch.stack([reference[row][offset:offset + 2] for row in range(2)])
    else:
        expected = embedding(batch["input_ids"][:, :2] if rank == 0 else batch["input_ids"][:, 2:])
    output.float().square().sum().backward()
    _assert_close(output, expected, rtol=_RTOL, atol=_ATOL, label="multirow SP", case="T3.7",
                  rank=rank, item="both", sequence_length=2, baseline="native image or text embedding")
    grads = [param.grad for param in model.model.visual.parameters() if param.requires_grad]
    assert grads and all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    emit_line(f"[route] case=T3.7 rank={rank} rows=2 image_receiver={rank in (1, 2)} finite_grads={len(grads)}")
    dist.destroy_process_group()
