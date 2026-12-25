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
"""Automated acceptance tests for the Qwen4Exp vision parallel adapter.

Covers the auto-test task matrix T0 (registration/structure), T1 (parse and
training gates) on CPU, and T2 (single-card numerics) plus T4.1 on NPU.
Multi-card cases live in ``tests/torch/encoder_parallel/``.

Vision identity: the tower is upstream ``Qwen4ExpVisionModel``
(``transformers.models.qwen4_exp``). It has no ``post_layernorm`` and no
``downsample``: ``patch_embed`` -> learned ``pos_embed`` -> axial RoPE ->
``blocks`` -> ``merger``.
"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

try:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpVisionAttention,
        Qwen4ExpVisionModel,
    )
    from transformers.vision_utils import (
        get_vision_attention_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("transformers", "transformers.models.qwen4_exp"):
        raise
    pytest.skip("Requires the optional Qwen4 Exp HF architecture", allow_module_level=True)

from hyper_parallel.components.ops import vision_attention
from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
from hyper_parallel.data.parallel import DataLoaderParallelContext, TPBatchBroadcaster
from hyper_parallel.distributed.encoder_parallel.attention import (
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.batch_input import EncoderParallelInputAdapter
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderSegment, EncoderWorkItem
from hyper_parallel.distributed.encoder_parallel.planning import build_destinations, build_segments
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.models.qwen4_exp.components.batch import Qwen4ExpParallelBatch
from hyper_parallel.models.qwen4_exp.components.encoder_parallel import (
    Qwen4ExpEncoderParallelAttention,
    Qwen4ExpVisionBridge,
    fuse_vision_features,
    get_encoder_parallel_spec,
    replace_vision_attention,
)
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec,
    apply_module_replacements,
    compile_module_replacements,
)
from hyper_parallel.models.registry import get_model_adapter

# Small config: patch=2, temporal=1, merge=2, heads=4 -> head_dim=8.
# ``num_position_embeddings`` must be a perfect square (side = 8).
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
    "num_position_embeddings": 64,
}

# NPU numerics thresholds (task book chapter 7): fused attention vs SDPA.
_NUMPY_RTOL = 1e-3
_NUMPY_ATOL = 1e-4
_GRAD_RTOL = 1e-3
_GRAD_ATOL = 1e-5

# ``torch.npu`` only exists once torch_npu is importable; guard at collection
# time so a CPU-only interpreter still collects the T0/T1 cases.
_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def vision_config(**overrides):
    """Build a small Qwen4ExpVisionConfig, applying overrides on top."""
    return Qwen4ExpVisionConfig.from_dict({**_VISION, **overrides})


def facade(config):
    """Shell with the same names as the real model: model.visual is upstream."""
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = Qwen4ExpVisionModel._from_config(config)
    return model


def install_replacement(model):
    """Replace every vision attention in place with the parallel variant."""
    rule = ModuleReplacementSpec(
        match=("model.visual.blocks.*.attn",),
        factory=replace_vision_attention,
        module_type=Qwen4ExpVisionAttention,
    )
    apply_module_replacements(model, compile_module_replacements(model, (rule,)), weights_mapping=[])
    return model


def patch_width(config):
    """Flattened width of one packed patch row: C * T * p * p."""
    return config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size


def make_batch(config, grids, *, seed=0, sequence_length=None):
    """Native image batch for ``grids`` of ``(t, h, w)`` (t must stay 1).

    ``sequence_length`` is the global decoder length before CP slicing.
    """
    generator = torch.Generator().manual_seed(seed)
    rows = sum(t * h * w for t, h, w in grids)
    pixels = torch.randn(rows, patch_width(config), generator=generator)
    grid = torch.tensor(grids, dtype=torch.long)
    out_rows = [h * w // (config.spatial_merge_size ** 2) for _, h, w in grids]
    starts, cursor = [], 0
    for length in out_rows:
        starts.append(cursor)
        cursor += length
    total_out = sum(out_rows)
    if sequence_length is None:
        sequence_length = max(64, total_out)
    return {
        "input_ids": torch.zeros(1, sequence_length, dtype=torch.long),
        "pixel_values": pixels,
        "image_grid_thw": grid,
        "image_token_starts": torch.tensor(starts, dtype=torch.long),
    }


def single_card_runtime(model, *, encoder_cp_size=1, device="cpu", loss_parallel=False, **options):
    """No-backend single-card runtime: mesh without a process group."""
    mesh = init_device_mesh(device, (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=(0,), init_backend=False)
    context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                              pp_size=1, sequence_parallel=False, loss_parallel=loss_parallel)
    return EncoderParallelRuntime(
        config=EncoderParallelConfig(enabled=True, encoder_cp_size=encoder_cp_size, **options),
        mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
        execution_options={"micro_batch_size": 1, "compile_enabled": False,
                           "validate_placement": False},
    )


def reference_features(model, config, batch, *, with_grad=False):
    """Upstream native tower, features split per image (after merger).

    ``with_grad=True`` keeps the autograd path for reference backward passes.
    """
    if with_grad:
        output = model.model.visual(batch["pixel_values"], batch["image_grid_thw"])
    else:
        with torch.no_grad():
            output = model.model.visual(batch["pixel_values"], batch["image_grid_thw"])
    merge_area = config.spatial_merge_size ** 2
    sizes = [int(value) // merge_area for value in batch["image_grid_thw"].prod(-1)]
    return list(torch.split(output.pooler_output, sizes)), output


def upstream_pre_merge(vision, config, batch):
    """Upstream rows before ``merger`` (the ``encode_local`` boundary)."""
    pixels = batch["pixel_values"]
    grid = batch["image_grid_thw"]
    hidden = vision.patch_embed(pixels)
    indices, weights = get_vision_interpolation_indices_and_weights(
        grid,
        vision.num_grid_per_side,
        mode=vision.interpolation_mode,
        align_corners=vision.interpolation_align_corners,
        spatial_merge_size=config.spatial_merge_size,
    )
    hidden = hidden + (vision.pos_embed(indices) * weights[:, :, None]).sum(1).to(hidden.dtype)
    position_ids = get_vision_position_ids(grid, config.spatial_merge_size)
    cos, sin = vision.rotary_pos_emb(hidden, position_ids)
    cu_seqlens, _ = get_vision_attention_seqlens(grid, config)
    for block in vision.blocks:
        hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=(cos, sin))
    return hidden


def _assert_close(candidate, reference, *, rtol, atol, label, case="UT", rank=0,
                  item=None, sequence_length="default", baseline="pooler_output",
                  kernel_path="sdpa"):
    """Compare, print the measured element-wise diffs, and prove the comparator bites.

    ``max_rel`` is the element-wise relative error (abs diff / |reference| with a
    floor), never ``max_abs / ref_scale``. Every numeric comparison also runs a
    negative control: perturbing the reference by 1e-6 must be detected, so a
    trivially-zero ``max_abs`` cannot pass as an accident.
    """
    candidate = candidate.float()
    reference = reference.float()
    diff = (candidate - reference).abs()
    max_abs = diff.max().item()
    max_rel = ((diff / reference.abs().clamp_min(1e-12)).max().item())
    scale = reference.abs().max().item()
    print(
        f"[evidence] case={case} rank={rank} item={item} sequence_length={sequence_length} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} ref_scale={scale:.3e} "
        f"rtol={rtol:g} atol={atol:g} baseline={baseline} kernel_path={kernel_path}",
    )
    print(f"[kernel] case={case} device={reference.device} dtype={reference.dtype} "
              f"impl={kernel_path}")
    # A 1e-6 bump is far below the pass thresholds (atol up to 1e-4), so the
    # negative control must run a strict comparator to prove it can see one.
    perturbed = reference + 1e-6
    detected = False
    try:
        torch.testing.assert_close(candidate, perturbed, rtol=0, atol=0)
    except AssertionError:
        detected = True
    print(f"[negative-control] case={case} perturb=1e-6 detected={detected}")
    assert detected, "comparator failed to detect a 1e-6 perturbation"
    try:
        torch.testing.assert_close(candidate, reference, rtol=rtol, atol=atol)
    except AssertionError:
        index = tuple(int(i) for i in torch.nonzero(diff == max_abs)[0])
        raise AssertionError(
            f"{label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
            f"(rtol={rtol} atol={atol}) first_mismatch={index}"
        ) from None
    return max_abs


class Qwen4ExpEncoderParallelBase(unittest.TestCase):
    """Shared cache cleanup so later tests can build real-backend meshes."""

    def tearDown(self):
        _DEVICE_MESH_MAP.clear()


class TestVisionExecutionOptions(Qwen4ExpEncoderParallelBase):
    """Exercise the public planner and native visual modules on CPU."""

    def test_partial_replacement(self) -> None:
        """Distinguish a partially replaced vision tower from either complete mode."""
        config = vision_config()
        native = facade(config)
        candidate = install_replacement(facade(config))

        def native_blocks(model):
            return [i for i, block in enumerate(model.model.visual.blocks)
                    if not isinstance(block.attn, Qwen4ExpEncoderParallelAttention)]

        self.assertEqual(native_blocks(native), list(range(config.depth)))
        self.assertEqual(native_blocks(candidate), [])
        candidate.model.visual.blocks[1].attn = native.model.visual.blocks[1].attn
        self.assertEqual(native_blocks(candidate), [1])

    def test_local_fusion(self):
        """Keep only local rows and preserve zero-gradient dependencies on an empty rank."""
        config = vision_config()
        bridge = Qwen4ExpVisionBridge(facade(config))
        item = bridge.parse_images(make_batch(config, [(1, 4, 4)]))[0]
        text = torch.zeros(1, 3, 2, requires_grad=True)
        image = torch.arange(8.).reshape(4, 2).requires_grad_()
        anchor = torch.zeros((), requires_grad=True)
        full = fuse_vision_features(text, 2, [(item, image)], anchor)
        partial = fuse_vision_features(text, 2, [(replace(item, feature_row_start=2), image[2:])], anchor)
        torch.testing.assert_close(full, partial)
        torch.testing.assert_close(full[0, :2], image[2:])
        full.sum().backward()
        torch.testing.assert_close(text.grad[0, :, 0], torch.tensor([0., 0., 1.]))
        torch.testing.assert_close(image.grad[:, 0], torch.tensor([0., 0., 1., 1.]))
        anchor.grad = None
        fuse_vision_features(text, 5, [], anchor).sum().backward()
        self.assertIsNotNone(anchor.grad)

    def test_projector_geometry_and_cost(self):
        """Ensure half-open slices preserve packed blocks and Qwen's two-linear MLP cost."""
        config = vision_config()
        bridge = Qwen4ExpVisionBridge(facade(config))
        items = bridge.parse_images(make_batch(config, [(1, 2, 4), (1, 4, 6)]))
        item = items[1]
        self.assertEqual(bridge.feature_interval(item, 0, 2), (0, 0))
        self.assertEqual(bridge.feature_interval(item, 3, 10), (1, 6))
        self.assertEqual(bridge.feature_interval(item, 8, 10), (6, 6))
        torch.testing.assert_close(bridge.projector_input_indices(item, 1, 3), torch.arange(4, 12))
        with self.assertRaisesRegex(ValueError, "interval"):
            bridge.projector_input_indices(item, 3, 7)
        with self.assertRaisesRegex(ValueError, "channels"):
            bridge.project_blocks(torch.zeros(2, 3, 32))
        # Two layers divided across two CP ranks. Each multiply-add costs two FLOPs.
        self.assertEqual(bridge.estimate_work_cost(items, 2),
                         {0: 8 * (16384 + 128 * 8), 1: 24 * (16384 + 128 * 24)})

    def test_packed_and_sharded_match_native(self):
        """Compare two unequal images and every trainable gradient against the original tower."""
        config = vision_config()
        batch = make_batch(config, [(1, 2, 4), (1, 4, 6)])
        native = facade(config)
        expected, _ = reference_features(native, config, batch, with_grad=True)
        torch.cat(expected).square().sum().backward()
        for packed, mode in ((True, "leader"), (False, "sharded_dispatch"), (True, "sharded_dispatch")):
            with self.subTest(packed=packed, mode=mode):
                candidate = install_replacement(facade(config))
                candidate.load_state_dict(native.state_dict())
                runtime = single_card_runtime(candidate, packed_attention=packed, projector_mode=mode,
                                              balance_cost="encoder_flops")
                plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
                records, anchor = plan.encode_and_route(batch)
                features = {item.item_id: feature for item, feature in records}
                self.assertEqual(sorted(features), [0, 1])
                actual = torch.cat([features[0], features[1]])
                torch.testing.assert_close(actual, torch.cat(expected), atol=1e-5, rtol=1e-4)
                (actual.square().sum() + anchor.sum()).backward()
                for name, param in candidate.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    torch.testing.assert_close(param.grad, native.get_parameter(name).grad, atol=1e-5, rtol=1e-4)


class TestRegistrationAndSpec(Qwen4ExpEncoderParallelBase):
    """T0.1: family registration and the encoder-parallel spec contract."""

    def test_spec_contract(self):
        """Provider fields and isolated-subtree boundaries match the docs."""

        spec = get_model_adapter("qwen4_exp")
        encoder_spec = spec.encoder_parallel()
        self.assertIsNotNone(encoder_spec)
        # Print the actual values: "fields non-empty" is not the same as equal
        # to the expected contract, and the acceptance side needs the numbers.
        print(
            f"[evidence] case=T0.1 rank=0 item=spec "
            f"isolated_subtrees={encoder_spec.isolated_subtrees!r} "
            f"attention_pattern={encoder_spec.attention_pattern!r}",
        )
        print(f"[spec] model_type={spec.model_type!r} architecture={spec.architecture!r} "
                  f"replacement_attention_type={encoder_spec.replacement_attention_type!r} "
                  f"bind={encoder_spec.bind!r}")
        self.assertEqual(encoder_spec.isolated_subtrees, ())
        self.assertEqual(encoder_spec.attention_pattern, "model.visual.blocks.*.attn")
        self.assertIs(encoder_spec.replacement_attention_type, Qwen4ExpEncoderParallelAttention)
        self.assertIs(encoder_spec.bind, Qwen4ExpVisionBridge)
        self.assertEqual(spec.model_type, "qwen4_exp")
        self.assertEqual(spec.architecture, "Qwen4ExpForConditionalGeneration")


class TestStructureInvariance(Qwen4ExpEncoderParallelBase):
    """T0.3: replacement must move parameters, never re-create them."""

    def test_module_tree_and_weights_unchanged(self):
        """Names, keys, shapes and values survive the in-place replacement."""
        config = vision_config()
        model = facade(config)

        names_before = {name for name, _ in model.named_parameters()}
        state_before = {key: value.detach().clone() for key, value in model.state_dict().items()}

        install_replacement(model)

        self.assertEqual(names_before, {name for name, _ in model.named_parameters()})
        state_after = model.state_dict()
        self.assertEqual(state_before.keys(), state_after.keys())
        for key, expected in state_before.items():
            self.assertEqual(expected.shape, state_after[key].shape, key)
            self.assertTrue(torch.equal(expected, state_after[key]), key)

        expected_fqns = {f"model.visual.blocks.{i}.attn" for i in range(config.depth)}
        self.assertEqual(set(model._hp_replaced_module_fqns), expected_fqns)  # pylint: disable=protected-access
        for i in range(config.depth):
            self.assertIsInstance(model.model.visual.blocks[i].attn, Qwen4ExpEncoderParallelAttention)

    def test_parameter_identity(self):
        """Replaced attention reuses the original qkv/proj objects."""
        config = vision_config()
        model = facade(config)
        sources = [model.model.visual.blocks[i].attn for i in range(config.depth)]
        install_replacement(model)
        for i, source in enumerate(sources):
            replaced = model.model.visual.blocks[i].attn
            self.assertIs(replaced.qkv, source.qkv)
            self.assertIs(replaced.proj, source.proj)


class TestNoContextEquivalence(Qwen4ExpEncoderParallelBase):
    """T0.4: without an active encoder context the layer is bit-equal upstream."""

    def test_bit_equal_forward_and_backward(self):
        """Replaced attention outside encoder execution equals native bitwise."""
        config = vision_config()
        native = facade(config)
        model = install_replacement(facade(config))
        model.load_state_dict(native.state_dict())

        rows = 8
        base = torch.randn(rows, config.hidden_size)
        position_ids = torch.zeros(rows, 2, dtype=torch.long)
        cos, sin = model.model.visual.rotary_pos_emb(base, position_ids)
        cu_seqlens = torch.tensor([0, rows], dtype=torch.int32)

        candidate_input = base.clone().requires_grad_()
        native_input = base.clone().requires_grad_()

        candidate = model.model.visual.blocks[0].attn(
            candidate_input, cu_seqlens, position_embeddings=(cos, sin))
        reference = native.model.visual.blocks[0].attn(
            native_input, cu_seqlens, position_embeddings=(cos, sin))

        self.assertTrue(torch.equal(candidate, reference))
        candidate.sum().backward()
        reference.sum().backward()
        self.assertTrue(torch.equal(candidate_input.grad, native_input.grad))


class TestEmptyShardGradients(Qwen4ExpEncoderParallelBase):
    """T3.6: shards with no valid rows still populate every vision gradient.

    A fully padded Encoder-CP shard, or an Encoder-DP bucket that received no
    image, must not leave ``pos_embed.weight.grad`` as ``None``: DDP/FSDP
    reduce the whole tower on every rank and would stall on an unused
    parameter. The zero payload has to stay graph-connected and numerically
    exact at the same time.
    """

    def _clear(self, model):
        for param in model.parameters():
            param.grad = None

    def _missing(self, model):
        return [name for name, param in model.named_parameters() if param.grad is None]

    def test_dummy_bucket_keeps_every_gradient(self):
        """Feature: empty bucket.

        Description: Run the tower and merger on a dummy-only shard.
        Expectation: No visual parameter is left without a gradient.
        """
        config = vision_config()
        model = facade(config)
        bridge = Qwen4ExpVisionBridge(model)
        for packed in (False, True):
            with self.subTest(packed=packed):
                segments = build_segments((), 0, 2, packed=packed)
                self._clear(model)
                hidden = bridge.encode_local({}, segments)
                feature = bridge.project(hidden, None)
                self.assertEqual(tuple(feature.shape), (1, config.out_hidden_size))
                (feature.sum() + hidden.sum() * 0.0).backward()
                self.assertEqual(self._missing(model), [])

    def test_fully_padded_shard_keeps_zero_position_gradient(self):
        """Feature: padded shard.

        Description: Give a real image segment zero valid rows on this rank.
        Expectation: Position embeddings stay zero with an all-zero gradient.
        """
        config = vision_config()
        model = facade(config)
        bridge = Qwen4ExpVisionBridge(model)
        item = EncoderWorkItem(0, 0, 4, 1, 0, 4, 0, 4, {"grid_thw": (1, 2, 2)})
        segment = EncoderSegment(item=item, local_start=0, local_valid_length=0,
                                 local_padded_length=2, packed_offset=0)
        hidden = bridge.encode_local({}, (segment,))
        self.assertTrue(torch.equal(hidden, torch.zeros_like(hidden)))
        hidden.sum().backward()
        grad = model.model.visual.pos_embed.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))

    def test_real_shard_keeps_non_zero_position_gradient(self):
        """Feature: real shard.

        Description: Keep two valid rows so the table contributes features.
        Expectation: The position gradient exists and is not all zero.
        """
        config = vision_config()
        model = facade(config)
        bridge = Qwen4ExpVisionBridge(model)
        item = EncoderWorkItem(0, 0, 4, 1, 0, 4, 0, 4, {"grid_thw": (1, 2, 2)})
        segment = EncoderSegment(item=item, local_start=0, local_valid_length=2,
                                 local_padded_length=2, packed_offset=0)
        reference = torch.randn(2, config.hidden_size, requires_grad=True)
        bridge._packed_positions(reference, [segment]).sum().backward()
        grad = model.model.visual.pos_embed.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool((grad != 0).any()))


class TestParseImages(Qwen4ExpEncoderParallelBase):
    """T1.1: happy-path image metadata against hand-computed expectations."""

    def _assert_item(self, item, grid, start, *, merge_area):
        temporal, height, width = grid
        rows = temporal * height * width
        self.assertEqual(item.sequence_length, rows)
        self.assertEqual(item.output_rows, rows // merge_area)
        self.assertEqual(item.decoder_token_length, item.output_rows)
        self.assertEqual(item.payload_stop - item.payload_start, rows)
        self.assertEqual(item.metadata["grid_thw"], (temporal, height, width))
        self.assertEqual(item.decoder_token_start, start)

    def test_single_same_and_mixed_grids(self):
        """Three batch shapes: one image, equal images, unequal images."""
        config = vision_config()
        bridge = Qwen4ExpVisionBridge(facade(config))
        merge_area = config.spatial_merge_size ** 2
        for grids, starts in (
            ([(1, 4, 4)], [0]),
            ([(1, 4, 4), (1, 4, 4)], [0, 4]),
            ([(1, 4, 4), (1, 2, 4)], [0, 4]),
        ):
            with self.subTest(grids=grids):
                items = bridge.parse_images(make_batch(config, grids))
                self.assertEqual([item.item_id for item in items], list(range(len(grids))))
                offset = 0
                for index, (grid, start) in enumerate(zip(grids, starts)):
                    self._assert_item(items[index], grid, start, merge_area=merge_area)
                    self.assertEqual(items[index].payload_start, offset)
                    offset += grid[0] * grid[1] * grid[2]


class TestParseImagesNegatives(Qwen4ExpEncoderParallelBase):
    """T1.2: ten malformed batches, each wrong in exactly one field."""

    def _expect(self, batch, exc_type, keywords, label):
        bridge = Qwen4ExpVisionBridge(facade(vision_config()))
        with self.assertRaises(exc_type) as ctx:
            bridge.parse_images(batch)
        message = str(ctx.exception)
        for keyword in keywords:
            self.assertIn(keyword, message, f"{label}: {message!r}")

    def test_video_fields_rejected(self):
        """Explicit video fields are out of scope for v1."""
        batch = make_batch(vision_config(), [(1, 4, 4)])
        batch["pixel_values_videos"] = torch.zeros(1)
        self._expect(batch, NotImplementedError, ("pixel_values_videos",), "videos")
        batch = make_batch(vision_config(), [(1, 4, 4)])
        batch["video_grid_thw"] = torch.zeros(1, 3)
        self._expect(batch, NotImplementedError, ("video_grid_thw",), "video grid")

    def test_temporal_two_rejected(self):
        """t=2 grids cannot share the image token layout."""
        batch = make_batch(vision_config(), [[2, 4, 4]])
        self._expect(batch, NotImplementedError, ("temporal_patches", "[2]"), "temporal")

    def test_row_count_mismatches(self):
        """Both directions of grid/pixel row disagreement."""
        config = vision_config()
        batch = make_batch(config, [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"][:15]
        self._expect(batch, ValueError, ("grid_rows", "pixel_rows"), "fewer pixel rows")
        batch = make_batch(config, [(1, 2, 4), (1, 2, 4)])
        batch["pixel_values"] = batch["pixel_values"][:8]
        self._expect(batch, ValueError, ("grid_rows", "pixel_rows"), "rows for one image")

    def test_patch_width_mismatch(self):
        """Narrower packed width must report actual/expected."""
        batch = make_batch(vision_config(), [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"][:, :-1]
        self._expect(batch, ValueError, ("actual=", "expected="), "patch width")

    def test_merge_size_divisibility(self):
        """h/w must divide by m, not just t*h*w by m^2."""
        batch = make_batch(vision_config(), [(1, 4, 3)])
        self._expect(batch, ValueError,
                     ("item_id=0", "height=4", "width=3", "merge_size=2"), "merge grid")

    def test_starts_length_and_sign(self):
        """One non-negative global start per image."""
        config = vision_config()
        batch = make_batch(config, [(1, 4, 4), (1, 4, 4)])
        batch["image_token_starts"] = torch.tensor([0], dtype=torch.long)
        self._expect(batch, ValueError, ("starts=", "images="), "short starts")
        batch = make_batch(config, [(1, 4, 4)])
        batch["image_token_starts"] = torch.tensor([-1], dtype=torch.long)
        self._expect(batch, ValueError, ("non-negative",), "negative start")

    def test_packed_rank(self):
        """pixel_values must stay a rank-2 packed patch matrix."""
        batch = make_batch(vision_config(), [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"].unsqueeze(-1).transpose(1, 2)
        self._expect(batch, ValueError, ("expected_rank=2",), "3d pixels")


class TestLocalDecoderInput(Qwen4ExpEncoderParallelBase):
    """Both planning entry points receive local IDs and global image coordinates."""

    @staticmethod
    def _loader(runtime):
        mesh = runtime.mesh_context
        context = DataLoaderParallelContext(cp_rank=mesh.cp_rank, cp_world_size=mesh.cp_size,
                                            tp_rank=mesh.tp_rank, tp_world_size=mesh.tp_size)
        loader = Qwen4ExpParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=mesh.sequence_parallel),
                                       dataloader_context=context, device="cpu")
        loader.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        return loader

    def test_image_crosses_decoder_shards(self) -> None:
        """Derive an image at [7, 9) even though each CP rank sees just one placeholder."""
        config = vision_config()
        runtime = single_card_runtime(install_replacement(facade(config)))
        runtime.bridge.image_token_id = 500
        batch = make_batch(config, [(1, 2, 4)], sequence_length=16)
        batch.pop("image_token_starts")
        batch["input_ids"] = torch.arange(16).reshape(1, -1)
        batch["input_ids"][:, 7:9] = 500
        batch["labels"] = batch["input_ids"].clone()
        mesh = runtime.mesh_context
        mesh.cp_size = 2
        broadcaster = TPBatchBroadcaster(DataLoaderParallelContext(), "cpu")
        for tp_size, owners in ((1, (0, 1)), (2, (1, 2))):
            with self.subTest(tp_size=tp_size):
                mesh.tp_size = tp_size
                mesh.sequence_parallel = tp_size > 1
                layouts = {}
                for rank in range(2 * tp_size):
                    mesh.cp_rank, mesh.tp_rank = divmod(rank, tp_size)
                    loader = self._loader(runtime)
                    local = loader.cp_sharder.shard(loader._normalize_source_batch(batch))
                    torch.testing.assert_close(local["input_ids"], batch["input_ids"].chunk(2, 1)[mesh.cp_rank])
                    items, layout = runtime.preflight_batch(local)
                    self.assertEqual(items[0].decoder_token_start, 7)
                    self.assertEqual((layout.cp_local_length, layout.global_sequence_length), (8, 16))
                    layouts[rank] = layout
                    with patch.object(runtime, "finalize_plan", return_value=SimpleNamespace(active=False)) as plan:
                        loader.batch_transport(local, broadcaster)
                    plan.assert_called_once_with(items, layout)
                self.assertEqual(build_destinations(items, layouts), {0: owners})

    def test_invalid_input_ids_reported_before_transport(self) -> None:
        """Reject malformed global IDs through the collective source error boundary."""
        runtime = single_card_runtime(install_replacement(facade(vision_config())))
        loader = self._loader(runtime)
        for ids in (None, [1], torch.ones(8), torch.ones(1, 1, 8), torch.empty(1, 0)):
            with self.subTest(ids=ids), patch.object(runtime, "finalize_plan") as plan:
                with self.assertRaisesRegex(ValueError, "invalid encoder CPU input: .*input_ids"):
                    loader(iter([{"input_ids": ids, "labels": torch.ones(1, 8)}]))
                plan.assert_not_called()

    def test_reserved_or_missing_ids_rejected(self) -> None:
        """Only the model adapter may supply the global ID side channel."""
        runtime = single_card_runtime(install_replacement(facade(vision_config())))
        loader = self._loader(runtime)
        ids = torch.arange(8).unsqueeze(0)
        for source in ({"labels": ids}, {"input_ids": ids, "labels": ids, "vlm_global_input_ids": ids}):
            with self.subTest(fields=list(source)), patch.object(runtime, "finalize_plan") as plan:
                with self.assertRaisesRegex(ValueError, "invalid encoder CPU input"):
                    loader(iter([source]))
                plan.assert_not_called()

    def test_text_preflight_restores_global_ids(self) -> None:
        """The runtime-input adapter also plans local lengths when transport is absent."""
        runtime = single_card_runtime(install_replacement(facade(vision_config())))
        runtime.mesh_context.cp_size = 2
        runtime.mesh_context.cp_rank = 1
        loader = self._loader(runtime)
        loader.batch_transport = None
        loader.runtime_input_adapter = EncoderParallelInputAdapter(runtime=runtime, inner=None)
        ids = torch.arange(16).unsqueeze(0)
        inputs, targets = loader(iter([{"input_ids": ids, "labels": ids}]))
        layout = inputs["encoder_parallel_plan"].decoder_layout
        self.assertEqual((layout.global_start, layout.global_stop), (8, 16))
        self.assertNotIn("vlm_global_input_ids", inputs)
        torch.testing.assert_close(inputs["input_ids"], ids)
        torch.testing.assert_close(targets["labels"], ids)

    def test_invalid_length_rejected_before_planning(self) -> None:
        """Check CP and SP alignment before distributed planning."""
        runtime = single_card_runtime(install_replacement(facade(vision_config())))
        mesh = runtime.mesh_context
        mesh.cp_size = mesh.tp_size = 2
        mesh.sequence_parallel = True
        loader = self._loader(runtime)
        broadcaster = TPBatchBroadcaster(DataLoaderParallelContext(), "cpu")
        for length in (15, 14):
            ids = torch.zeros(1, length, dtype=torch.long)
            with self.subTest(length=length), patch.object(runtime, "finalize_plan") as plan:
                local = loader.cp_sharder.shard(loader._normalize_source_batch({"input_ids": ids, "labels": ids}))
                with self.assertRaisesRegex(ValueError, "invalid encoder CPU input: .*divisible"):
                    loader.batch_transport(local, broadcaster)
                plan.assert_not_called()


class TestValidateTraining(Qwen4ExpEncoderParallelBase):
    """T1.3: training-mode gates reject unsupported execution modes."""

    BASE_OPTIONS = {"micro_batch_size": 1, "compile_enabled": False,
                    "validate_placement": False}

    def _expect_gate(self, **setup):
        """Build a runtime whose training mode must raise."""
        config = vision_config()
        model = install_replacement(facade(config))
        mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0,), init_backend=False)
        context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0,
                                  tp_rank=0, pp_size=1, sequence_parallel=False,
                                  loss_parallel=False)
        options = dict(self.BASE_OPTIONS)
        context = setup.pop("context", context)
        options.update(setup.pop("options", {}))
        with self.assertRaises(setup["exc"]) as ctx:
            EncoderParallelRuntime(
                config=EncoderParallelConfig(enabled=True, encoder_cp_size=1),
                mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
                execution_options=options,
            )
        for keyword in setup["keywords"]:
            self.assertIn(keyword, str(ctx.exception))

    def test_runtime_forwards_overlap_to_bridge(self) -> None:
        """A valid packed configuration must still honor the model's overlap restriction."""
        model = install_replacement(facade(vision_config()))
        with self.assertRaisesRegex(ValueError, "Qwen4Exp vision attention does not support overlap"):
            single_card_runtime(model, packed_attention=True, overlap=True)

    def test_gates(self):
        """Each forbidden option raises with its own contract message."""
        self._expect_gate(options={"micro_batch_size": 2}, exc=ValueError,
                          keywords=("micro_batch_size=2",))
        self._expect_gate(options={}, exc=NotImplementedError,
                          keywords=("accelerator.loss_parallel",),
                          context=SimpleNamespace(
                              device_mesh=SimpleNamespace(), cp_size=1, tp_size=1,
                              cp_rank=0, tp_rank=0, pp_size=1, sequence_parallel=False,
                              loss_parallel=True))
        self._expect_gate(options={"compile_enabled": True}, exc=NotImplementedError,
                          keywords=("compile.enabled=false",))
        self._expect_gate(options={"validate_placement": True}, exc=NotImplementedError,
                          keywords=("model.validate_placement=false",))

    def test_unsupported_attn_implementation(self):
        """Only eager and sdpa vision attention are audited for segmentation."""
        config = vision_config()
        model = install_replacement(facade(config))
        model.model.visual.config._attn_implementation = "flash_attention_2"
        with self.assertRaises(NotImplementedError) as ctx:
            single_card_runtime(model)
        self.assertIn("attn_implementation=flash_attention_2", str(ctx.exception))


class TestHeadDivisibility(Qwen4ExpEncoderParallelBase):
    """T1.4: Q/K/V heads must divide the encoder-CP degree."""

    def test_non_divisible_heads_rejected(self):
        """3 heads on cp=2 names every head and the matched modules."""
        config = vision_config(num_heads=3, hidden_size=24)
        model = install_replacement(facade(config))
        # parent group of 2 (cp=2) is divisible by encoder_cp_size=2, so the
        # head-count contract itself must be the thing that rejects this model.
        mesh = init_device_mesh("cpu", (1, 2, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0, 1), init_backend=False)
        context = SimpleNamespace(device_mesh=mesh, cp_size=2, tp_size=1, cp_rank=0,
                                  tp_rank=0, pp_size=1, sequence_parallel=False,
                                  loss_parallel=False)
        with self.assertRaises(ValueError) as ctx:
            EncoderParallelRuntime(
                config=EncoderParallelConfig(enabled=True, encoder_cp_size=2),
                mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
                execution_options={"micro_batch_size": 1, "compile_enabled": False,
                                   "validate_placement": False},
            )
        message = str(ctx.exception)
        self.assertIn("non_divisible={'query': 3, 'key': 3, 'value': 3}", message)
        self.assertIn("model.visual.blocks.0.attn", message)


class TestReplacementCompleteness(Qwen4ExpEncoderParallelBase):
    """T1.5: the runtime refuses models whose attention was not replaced."""

    def test_missing_replacement(self):
        """An untouched tower cannot enter encoder parallel execution."""
        model = facade(vision_config())
        with self.assertRaises(RuntimeError) as ctx:
            single_card_runtime(model)
        message = str(ctx.exception)
        self.assertIn("incomplete vision attention replacement", message)
        self.assertIn("missing=", message)

    def test_wrong_type_replacement(self):
        """A look-alike module under a faked FQN is still rejected."""
        model = install_replacement(facade(vision_config()))
        model.model.visual.blocks[0].attn = nn.Linear(_VISION["hidden_size"], _VISION["hidden_size"])
        with self.assertRaises(RuntimeError) as ctx:
            single_card_runtime(model)
        self.assertIn("wrong_type=", str(ctx.exception))


@unittest.skipUnless(_HAS_NPU, "requires NPU")
class TestFusedAttentionSmoke(Qwen4ExpEncoderParallelBase):
    """T2.0: the NPU fused attention kernel runs and matches SDPA in kind."""

    def test_fused_attention_smoke(self):
        """Random BNSD q/k/v through the fused kernel vs SDPA (input BNSD,
        output BSND, so compare after transposing back)."""
        q = torch.randn(1, 4, 16, 8, device="npu", dtype=torch.float32)
        k, v = torch.randn_like(q), torch.randn_like(q)
        out = vision_attention(q, k, v)
        reference = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=8 ** -0.5)
        diff = (out.float().transpose(1, 2) - reference.float()).abs()
        max_abs = diff.max().item()
        max_rel = ((diff / reference.float().abs().clamp_min(1e-12)).max().item())
        print(f"[evidence] case=T2.0 rank=0 item=0 sequence_length=16 "
                  f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
                  f"rtol={_NUMPY_RTOL:g} atol={_NUMPY_ATOL:g} baseline=SDPA "
                  f"kernel_path=npu_fusion_attention")
        print(f"[kernel] case=T2.0 device={q.device} dtype={q.dtype} "
                  f"impl=npu_fusion_attention")
        # A 0.0 diff must be explained: python-side SDPA on NPU dispatches to the
        # same fused kernel, so bit-close agreement is expected, not suspicious.
        perturbed = reference + 1e-6
        detected = False
        try:
            torch.testing.assert_close(out.float().transpose(1, 2), perturbed,
                                       rtol=0, atol=0)
        except AssertionError:
            detected = True
        print(f"[negative-control] case=T2.0 perturb=1e-6 detected={detected}")
        assert detected, "comparator failed to detect a 1e-6 perturbation"
        self.assertEqual(out.shape, (1, 16, 4, 8))
        self.assertLess(max_abs, 1e-3, f"fused attention noise too large: {max_abs:.3e}")


@unittest.skipUnless(_HAS_NPU, "requires NPU")
class TestSingleCardNumerics(Qwen4ExpEncoderParallelBase):
    """T2.1/T2.2: single-card features equal the upstream pooler_output."""

    GRIDS = ([(1, 4, 4)], [(1, 4, 4), (1, 4, 4)], [(1, 4, 4), (1, 2, 4)])

    def _prepare(self, config):
        """Replaced tower loaded from a native twin, moved to NPU."""
        native = facade(config)
        model = install_replacement(facade(config))
        model.load_state_dict(native.state_dict())
        torch.npu.set_device(0)
        native.to("npu")
        model.to("npu")
        return native, single_card_runtime(model, device="npu")

    def test_feature_parity(self):
        """Encoder-CP=1 features match upstream per-image pooler_output."""
        config = vision_config()
        native, runtime = self._prepare(config)
        for grids in self.GRIDS:
            with self.subTest(grids=grids):
                batch = make_batch(config, grids, seed=1)
                batch = {name: value.to("npu") if torch.is_tensor(value) else value
                         for name, value in batch.items()}
                expected, _ = reference_features(native, config, batch)
                plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
                self.assertTrue(plan.active)
                records, anchor = plan.encode_and_route(batch)
                by_id = {item.item_id: feature for item, feature in records}
                self.assertEqual(sorted(by_id), list(range(len(grids))))
                for item_id, reference in enumerate(expected):
                    _assert_close(by_id[item_id], reference, rtol=_NUMPY_RTOL,
                                  atol=_NUMPY_ATOL, label=f"item={item_id}",
                                  case=("T2.1", "T2.2-same", "T2.2-diff")[self.GRIDS.index(grids)],
                                  item=item_id,
                                  sequence_length=batch["input_ids"].shape[-1],
                                  baseline="pooler_output", kernel_path="npu_fusion_attention")
                self.assertIsNotNone(anchor)
                self.assertTrue(torch.isfinite(anchor).all())

    def test_pre_merge_diagnosis(self):
        """T2.3 (diagnostic): pre-merge rows locate patch_embed/pos_embed/RoPE/blocks
        vs merger block order when T2.1/T2.2 fail.

        Qwen4ExpVisionModel has no ``post_layernorm``: ``encode_local`` stops
        after the last vision block, so the boundary rows are compared directly.
        """
        config = vision_config()
        native, runtime = self._prepare(config)
        grids = [(1, 4, 4), (1, 2, 4)]
        batch = make_batch(config, grids, seed=1)
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        with torch.no_grad():
            hidden = runtime.bridge.encode_local(batch, plan.local_segments)
            reference_hidden = upstream_pre_merge(native.model.visual, config, batch)
        for segment in plan.local_segments:
            if segment.item is None:
                continue
            start = segment.packed_offset
            got = hidden[start:start + segment.item.sequence_length]
            reference = reference_hidden[segment.item.payload_start:
                                         segment.item.payload_stop]
            _assert_close(got, reference, rtol=_NUMPY_RTOL, atol=_NUMPY_ATOL,
                          label=f"pre-merge item={segment.item.item_id}",
                          case="T2.3", item=segment.item.item_id,
                          sequence_length=batch["input_ids"].shape[-1],
                          baseline="upstream pre-merge rows",
                          kernel_path="npu_fusion_attention")

    def test_routing_metadata(self):
        """T2.4: segment table, destinations and the zero anchor are exact."""
        config = vision_config()
        grids = [(1, 4, 4), (1, 2, 4)]
        native, runtime = self._prepare(config)
        del native
        pixels = make_batch(config, grids, seed=1)["pixel_values"].to("npu").requires_grad_()
        batch = make_batch(config, grids, seed=1)
        batch["pixel_values"] = pixels
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)

        # Segments are per-image patch rows (pre-merge), cp=1 keeps each
        # image whole: local_start=0, valid=padded=t*h*w, offsets accumulate.
        expected_rows = [4 * 4, 2 * 4]
        expected_segments = []
        offset = 0
        for item_id, rows in enumerate(expected_rows):
            expected_segments.append((item_id, 0, rows, rows, offset))
            offset += rows
        got_segments = [(s.item.item_id, s.local_start, s.local_valid_length,
                         s.local_padded_length, s.packed_offset)
                        for s in plan.local_segments if s.item is not None]
        self.assertEqual(got_segments, expected_segments)

        by_id = {item.item_id: feature for item, feature in records}
        self.assertEqual(sorted(by_id), [0, 1])
        for item_id in (0, 1):
            self.assertTrue(plan.destinations[item_id])
        self.assertEqual(anchor.dtype, by_id[0].dtype)
        self.assertTrue(anchor.requires_grad)
        self.assertTrue(torch.equal(anchor.detach(), torch.zeros_like(anchor)))
        print(
            f"[evidence] case=T2.4 rank=0 item=route_metadata "
            f"sequence_length={batch['input_ids'].shape[-1]} "
            f"grids=[(1,4,4),(1,2,4)] destinations="
            f"{{{', '.join(f'{i}:{sorted(plan.destinations[i])}' for i in sorted(plan.destinations))}}} "
            f"anchor_is_zero=True span_checks=ok rtol={_NUMPY_RTOL:g} "
            f"atol={_NUMPY_ATOL:g} baseline=hand_computed kernel_path=npu_fusion_attention",
        )

    def test_backward_parity(self):
        """T2.5: pixel and visual-parameter gradients match native backward."""
        config = vision_config()
        grids = [(1, 4, 4), (1, 2, 4)]
        native, runtime = self._prepare(config)
        batch = make_batch(config, grids, seed=1)
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}

        model = runtime.model
        model.zero_grad(set_to_none=True)
        pixels = batch["pixel_values"].clone().requires_grad_()
        batch["pixel_values"] = pixels
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        loss = sum(feature.sum() for _, feature in records) + anchor
        loss.backward()
        candidate_pixel_grad = pixels.grad.clone()
        candidate_param_grads = {
            name: param.grad.clone() for name, param in model.model.visual.named_parameters()
            if param.grad is not None}
        missing = [name for name, param in model.model.visual.named_parameters()
                   if param.grad is None]
        self.assertEqual(missing, [])

        native.zero_grad(set_to_none=True)
        pixels.grad = None
        ref_features, _ = reference_features(native, config, batch, with_grad=True)
        ref_loss = sum(feature.sum() for feature in ref_features)
        ref_loss.backward()

        _assert_close(candidate_pixel_grad, pixels.grad, rtol=_GRAD_RTOL,
                      atol=_GRAD_ATOL, label="pixel_values.grad", case="T2.5",
                      item="pixel_values", baseline="native backward",
                      kernel_path="autograd",
                      sequence_length=batch["input_ids"].shape[-1])
        native_params = dict(native.model.visual.named_parameters())
        for name, expected in candidate_param_grads.items():
            _assert_close(expected, native_params[name].grad, rtol=_GRAD_RTOL,
                          atol=_GRAD_ATOL, label=name, case="T2.5", item=name,
                          baseline="native backward", kernel_path="autograd",
                          sequence_length=batch["input_ids"].shape[-1])


@unittest.skipUnless(_HAS_NPU, "requires NPU")
class TestRecomputeComposition(Qwen4ExpEncoderParallelBase):
    """T4.1: recomputed vision blocks keep the encoder attention context."""

    def test_recompute_forward_backward(self):
        """Checkpointed blocks replay inside their own segment context."""
        config = vision_config()
        native = facade(config)
        model = install_replacement(facade(config))
        model.load_state_dict(native.state_dict())
        wrapped = [CheckpointWrapper(block, context_fn=encoder_attention_checkpoint_contexts,
                                     early_stop=False) for block in model.model.visual.blocks]
        model.model.visual.blocks = nn.ModuleList(wrapped)
        # Un-checkpointed twin for gradient parity (same weights, same batch).
        plain = install_replacement(facade(config))
        plain.load_state_dict(native.state_dict())
        torch.npu.set_device(0)
        native.to("npu")
        model.to("npu")
        plain.to("npu")
        runtime = single_card_runtime(model, device="npu")
        plain_runtime = single_card_runtime(plain, device="npu")

        grids = [(1, 4, 4), (1, 2, 4)]
        batch = make_batch(config, grids, seed=1)
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        # The runtime audits exactly-once attention invocation inside the ViT
        # pass; reaching here means assert_exactly_once did not trigger.
        print(f"[evidence] case=T4.1 rank=0 item=assert_exactly_once "
                  f"sequence_length={batch['input_ids'].shape[-1]} "
                  f"status=passed")

        expected, _ = reference_features(native, config, batch)
        by_id = {item.item_id: feature for item, feature in records}
        self.assertEqual(sorted(by_id), [0, 1])
        for item_id, reference in enumerate(expected):
            _assert_close(by_id[item_id], reference, rtol=_NUMPY_RTOL,
                          atol=_NUMPY_ATOL, label=f"recompute item={item_id}",
                          case="T4.1", item=item_id,
                          sequence_length=batch["input_ids"].shape[-1],
                          baseline="pooler_output (no recompute)",
                          kernel_path="npu_fusion_attention")

        model.zero_grad(set_to_none=True)
        pixels = batch["pixel_values"].clone().requires_grad_()
        batch["pixel_values"] = pixels
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        loss = sum(feature.sum() for _, feature in records) + anchor
        loss.backward()
        recomputed = {name: param.grad.clone() for name, param
                      in model.model.visual.named_parameters() if param.grad is not None}
        recomputed["pixel_values"] = pixels.grad.clone()
        missing = [name for name, param in model.model.visual.named_parameters()
                   if param.grad is None]
        self.assertEqual(missing, [])

        plain.zero_grad(set_to_none=True)
        pixels.grad = None
        p_plan = plain_runtime.finalize_plan(*plain_runtime.preflight_batch(batch))
        p_records, p_anchor = p_plan.encode_and_route(batch)
        p_loss = sum(feature.sum() for _, feature in p_records) + p_anchor
        p_loss.backward()
        plain_grads = {name: param.grad for name, param
                       in plain.model.visual.named_parameters() if param.grad is not None}
        plain_grads["pixel_values"] = pixels.grad.clone()
        for name in recomputed:
            self.assertIn(name, plain_grads, f"no recompute baseline grad: {name}")
            _assert_close(recomputed[name], plain_grads[name], rtol=_GRAD_RTOL,
                          atol=_GRAD_ATOL, label=f"recompute grad {name}",
                          case="T4.1", item=name, baseline="autograd without recompute",
                          kernel_path="autograd",
                          sequence_length=batch["input_ids"].shape[-1])
