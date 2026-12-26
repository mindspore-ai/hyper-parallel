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
"""Automated acceptance tests for the GLM-5.3-Flash vision parallel adapter.

Covers the auto-test task matrix T0 (registration/structure), T1 (parse and
training gates) on CPU, and T2 (single-card numerics) on NPU. Multi-card cases
live in ``tests/torch/encoder_parallel/``.
"""

import math
import unittest
from inspect import signature
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextModel as HFGlm5NextModel,
    Glm5NextVisionAttention,
)
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
from hyper_parallel.distributed.encoder_parallel.attention import (
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.planning import DecoderSequenceLayout
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.models.glm5_next.components.batch import Glm5NextOmniBatch
from hyper_parallel.models.glm5_next.components.encoder_parallel import (
    Glm5NextEncoderParallelAttention,
    get_encoder_parallel_spec,
    replace_vision_attention,
)
from hyper_parallel.models.glm5_next.components.image_metadata import (
    derive_image_token_starts,
    take_source_batch_error,
)
from hyper_parallel.models.glm5_next.components.vision_parallel import bind_vision_tower
from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC
from hyper_parallel.models.glm5_next.modeling_glm5_next import Glm5NextModel, Glm5NextVisionModel
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec,
    apply_module_replacements,
    compile_module_replacements,
)
from tests.common.evidence import emit_line

# Small config: patch=2, temporal=1, merge=2, heads=4 -> head_dim=8.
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

# NPU numerics thresholds (task book chapter 7): fused attention vs SDPA.
_NUMPY_RTOL = 1e-3
_NUMPY_ATOL = 1e-4
_GRAD_RTOL = 1e-3
_GRAD_ATOL = 1e-5


def _vision_config(**overrides):
    """Build a small Glm5NextVisionConfig, applying overrides on top."""
    return Glm5NextVisionConfig(**{**_VISION, **overrides})


def _facade(config):
    """Shell with the same names as the real model: model.visual is upstream."""
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = Glm5NextVisionModel(config)
    return model


def _install_replacement(model):
    """Replace every vision attention in place with the parallel variant."""
    rule = ModuleReplacementSpec(
        match=("model.visual.blocks.*.attn",),
        factory=replace_vision_attention,
        module_type=Glm5NextVisionAttention,
    )
    apply_module_replacements(model, compile_module_replacements(model, (rule,)), weights_mapping=[])
    return model


def _patch_width(config):
    """Flattened width of one packed patch row: C * T * p * p."""
    return config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size


def _make_batch(config, grids, *, seed=0, sequence_length=None):
    """Native image batch for ``grids`` of ``(t, h, w)`` (t must stay 1).

    ``sequence_length`` is the CP-local decoder length. Single card uses the
    default; multi-card must pass ``sum(output_rows) // cp`` so image spans
    spread across decoder ranks instead of all landing on rank 0.
    """
    generator = torch.Generator().manual_seed(seed)
    rows = sum(t * h * w for t, h, w in grids)
    pixels = torch.randn(rows, _patch_width(config), generator=generator)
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
        # Declared as a required forward field by the validation spec (V4.1);
        # the UT runtime never reads it, but the batch must carry it.
        "labels": torch.zeros(1, sequence_length, dtype=torch.long),
        "pixel_values": pixels,
        "image_grid_thw": grid,
        "image_token_starts": torch.tensor(starts, dtype=torch.long),
    }


def _single_card_runtime(model, *, encoder_cp_size=1, device="cpu", loss_parallel=False,
                         micro_batch_size=1, **config_overrides):
    """No-backend single-card runtime: mesh without a process group."""
    mesh = init_device_mesh(device, (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=(0,), init_backend=False)
    context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                              pp_size=1, sequence_parallel=False, loss_parallel=loss_parallel)
    return EncoderParallelRuntime(
        config=EncoderParallelConfig(enabled=True, encoder_cp_size=encoder_cp_size, **config_overrides),
        mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
        execution_options={"micro_batch_size": micro_batch_size, "compile_enabled": False,
                           "validate_placement": False},
    )


def _reference_features(model, config, batch, *, with_grad=False):
    """Upstream native tower, features split per image (after downsample+merger).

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
    try:
        torch.testing.assert_close(candidate, reference, rtol=rtol, atol=atol)
    except AssertionError:
        index = tuple(int(i) for i in torch.nonzero(diff == max_abs)[0])
        raise AssertionError(
            f"{label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
            f"(rtol={rtol} atol={atol}) first_mismatch={index}"
        ) from None
    return max_abs


class Glm5NextEncoderParallelBase(unittest.TestCase):
    """Shared cache cleanup so later tests can build real-backend meshes."""

    def tearDown(self) -> None:
        """Drop cached meshes so later cases build clean ones."""
        _DEVICE_MESH_MAP.clear()


class TestRegistrationAndSpec(Glm5NextEncoderParallelBase):
    """T0.1: family registration and the encoder-parallel spec contract."""

    def test_spec_contract(self):
        """Provider fields and isolated-subtree boundaries match the docs."""

        spec = MODEL_SPEC
        encoder_spec = spec.encoder_parallel()
        self.assertIsNotNone(encoder_spec)
        # Print the actual values: "fields non-empty" is not the same as equal
        # to the expected contract, and the acceptance side needs the numbers.
        emit_line(
            f"[evidence] case=T0.1 rank=0 item=spec "
            f"isolated_subtrees={encoder_spec.isolated_subtrees!r} "
            f"attention_pattern={encoder_spec.attention_pattern!r}",
        )
        emit_line(f"[spec] model_type={spec.model_type!r} architecture={spec.architecture!r} "
              f"replacement_attention_type={encoder_spec.replacement_attention_type!r} "
              f"bind={encoder_spec.bind!r}")
        self.assertEqual(encoder_spec.isolated_subtrees, ())
        self.assertEqual(encoder_spec.attention_pattern, "model.visual.blocks.*.attn")
        self.assertIs(encoder_spec.replacement_attention_type, Glm5NextEncoderParallelAttention)
        self.assertIs(encoder_spec.bind, bind_vision_tower)
        self.assertEqual(spec.model_type, "glm5_next")


class TestStructureInvariance(Glm5NextEncoderParallelBase):
    """T0.3: replacement must move parameters, never re-create them."""

    def test_module_tree_and_weights_unchanged(self):
        """Names, keys, shapes and values survive the in-place replacement."""
        config = _vision_config()
        model = _facade(config)

        names_before = {name for name, _ in model.named_parameters()}
        state_before = {key: value.detach().clone() for key, value in model.state_dict().items()}

        _install_replacement(model)

        self.assertEqual(names_before, {name for name, _ in model.named_parameters()})
        state_after = model.state_dict()
        self.assertEqual(state_before.keys(), state_after.keys())
        for key, expected in state_before.items():
            self.assertEqual(expected.shape, state_after[key].shape, key)
            self.assertTrue(torch.equal(expected, state_after[key]), key)

        expected_fqns = {f"model.visual.blocks.{i}.attn" for i in range(config.depth)}
        self.assertEqual(set(model._hp_replaced_module_fqns), expected_fqns)  # pylint: disable=protected-access
        for i in range(config.depth):
            self.assertIsInstance(model.model.visual.blocks[i].attn, Glm5NextEncoderParallelAttention)

    def test_parameter_identity(self):
        """Replaced attention reuses the original qkv/proj/norm objects."""
        config = _vision_config()
        model = _facade(config)
        sources = [model.model.visual.blocks[i].attn for i in range(config.depth)]
        _install_replacement(model)
        for i, source in enumerate(sources):
            replaced = model.model.visual.blocks[i].attn
            self.assertIs(replaced.qkv, source.qkv)
            self.assertIs(replaced.proj, source.proj)
            self.assertIs(replaced.q_norm, source.q_norm)
            self.assertIs(replaced.k_norm, source.k_norm)


class TestNoContextEquivalence(Glm5NextEncoderParallelBase):
    """T0.4: without an active encoder context the layer is bit-equal upstream."""

    def test_bit_equal_forward_and_backward(self):
        """Replaced attention outside encoder execution equals native bitwise."""
        config = _vision_config()
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())

        rows = 8
        base = torch.randn(rows, 32)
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


class TestParseImages(Glm5NextEncoderParallelBase):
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
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        merge_area = config.spatial_merge_size ** 2
        for grids, starts in (
            ([(1, 4, 4)], [0]),
            ([(1, 4, 4), (1, 4, 4)], [0, 4]),
            ([(1, 4, 4), (1, 2, 4)], [0, 4]),
        ):
            with self.subTest(grids=grids):
                items = bridge.parse_images(_make_batch(config, grids))
                self.assertEqual([item.item_id for item in items], list(range(len(grids))))
                offset = 0
                for index, (grid, start) in enumerate(zip(grids, starts)):
                    self._assert_item(items[index], grid, start, merge_area=merge_area)
                    self.assertEqual(items[index].payload_start, offset)
                    offset += grid[0] * grid[1] * grid[2]


class TestGlmOmniIntegration(Glm5NextEncoderParallelBase):
    """Exercise GLM's batch and decoder boundaries without a real process group."""

    def test_bad_image_metadata_defers_then_fails_through_transport_agreement(self):
        """A derivation failure must surface from the transport, not from the batch."""
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        cp_context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                    dataloader_context=cp_context)
        transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
        batcher.batch_transport = transport
        batch = _make_batch(config, [(1, 2, 4)])
        del batch["image_token_starts"]
        # A (1, 2, 4) grid can only produce two placeholders; three are supplied.
        batch.update(input_ids=torch.tensor([[5, 6, 7, 99, 99, 99, 8, 9]]),
                     labels=torch.tensor([[-100, -100, -100, 4, 5, 6, 8, 9]]))
        with self.assertRaisesRegex(ValueError, "run length does not match"):
            derive_image_token_starts(batch, {"image_token_id": 99})

        normalized = batcher._normalize_source_batch(batch)
        deferred = take_source_batch_error(normalized)
        self.assertIn("run length does not match", deferred)
        self.assertNotIn("image_token_starts", normalized)

        source = transport._prepare_source(batcher.cp_sharder.shard(normalized))
        self.assertIn("run length does not match", source["_encoder_transport_metadata"][2])
        with self.assertRaisesRegex(ValueError, "source batch rejected before CP sharding"):
            transport._check_source_errors(source["_encoder_transport_metadata"][2], torch.device("cpu"))

    def test_cp_aligned_padding_defers_then_fails_through_transport_agreement(self):
        """A CP-alignment padding tail must not raise before the transport."""
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        cp_context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                    dataloader_context=cp_context)
        transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
        batcher.batch_transport = transport
        batch = _make_batch(config, [(1, 2, 4)], sequence_length=8)
        # pad_to_length=false pads the odd 7-token row up to the TP * CP
        # alignment and records the tail as its own document, so the row no
        # longer holds exactly one unpadded span.
        batch["cu_seq_lens"] = torch.tensor([0, 7, 8], dtype=torch.int32)

        normalized = batcher._normalize_source_batch(batch)
        deferred = take_source_batch_error(normalized)
        self.assertIn("Invalid GLM row boundaries", deferred)
        self.assertIn("[0, 7, 8]", deferred)

        source = transport._prepare_source(batcher.cp_sharder.shard(normalized))
        self.assertIn("Invalid GLM row boundaries", source["_encoder_transport_metadata"][2])
        with self.assertRaisesRegex(ValueError, "source batch rejected before CP sharding"):
            transport._check_source_errors(source["_encoder_transport_metadata"][2], torch.device("cpu"))

    def test_padding_tail_still_rejected_without_transport(self):
        """Without a transport there is no peer to agree with, so fail eagerly."""
        config = _vision_config()
        cp_context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                    dataloader_context=cp_context)
        batch = _make_batch(config, [(1, 2, 4)], sequence_length=8)
        batch["cu_seq_lens"] = torch.tensor([0, 7, 8], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "Invalid GLM row boundaries"):
            batcher._normalize_source_batch(batch)

    def test_malformed_boundary_still_reaches_transport_agreement(self):
        """A boundary the CP sharder also rejects must survive up to the transport."""
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        cp_context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        for boundaries in ([3, 8], [0, 6]):
            with self.subTest(boundaries=boundaries):
                batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                            dataloader_context=cp_context)
                transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
                batcher.batch_transport = transport
                batch = _make_batch(config, [(1, 2, 4)], sequence_length=8)
                batch["cu_seq_lens"] = torch.tensor(boundaries, dtype=torch.int32)

                normalized = batcher._normalize_source_batch(batch)
                deferred = take_source_batch_error(normalized)
                self.assertIn("Invalid GLM row boundaries", deferred)
                self.assertIn(f"boundaries={boundaries}", deferred)
                # The sharder validates the same start/end contract, so the
                # condemned batch carries a span it accepts.
                self.assertEqual(normalized["cu_seq_lens"].tolist(), [0, 8])
                source = transport._prepare_source(batcher.cp_sharder.shard(normalized))
                self.assertIn("Invalid GLM row boundaries", source["_encoder_transport_metadata"][2])
                with self.assertRaisesRegex(ValueError, "source batch rejected before CP sharding"):
                    transport._check_source_errors(source["_encoder_transport_metadata"][2], torch.device("cpu"))

    def test_rank_one_batch_keeps_global_image_source_and_local_targets(self):
        """Compute image coordinates and next-token targets before CP splits the row."""
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        cp_context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                    dataloader_context=cp_context)
        transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
        batcher.batch_transport = transport
        batch = _make_batch(config, [(1, 2, 4)])
        del batch["image_token_starts"]
        batch.update(input_ids=torch.tensor([[5, 6, 7, 99, 99, 8, 9, 10]]),
                     labels=torch.tensor([[-100, -100, -100, -100, -100, 8, 9, 10]]))
        local_batch = batcher.cp_sharder.shard(batcher._normalize_source_batch(batch))
        items = bridge.parse_images(local_batch)
        self.assertEqual(items[0].decoder_token_start, 3)
        self.assertTrue(torch.equal(local_batch["position_ids"], torch.tensor([[4, 5, 6, 7]])))
        self.assertTrue(torch.equal(local_batch["shift_labels"], torch.tensor([[8, 9, 10, -100]])))
        self.assertTrue(torch.equal(local_batch["mtp_labels"], torch.tensor([[9, 10, -100, -100]])))
        self.assertTrue(torch.equal(local_batch["mtp_counts"], torch.tensor([3, 3])))

    def test_multirow_images_keep_owner_after_sharding(self):
        """Rows with two, zero and one images share a payload but retain separate token coordinates."""
        config = _vision_config()
        bridge = bind_vision_tower(_facade(config))
        context = SimpleNamespace(cp_world_size=2, tp_world_size=1, cp_rank=1, distributed_enabled=True)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        batcher = Glm5NextOmniBatch(image_token_id=99, mtp=True, mesh_context=mesh, device="cpu",
                                    dataloader_context=context)
        batcher.batch_transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
        batch = _make_batch(config, [(1, 2, 2), (1, 2, 4), (1, 2, 2)])
        ids = torch.tensor([[99, 2, 3, 99, 99, 6], [1, 2, 3, 4, 0, 0], [1, 99, 3, 4, 5, 6]])
        batch.update(input_ids=ids, labels=ids.masked_fill(ids == 0, -100),
                     attention_mask=ids.ne(0), cu_seq_lens=torch.tensor([0, 6, 10, 12, 18]),
                     image_token_starts=torch.tensor([0, 3, 1]))
        local = batcher.cp_sharder.shard(batcher._normalize_source_batch(batch))
        items = bridge.parse_images(local)
        self.assertEqual([(item.batch_index, item.decoder_token_start, item.payload_start) for item in items],
                         [(0, 0, 0), (0, 3, 4), (2, 1, 12)])
        torch.testing.assert_close(local["position_ids"], torch.arange(3, 6).expand(3, 3))
        self.assertTrue(local["shift_labels"][1].eq(-100).all())

    def test_tp_sp_row_local_injection(self):
        """Only the owning row receives the routed feature and its gradient."""
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        for sp in (False, True):
            with self.subTest(sp=sp):
                mesh = SimpleNamespace(cp_size=2, tp_size=2, cp_rank=1, tp_rank=1, sequence_parallel=sp)
                layout = DecoderSequenceLayout.build(mesh_context=mesh, cp_local_length=4)
                hidden = torch.randn(2, 4, 2, requires_grad=True)
                local = hidden[:, 2:] if sp else hidden
                backbone = SimpleNamespace(get_input_embeddings=lambda value=local: lambda _: value)
                item = SimpleNamespace(batch_index=1, decoder_token_start=3, feature_row_start=2)
                feature = torch.randn(3, 2, requires_grad=True)
                plan = SimpleNamespace(decoder_layout=layout,
                                       encode_and_route=lambda _, record=(item, feature): ([record], torch.zeros(())))
                output = Glm5NextModel._encoder_parallel_embeddings(backbone, ids, plan, None)
                expected = local.detach().clone()
                expected[1, -2:] = feature[1:]
                if not sp:
                    expected[1, 1] = feature[0]
                torch.testing.assert_close(output, expected)
                output.sum().backward()
                torch.testing.assert_close(feature.grad[0], torch.full((2,), float(not sp)))
                torch.testing.assert_close(feature.grad[1:], torch.ones(2, 2))

    def test_rank_one_embeddings_keep_local_length_and_routed_features(self):
        """A globally indexed image span can cross into an already local second shard."""
        mesh = SimpleNamespace(cp_size=2, tp_size=1, cp_rank=1, tp_rank=0, sequence_parallel=False)
        layout = DecoderSequenceLayout.build(mesh_context=mesh, cp_local_length=4)
        embedding = nn.Embedding(16, 2)
        backbone = SimpleNamespace(get_input_embeddings=lambda: embedding)
        patches = torch.tensor([[10.0, 20.0], [30.0, 40.0]], requires_grad=True)
        item = SimpleNamespace(batch_index=0, decoder_token_start=3, feature_row_start=0)
        plan = SimpleNamespace(decoder_layout=layout,
                               encode_and_route=lambda _: ([(item, patches)], torch.zeros(())))
        input_ids = torch.tensor([[11, 12, 13, 14]])
        output = Glm5NextModel._encoder_parallel_embeddings(backbone, input_ids, plan, None)
        expected = torch.cat((patches[1:].unsqueeze(0), embedding(input_ids[:, 1:])), dim=1)
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        torch.testing.assert_close(patches.grad, torch.tensor([[0.0, 0.0], [1.0, 1.0]]))

    def test_forward_injects_local_embeddings_and_hides_encoder_fields(self):
        """Pop both encoder fields, then hand HF CP-local embeddings and no token IDs."""
        mesh = SimpleNamespace(cp_size=2, tp_size=1, cp_rank=1, tp_rank=0, sequence_parallel=False)
        layout = DecoderSequenceLayout.build(mesh_context=mesh, cp_local_length=4)
        embedding = nn.Embedding(16, 2)
        backbone = SimpleNamespace(get_input_embeddings=lambda: embedding)
        backbone._encoder_parallel_embeddings = (  # pylint: disable=protected-access
            lambda ids, plan, inputs: Glm5NextModel._encoder_parallel_embeddings(backbone, ids, plan, inputs))
        patches = torch.tensor([[10.0, 20.0]])
        item = SimpleNamespace(batch_index=0, decoder_token_start=4, feature_row_start=0)
        plan = SimpleNamespace(decoder_layout=layout, active=True,
                               encode_and_route=lambda _: ([(item, patches)], torch.zeros(())))
        seen = {}
        # ``BoundArguments.args`` re-emits keyword inputs positionally, so recover names.
        hf_signature = signature(HFGlm5NextModel.forward)

        def recorder(instance, *args, **kwargs):
            seen.update(hf_signature.bind(instance, *args, **kwargs).arguments)
            return "hf-forward-result"

        with mock.patch.object(HFGlm5NextModel, "forward", recorder):
            result = Glm5NextModel.forward(
                backbone, input_ids=torch.tensor([[11, 12, 13, 14]]),
                encoder_parallel_plan=plan, encoder_parallel_inputs=object(),
            )
        self.assertEqual(result, "hf-forward-result")
        self.assertIsNone(seen["input_ids"])
        self.assertEqual(tuple(seen["inputs_embeds"].shape), (1, 4, 2))
        self.assertNotIn("encoder_parallel_plan", seen)
        self.assertNotIn("encoder_parallel_inputs", seen)
        torch.testing.assert_close(seen["inputs_embeds"][0, 0], patches[0])

    def test_forward_rejects_encoder_fields_without_active_plan(self):
        """An inactive plan must not accept encoder payloads it cannot use."""
        backbone = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "requires an active encoder plan"):
            Glm5NextModel.forward(backbone, input_ids=torch.tensor([[1]]),
                                  encoder_parallel_plan=None, encoder_parallel_inputs=object())

    def test_transport_records_rejected_video(self):
        """Report unsupported media through the transport's existing error synchronization."""
        bridge = bind_vision_tower(_facade(_vision_config()))
        transport = EncoderParallelBatchTransport(runtime=SimpleNamespace(bridge=bridge))
        batch = {"pixel_values_videos": torch.zeros(1), "image_token_starts": torch.tensor([0])}
        source = transport._prepare_source(batch)
        self.assertNotIn("image_token_starts", source)
        with self.assertRaisesRegex(ValueError, "pixel_values_videos"):
            transport._check_source_errors(source["_encoder_transport_metadata"][2], torch.device("cpu"))


class TestParseImagesNegatives(Glm5NextEncoderParallelBase):
    """T1.2: ten malformed batches, each wrong in exactly one field."""

    def _expect(self, batch, exc_type, keywords, label):
        bridge = bind_vision_tower(_facade(_vision_config()))
        with self.assertRaises(exc_type) as ctx:
            bridge.parse_images(batch)
        message = str(ctx.exception)
        for keyword in keywords:
            self.assertIn(keyword, message, f"{label}: {message!r}")

    def test_video_fields_rejected(self):
        """Explicit video fields are out of scope for v1."""
        batch = _make_batch(_vision_config(), [(1, 4, 4)])
        batch["pixel_values_videos"] = torch.zeros(1)
        self._expect(batch, ValueError, ("pixel_values_videos",), "videos")
        batch = _make_batch(_vision_config(), [(1, 4, 4)])
        batch["video_grid_thw"] = torch.zeros(1, 3)
        self._expect(batch, ValueError, ("video_grid_thw",), "video grid")

    def test_temporal_two_rejected(self):
        """t=2 grids cannot share the image token layout."""
        batch = _make_batch(_vision_config(), [[2, 4, 4]])
        self._expect(batch, ValueError, ("temporal_patches", "[2]"), "temporal")

    def test_row_count_mismatches(self):
        """Both directions of grid/pixel row disagreement."""
        config = _vision_config()
        batch = _make_batch(config, [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"][:15]
        self._expect(batch, ValueError, ("grid_rows", "pixel_rows"), "fewer pixel rows")
        batch = _make_batch(config, [(1, 2, 4), (1, 2, 4)])
        batch["pixel_values"] = batch["pixel_values"][:8]
        self._expect(batch, ValueError, ("grid_rows", "pixel_rows"), "rows for one image")

    def test_patch_width_mismatch(self):
        """Narrower packed width must report actual/expected."""
        batch = _make_batch(_vision_config(), [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"][:, :-1]
        self._expect(batch, ValueError, ("actual=", "expected="), "patch width")

    def test_merge_size_divisibility(self):
        """h/w must divide by m, not just t*h*w by m^2."""
        batch = _make_batch(_vision_config(), [(1, 4, 3)])
        self._expect(batch, ValueError,
                     ("item_id=0", "height=4", "width=3", "merge_size=2"), "merge grid")

    def test_starts_length_and_sign(self):
        """One non-negative global start per image."""
        config = _vision_config()
        batch = _make_batch(config, [(1, 4, 4), (1, 4, 4)])
        batch["image_token_starts"] = torch.tensor([0], dtype=torch.long)
        self._expect(batch, ValueError, ("starts=", "images="), "short starts")
        batch = _make_batch(config, [(1, 4, 4)])
        batch["image_token_starts"] = torch.tensor([-1], dtype=torch.long)
        self._expect(batch, ValueError, ("non-negative",), "negative start")

    def test_packed_rank(self):
        """pixel_values must stay a rank-2 packed patch matrix."""
        batch = _make_batch(_vision_config(), [(1, 4, 4)])
        batch["pixel_values"] = batch["pixel_values"].unsqueeze(-1).transpose(1, 2)
        self._expect(batch, ValueError, ("expected_rank=2",), "3d pixels")


class TestValidateTraining(Glm5NextEncoderParallelBase):
    """T1.3: training-mode gates reject unsupported execution modes."""

    BASE_OPTIONS = {"micro_batch_size": 1, "compile_enabled": False,
                    "validate_placement": False}

    def _expect_gate(self, **setup):
        """Build a runtime whose training mode must raise."""
        config = _vision_config()
        model = _install_replacement(_facade(config))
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

    def test_full_checkpoint_replay(self):
        """The model spec binds vision replay without changing decoder checkpoints."""
        model = _install_replacement(_facade(_vision_config()))
        blocks = model.model.visual.blocks
        blocks[0] = CheckpointWrapper(blocks[0])
        model.decoder = CheckpointWrapper(nn.Identity())
        MODEL_SPEC.activation_checkpointing(model)
        self.assertIs(blocks[0].checkpoint_kwargs["context_fn"], encoder_attention_checkpoint_contexts)
        self.assertIs(blocks[0].checkpoint_kwargs["early_stop"], False)
        self.assertEqual(model.decoder.checkpoint_kwargs, {})

    def test_gates(self):
        """Each forbidden option raises with its own contract message."""
        self._expect_gate(options={"micro_batch_size": 0}, exc=ValueError,
                          keywords=("micro_batch_size=0",))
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
        config = _vision_config()
        model = _install_replacement(_facade(config))
        model.model.visual.config._attn_implementation = "flash_attention_2"
        with self.assertRaises(NotImplementedError) as ctx:
            _single_card_runtime(model)
        self.assertIn("attn_implementation=flash_attention_2", str(ctx.exception))

    def test_nonzero_attention_dropout_rejected(self):
        """Segmented attention has no dropout, so a non-zero value must not pass."""
        config = _vision_config()
        model = _install_replacement(_facade(config))
        model.model.visual.config.attention_dropout = 0.1
        with self.assertRaises(NotImplementedError) as ctx:
            _single_card_runtime(model)
        self.assertIn("attention_dropout=0.1", str(ctx.exception))
        self.assertIn("config_path=vision_config.attention_dropout", str(ctx.exception))

    def test_zero_attention_dropout_accepted(self):
        """The audited default keeps working."""
        config = _vision_config()
        model = _install_replacement(_facade(config))
        model.model.visual.config.attention_dropout = 0.0
        _single_card_runtime(model)


class TestHeadDivisibility(Glm5NextEncoderParallelBase):
    """T1.4: Q/K/V heads must divide the encoder-CP degree."""

    def test_non_divisible_heads_rejected(self):
        """3 heads on cp=2 names every head and the matched modules."""
        config = _vision_config(num_heads=3, hidden_size=24)
        model = _install_replacement(_facade(config))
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


class TestReplacementCompleteness(Glm5NextEncoderParallelBase):
    """T1.5: the runtime refuses models whose attention was not replaced."""

    def test_missing_replacement(self):
        """An untouched tower cannot enter encoder parallel execution."""
        model = _facade(_vision_config())
        with self.assertRaises(RuntimeError) as ctx:
            _single_card_runtime(model)
        message = str(ctx.exception)
        self.assertIn("incomplete vision attention replacement", message)
        self.assertIn("missing=", message)

    def test_wrong_type_replacement(self):
        """A look-alike module under a faked FQN is still rejected."""
        model = _install_replacement(_facade(_vision_config()))
        model.model.visual.blocks[0].attn = nn.Linear(32, 32)
        with self.assertRaises(RuntimeError) as ctx:
            _single_card_runtime(model)
        self.assertIn("wrong_type=", str(ctx.exception))


def _npu_available() -> bool:
    """Return whether an NPU device is reachable from this process.

    ``torch_npu`` is an optional dependency; without it ``torch.npu`` does not
    exist, so a bare ``torch.npu.is_available()`` breaks CPU-only collection.
    """
    try:
        import torch_npu  # noqa: F401  pylint: disable=C0415,W0611
    except ImportError:
        return False
    return torch.npu.is_available()


@unittest.skipUnless(_npu_available(), "requires NPU")
class TestFusedAttentionSmoke(Glm5NextEncoderParallelBase):
    """T2.0: the NPU fused attention kernel runs and matches SDPA in kind."""

    def test_fused_attention_smoke(self):
        """Random BNSD q/k/v through the fused kernel vs SDPA (input BNSD,
        output BSND, so compare after transposing back)."""
        # Both imports are lazy so the CPU collection path never needs torch_npu.
        import torch_npu  # noqa: F401  # pylint: disable=import-outside-toplevel,unused-import

        from hyper_parallel.components.ops.impl._fusion_attention import (  # pylint: disable=C0415
            fusion_attention,
        )

        module = nn.Module()
        q = torch.randn(1, 4, 16, 8, device="npu", dtype=torch.float32)
        k, v = torch.randn_like(q), torch.randn_like(q)
        out, _ = fusion_attention(
            module, q, k, v, attention_mask=None,
            dropout=0.0, scaling=8 ** -0.5,
            is_causal=False, sparse_mode=0, pre_tokens=2147483647,
            next_tokens=2147483647,
        )
        reference = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=8 ** -0.5)
        diff = (out.float().transpose(1, 2) - reference.float()).abs()
        max_abs = diff.max().item()
        max_rel = ((diff / reference.float().abs().clamp_min(1e-12)).max().item())
        emit_line(f"[evidence] case=T2.0 rank=0 item=0 sequence_length=16 "
              f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
              f"rtol={_NUMPY_RTOL:g} atol={_NUMPY_ATOL:g} baseline=SDPA "
              f"kernel_path=npu_fusion_attention")
        emit_line(f"[kernel] case=T2.0 device={q.device} dtype={q.dtype} "
              f"impl=npu_fusion_attention")
        # A 0.0 diff must be explained: python-side SDPA on NPU dispatches to the
        # same fused kernel, so bit-close agreement is expected, not suspicious.
        # The negative control proves the comparator can still see a 1e-6 bump;
        # the pass thresholds (atol up to 1e-4) would let it through, so compare
        # against the perturbed reference with a strict comparator (rtol=0).
        perturbed = reference + 1e-6
        detected = False
        try:
            torch.testing.assert_close(out.float().transpose(1, 2), perturbed,
                                       rtol=0, atol=0)
        except AssertionError:
            detected = True
        emit_line(f"[negative-control] case=T2.0 perturb=1e-6 detected={detected}")
        assert detected, "comparator failed to detect a 1e-6 perturbation"
        self.assertEqual(out.shape, (1, 16, 4, 8))
        self.assertLess(max_abs, 1e-3, f"fused attention noise too large: {max_abs:.3e}")


@unittest.skipUnless(_npu_available(), "requires NPU")
class TestSingleCardNumerics(Glm5NextEncoderParallelBase):
    """T2.1/T2.2: single-card features equal the upstream pooler_output."""

    GRIDS = ([(1, 4, 4)], [(1, 4, 4), (1, 4, 4)], [(1, 4, 4), (1, 2, 4)])

    def _prepare(self, config):
        """Replaced tower loaded from a native twin, moved to NPU."""
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())
        torch.npu.set_device(0)
        native.to("npu")
        model.to("npu")
        return native, _single_card_runtime(model, device="npu")

    def test_feature_parity(self):
        """Encoder-CP=1 features match upstream per-image pooler_output."""
        config = _vision_config()
        native, runtime = self._prepare(config)
        for grids in self.GRIDS:
            with self.subTest(grids=grids):
                batch = _make_batch(config, grids, seed=1)
                batch = {name: value.to("npu") if torch.is_tensor(value) else value
                         for name, value in batch.items()}
                expected, _ = _reference_features(native, config, batch)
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

    def test_post_layernorm_diagnosis(self):
        """T2.3 (diagnostic): pre-merge rows locate patch_embed/RoPE/blocks
        vs downsample/merger row order when T2.1/T2.2 fail."""
        config = _vision_config()
        native, runtime = self._prepare(config)
        grids = [(1, 4, 4), (1, 2, 4)]
        batch = _make_batch(config, grids, seed=1)
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        with torch.no_grad():
            hidden = runtime.bridge.encode_local(batch, plan.local_segments)
            reference_hidden = native.model.visual.patch_embed(batch["pixel_values"])
            position_ids = get_vision_position_ids(batch["image_grid_thw"],
                                                   config.spatial_merge_size)
            cos, sin = native.model.visual.rotary_pos_emb(reference_hidden, position_ids)
            cu_seqlens, _ = get_vision_attention_seqlens(batch["image_grid_thw"], config)
            for block in native.model.visual.blocks:
                reference_hidden = block(reference_hidden, cu_seqlens=cu_seqlens,
                                        position_embeddings=(cos, sin))
            reference_hidden = native.model.visual.post_layernorm(reference_hidden)
        for segment in plan.local_segments:
            if segment.item is None:
                continue
            start = segment.packed_offset
            got = hidden[start:start + segment.item.sequence_length]
            reference = reference_hidden[segment.item.payload_start:
                                         segment.item.payload_stop]
            _assert_close(got, reference, rtol=_NUMPY_RTOL, atol=_NUMPY_ATOL,
                          label=f"post_layernorm item={segment.item.item_id}",
                          case="T2.3", item=segment.item.item_id,
                          sequence_length=batch["input_ids"].shape[-1],
                          baseline="upstream post_layernorm rows",
                          kernel_path="npu_fusion_attention")

    def test_routing_metadata(self):
        """T2.4: segment table, destinations and the zero anchor are exact."""
        config = _vision_config()
        grids = [(1, 4, 4), (1, 2, 4)]
        native, runtime = self._prepare(config)
        pixels = _make_batch(config, grids, seed=1)["pixel_values"].to("npu").requires_grad_()
        batch = _make_batch(config, grids, seed=1)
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
        emit_line(
            f"[evidence] case=T2.4 rank=0 item=route_metadata "
            f"sequence_length={batch['input_ids'].shape[-1]} "
            f"grids=[(1,4,4),(1,2,4)] destinations="
            f"{{{', '.join(f'{i}:{sorted(plan.destinations[i])}' for i in sorted(plan.destinations))}}} "
            f"anchor_is_zero=True span_checks=ok rtol={_NUMPY_RTOL:g} "
            f"atol={_NUMPY_ATOL:g} baseline=hand_computed kernel_path=npu_fusion_attention",
        )

    def test_backward_parity(self):
        """T2.5: pixel and visual-parameter gradients match native backward."""
        config = _vision_config()
        grids = [(1, 4, 4), (1, 2, 4)]
        native, runtime = self._prepare(config)
        batch = _make_batch(config, grids, seed=1)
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
        ref_features, _ = _reference_features(native, config, batch, with_grad=True)
        ref_loss = sum(feature.sum() for feature in ref_features)
        ref_loss.backward()

        _assert_close(candidate_pixel_grad, pixels.grad, rtol=_GRAD_RTOL,
                      atol=_GRAD_ATOL, label="pixel_values.grad", case="T2.5",
                      item="pixel_values", baseline="native backward",
                      kernel_path="autograd",
                      sequence_length=batch["input_ids"].shape[-1])
        for name, expected in candidate_param_grads.items():
            got = dict(native.model.visual.named_parameters())[name].grad
            _assert_close(expected, got, rtol=_GRAD_RTOL, atol=_GRAD_ATOL,
                          label=name, case="T2.5", item=name,
                          baseline="native backward", kernel_path="autograd",
                          sequence_length=batch["input_ids"].shape[-1])


class TestSingleCardEndToEnd(Glm5NextEncoderParallelBase):
    """T2.0b: the whole parse -> plan -> route path runs without a process group.

    Every other numerics case is gated on NPU because it targets the fused
    attention kernel. This case deliberately stays on CPU: a ``(1, 1, 1)`` mesh
    needs no backend, so the bridge, the planner and the projector dispatch are
    all exercised by plain CI instead of only by the multi-card ST.
    """

    GRIDS = ([(1, 4, 4)], [(1, 4, 4), (1, 4, 4)], [(1, 4, 4), (1, 2, 4)])

    def _prepare(self, config):
        """Replaced tower loaded from a native twin, both left on CPU."""
        torch.manual_seed(0)
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())
        return native, model, _single_card_runtime(model, device="cpu")

    def test_two_rows_match_native_at_identical_positions(self):
        """Real encoder routing keeps two images at the same position in separate rows."""
        config = _vision_config()
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())
        runtime = _single_card_runtime(model, micro_batch_size=2)
        batch = _make_batch(config, [(1, 4, 4), (1, 4, 4)], sequence_length=8)
        ids = torch.tensor([[1, 99, 99, 99, 99, 2, 3, 4]] * 2)
        batch.update(input_ids=ids, labels=ids.clone())
        del batch["image_token_starts"]
        batch["image_token_starts"] = derive_image_token_starts(batch, {"image_token_id": 99})
        expected, _ = _reference_features(native, config, batch)
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        embedding = nn.Embedding(100, expected[0].shape[-1])
        backbone = SimpleNamespace(get_input_embeddings=lambda: embedding)
        output = Glm5NextModel._encoder_parallel_embeddings(backbone, ids, plan, batch)
        torch.testing.assert_close(output[:, 1:5], torch.stack(expected), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(output[:, 5:], embedding(ids[:, 5:]))

    def test_encode_and_route_matches_native(self):
        """Routed features equal the upstream per-image pooler_output."""
        config = _vision_config()
        native, _, runtime = self._prepare(config)
        for grids in self.GRIDS:
            with self.subTest(grids=grids):
                batch = _make_batch(config, grids, seed=1)
                expected, _ = _reference_features(native, config, batch)
                plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
                self.assertTrue(plan.active)
                records, anchor = plan.encode_and_route(batch)
                by_id = {item.item_id: feature for item, feature in records}
                self.assertEqual(sorted(by_id), list(range(len(grids))))
                for item_id, reference in enumerate(expected):
                    self.assertEqual(by_id[item_id].shape, reference.shape)
                    _assert_close(by_id[item_id], reference, rtol=1e-5, atol=1e-6,
                                  label=f"item={item_id}", case="T2.0b", item=item_id,
                                  sequence_length=batch["input_ids"].shape[-1])
                self.assertIsNotNone(anchor)
                self.assertTrue(torch.isfinite(anchor).all())

    def test_backward_reaches_every_visual_parameter(self):
        """One routed backward leaves no visual parameter without a gradient."""
        config = _vision_config()
        _, model, runtime = self._prepare(config)
        batch = _make_batch(config, self.GRIDS[-1], seed=7)
        pixels = batch["pixel_values"].clone().requires_grad_()
        batch["pixel_values"] = pixels
        model.zero_grad(set_to_none=True)
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        (sum(feature.sum() for _, feature in records) + anchor.sum()).backward()
        missing = [name for name, param in model.model.visual.named_parameters()
                   if param.grad is None]
        self.assertEqual(missing, [], f"visual parameters without grad: {missing}")
        self.assertIsNotNone(pixels.grad)
        self.assertTrue(torch.isfinite(pixels.grad).all())


class TestProjectorExtensions(Glm5NextEncoderParallelBase):
    """T2.0c: FLOPs costing and sharded projection stay native-equivalent on CPU."""

    GRIDS = ([(1, 4, 4)], [(1, 4, 4), (1, 4, 4)], [(1, 4, 4), (1, 2, 6)])

    def _prepared(self, config):
        """Replaced tower loaded from a native twin, both left on CPU."""
        torch.manual_seed(0)
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())
        return native, model, bind_vision_tower(model)

    def test_estimate_work_cost_is_positive_and_scales(self):
        """Costs grow with patch count and split evenly across Encoder-CP."""
        config = _vision_config()
        _, _, bridge = self._prepared(config)
        items = bridge.parse_images(_make_batch(config, [(1, 4, 4), (1, 8, 4)], seed=3))
        short, long = items
        costs = bridge.estimate_work_cost(items, encoder_cp_size=1)
        self.assertEqual(set(costs), {short.item_id, long.item_id})
        for value in costs.values():
            self.assertGreater(value, 0.0)
            self.assertTrue(math.isfinite(value))
        self.assertGreater(costs[long.item_id], costs[short.item_id])
        halved = bridge.estimate_work_cost(items, encoder_cp_size=2)
        for item in items:
            self.assertAlmostEqual(halved[item.item_id], costs[item.item_id] / 2, places=6)

    def test_projector_indices_follow_packed_row_order(self):
        """Each merged row owns one contiguous block of raster patch rows."""
        config = _vision_config()
        _, _, bridge = self._prepared(config)
        item = bridge.parse_images(_make_batch(config, [(1, 4, 4)], seed=5))[0]
        area = config.spatial_merge_size ** 2
        self.assertEqual(bridge.projector_patch_count, area)
        self.assertEqual(bridge.projector_input_indices(item, 1, 3).tolist(),
                         list(range(area, 3 * area)))
        with self.assertRaises(ValueError):
            bridge.projector_input_indices(item, 0, item.output_rows + 1)

    def test_project_blocks_matches_native_connector(self):
        """Pre-grouped blocks run the same downsample and merger as ``project``."""
        config = _vision_config()
        _, _, bridge = self._prepared(config)
        item = bridge.parse_images(_make_batch(config, [(1, 4, 4)], seed=6))[0]
        area = bridge.projector_patch_count
        generator = torch.Generator().manual_seed(11)
        hidden = torch.randn(item.output_rows * area, config.hidden_size, generator=generator)
        expected = bridge.project(hidden, item)
        actual = bridge.project_blocks(hidden.view(item.output_rows, area, -1))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            bridge.project_blocks(hidden.view(item.output_rows, area, -1)[:, :area - 1])

    def test_feature_interval_clamps_outside_image_span(self):
        """Token intervals before/after the image map to empty feature ranges."""
        config = _vision_config()
        _, _, bridge = self._prepared(config)
        item = bridge.parse_images(_make_batch(config, [(1, 2, 4)], seed=7))[0]
        start = item.decoder_token_start
        rows = item.output_rows
        self.assertEqual(bridge.feature_interval(item, start - 5, start + 2), (0, 2))
        self.assertEqual(bridge.feature_interval(item, start + 1, start + rows), (1, rows))
        self.assertEqual(bridge.feature_interval(item, start + rows, start + rows + 9), (rows, rows))

    def test_sharded_projector_route_matches_native(self):
        """Sharded projection plus FLOPs costing reproduces per-image features."""
        config = _vision_config()
        native, model, _ = self._prepared(config)
        runtime = _single_card_runtime(model, balance_cost="encoder_flops",
                                       projector_mode="sharded_dispatch")
        for grids in self.GRIDS:
            with self.subTest(grids=grids):
                batch = _make_batch(config, grids, seed=2)
                expected, _ = _reference_features(native, config, batch)
                plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
                self.assertTrue(plan.active)
                self.assertIsNotNone(plan.projector_plan)
                records, anchor = plan.encode_and_route(batch)
                by_id = {item.item_id: feature for item, feature in records}
                for item_id, reference in enumerate(expected):
                    self.assertEqual(by_id[item_id].shape, reference.shape)
                    _assert_close(by_id[item_id], reference, rtol=1e-5, atol=1e-6,
                                  label=f"item={item_id}", case="T2.0c", item=item_id,
                                  sequence_length=batch["input_ids"].shape[-1],
                                  kernel_path="sharded_projector")
                self.assertTrue(torch.isfinite(anchor).all())

    def test_sharded_projector_backward_reaches_visual_parameters(self):
        """A sharded-projection backward still grads every visual parameter."""
        config = _vision_config()
        _, model, _ = self._prepared(config)
        runtime = _single_card_runtime(model, balance_cost="encoder_flops",
                                       projector_mode="sharded_dispatch")
        batch = _make_batch(config, self.GRIDS[-1], seed=9)
        pixels = batch["pixel_values"].clone().requires_grad_()
        batch["pixel_values"] = pixels
        model.zero_grad(set_to_none=True)
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        (sum(feature.sum() for _, feature in records) + anchor.sum()).backward()
        missing = [name for name, param in model.model.visual.named_parameters()
                   if param.grad is None]
        self.assertEqual(missing, [], f"visual parameters without grad: {missing}")
        self.assertTrue(torch.isfinite(pixels.grad).all())


@unittest.skipUnless(_npu_available(), "requires NPU")
class TestRecomputeComposition(Glm5NextEncoderParallelBase):
    """T4.1: recomputed vision blocks keep the encoder attention context."""

    def test_recompute_forward_backward(self):
        """Checkpointed blocks replay inside their own segment context."""
        config = _vision_config()
        native = _facade(config)
        model = _install_replacement(_facade(config))
        model.load_state_dict(native.state_dict())
        model.model.visual.blocks = nn.ModuleList(CheckpointWrapper(block) for block in model.model.visual.blocks)
        MODEL_SPEC.activation_checkpointing(model)
        # Un-checkpointed twin for gradient parity (same weights, same batch).
        plain = _install_replacement(_facade(config))
        plain.load_state_dict(native.state_dict())
        torch.npu.set_device(0)
        native.to("npu")
        model.to("npu")
        plain.to("npu")
        runtime = _single_card_runtime(model, device="npu")
        plain_runtime = _single_card_runtime(plain, device="npu")

        grids = [(1, 4, 4), (1, 2, 4)]
        batch = _make_batch(config, grids, seed=1)
        batch = {name: value.to("npu") if torch.is_tensor(value) else value
                 for name, value in batch.items()}
        plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
        records, anchor = plan.encode_and_route(batch)
        # The runtime audits exactly-once attention invocation inside the ViT
        # pass; reaching here means assert_exactly_once did not trigger.
        emit_line(f"[evidence] case=T4.1 rank=0 item=assert_exactly_once "
              f"sequence_length={batch['input_ids'].shape[-1]} "
              f"status=passed")

        expected, _ = _reference_features(native, config, batch)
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


class TestTrunkWrapperEquivalence(Glm5NextEncoderParallelBase):
    """The adapter class must reproduce the trunk fused wrapper exactly."""

    def test_forward_and_backward_match_trunk_wrapper(self):
        """Without an encoder context the adapter is the trunk wrapper.

        Both classes consume the same source module, so this checks the
        subclass constructor retains projections and adds no computation.
        """
        config = _vision_config()
        source = Glm5NextVisionAttention(config)
        native = source
        candidate = Glm5NextEncoderParallelAttention.from_source(
            source, module_fqn="model.visual.blocks.0.attn")

        rows = 8
        base = torch.randn(rows, 32)
        head_dim = source.head_dim
        position_embeddings = (torch.randn(rows, head_dim), torch.randn(rows, head_dim))
        cu_seqlens = torch.tensor([0, rows], dtype=torch.int32)

        native_input = base.clone().requires_grad_()
        candidate_input = base.clone().requires_grad_()
        reference = native(native_input, cu_seqlens, position_embeddings=position_embeddings)
        actual = candidate(candidate_input, cu_seqlens, position_embeddings=position_embeddings)

        self.assertTrue(torch.equal(actual, reference))
        actual.sum().backward()
        reference.sum().backward()
        self.assertTrue(torch.equal(candidate_input.grad, native_input.grad))


if __name__ == "__main__":
    unittest.main()
