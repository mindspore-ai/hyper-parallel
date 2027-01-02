# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Exercise the model's stage boundaries with real FSDP wrappers on a mocked CPU mesh."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache
from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.models.stage_roots import _root_layouts, wrap_stage_roots
from tests.ut.lego.test_multimodal import _deepseek


def _bind(model):
    def encode(batches, _inputs):
        return [{"features": model.mm_projector(model.core.visual.blocks[0](batch["pixels"]))}
                for batch in batches]

    visual = LegoStage("vision", encode, module_paths=("core.visual", "mm_projector"))
    audio = LegoStage("audio", lambda *_: [], module_paths=("core.audio_encoder",))
    return LegoAdapter((visual, audio), lambda _, features: features["vision"])


def _model():
    model = nn.Module()
    model.core = nn.Module()
    model.core.visual = nn.Module()
    model.core.visual.blocks = nn.ModuleList([nn.Linear(4, 4)])
    model.mm_projector = nn.Linear(4, 4)
    model.core.audio_encoder = nn.Module()
    model.core.audio_encoder.conv = nn.Conv1d(4, 4, 1)
    model.core.audio_encoder.layers = nn.ModuleList([nn.Linear(4, 4)])
    model.core.text = nn.Sequential(nn.Linear(4, 4))
    model.core.norm = nn.LayerNorm(4)
    model._hp_model_adapter_spec = ModelAdapterSpec(
        architecture="Sensor", model_type="sensor", lego=_bind, fsdp_plan=transformer_fsdp_plan,
    )
    return model


class TestStageRoots(unittest.TestCase):
    """Cover the actual child plan, global flags and ownership validation."""

    def setUp(self):
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        self.model = _model()

    def _wrap(self, config):
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
            manager = FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh))
            return wrap_stage_roots(self.model, manager)

    def test_disjoint_views_keep_original_parameters_and_paths(self):
        """Root sharing must not register a second copy of any checkpoint entry."""
        original = set(self.model.state_dict())
        self.assertTrue(self._wrap(FSDP2Config()))
        self.assertEqual(set(self.model.state_dict()), original)
        self.assertNotIsInstance(self.model, HSDPModule)
        runtime = LegoRuntime.from_model(self.model, LegoConfig("grouped_encoder"))
        vision, audio = (stage.forward for stage in runtime.adapter.stages)
        decoder = runtime.adapter.decoder_forward
        self.assertEqual(self.model._hp_fsdp_roots, (decoder, vision, audio))
        self.assertIs(vision.core.visual, self.model.core.visual)
        self.assertIs(vision.mm_projector, self.model.mm_projector)
        self.assertIs(decoder.core.text, self.model.core.text)
        self.assertIs(audio.core.audio_encoder, self.model.core.audio_encoder)
        parameters = [param for root in self.model._hp_fsdp_roots for param in root.parameters()]
        self.assertCountEqual([id(param) for param in parameters], [id(param) for param in self.model.parameters()])
        for unit in (audio, audio.core.audio_encoder.layers[0], vision.core.visual.blocks[0]):
            self.assertTrue(unit.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        for unit in (vision, decoder, vision.mm_projector):
            self.assertFalse(unit.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)

    def test_deepseek_image_markers_belong_to_decoder(self):
        """The original backbone and the decoder must see the same live marker shards."""
        self.model, _ = _deepseek()
        self.model._hp_model_adapter_spec = get_model_adapter("deepseek_v41")
        original_keys = set(self.model.state_dict())
        self.model.model.image_newline.requires_grad_(False)
        self.assertTrue(self._wrap(FSDP2Config(comm_fusion_modules=["fqn:model.aligner"])))
        decoder, vision = self.model._hp_fsdp_roots
        self.assertEqual(set(self.model.state_dict()), original_keys)
        self.assertIs(vision.model.vision, self.model.model.vision)
        self.assertIs(vision.model.aligner, self.model.model.aligner)
        self.assertTrue(vision.model.aligner.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertFalse(decoder.model.image_newline.requires_grad)
        decoder_params = dict(decoder.named_parameters())
        vision_params = dict(vision.named_parameters())
        self.assertTrue(decoder_params.keys().isdisjoint(vision_params))
        for name in ("model.image_start", "model.image_end", "model.image_newline"):
            self.assertIs(decoder_params[name], self.model.get_parameter(name))
            self.assertNotIn(name, vision_params)
        self.assertEqual(decoder_params | vision_params, dict(self.model.named_parameters()))

    def test_partial_or_tied_marker_ownership_keeps_whole_model(self):
        """A declaration must cover every direct parameter and cannot cross stages."""
        for tied in (False, True):
            with self.subTest(tied=tied):
                self.model = _model()
                core = self.model.core
                core.marker = core.visual.blocks[0].bias if tied else nn.Parameter(torch.ones(4))
                if not tied:
                    core.extra = nn.Parameter(torch.ones(4))
                self.model._hp_model_adapter_spec = replace(
                    self.model._hp_model_adapter_spec, lego_decoder_params=("core.marker",),
                )
                self.assertFalse(self._wrap(FSDP2Config()))
                self.assertFalse(any(isinstance(module, HSDPModule) for module in self.model.modules()))

    def test_class_overrides_and_selectors_are_local(self):
        """Keep class-based wrapping and per-unit fusion without cross-root prefetch."""
        config = FSDP2Config(wrapper_class=["Linear", "LayerNorm"], comm_fusion_modules=["fqn:core.text.0"])
        self.assertTrue(self._wrap(config))
        decoder, vision, audio = self.model._hp_fsdp_roots
        self.assertTrue(decoder.core.text[0].hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertFalse(decoder.core.norm.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertTrue(audio.core.audio_encoder.layers[0].hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertIsInstance(vision.mm_projector, HSDPModule)
        self.assertFalse(vision.mm_projector.hsdp_scheduler.forward_prefetch_cells)
        self.assertEqual(config.wrapper_class, ["Linear", "LayerNorm"])
        self.assertFalse(config.comm_fusion)

    def test_class_selector_only_applies_to_wrapped_units(self):
        """The decoder also has a Linear, but its parameters belong to the decoder root."""
        self.assertTrue(self._wrap(FSDP2Config(comm_fusion_modules=["Linear"])))
        decoder, vision, _ = self.model._hp_fsdp_roots
        self.assertFalse(decoder.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertTrue(vision.mm_projector.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)

    def test_frozen_embedding_has_no_backward_prefetch(self):
        """The decoder may backpropagate to audio without visiting frozen word embeddings."""
        self.model.core.embed_tokens = nn.Embedding(8, 4).requires_grad_(False)
        self.model._hp_model_adapter_spec = replace(
            self.model._hp_model_adapter_spec,
            fsdp_plan=lambda _: [
                FSDPUnitSpec("core.embed_tokens", "embedding"),
                FSDPUnitSpec("core.text.0", "attention"),
                FSDPUnitSpec("core.norm", "norm"),
            ],
        )
        self.assertTrue(self._wrap(FSDP2Config()))
        core = self.model.core
        self.assertFalse(core.text[0].hsdp_scheduler.backward_prefetch_cells)
        self.assertIn(core.text[0], core.embed_tokens.hsdp_scheduler.forward_prefetch_cells)
        self.assertIn(core.text[0], core.norm.hsdp_scheduler.backward_prefetch_cells)

    def test_frozen_tp_tower_gets_the_same_replicated_layout_as_a_whole_model(self):
        """Fill a frozen tree's empty layout without guessing layouts for trainable parameters."""
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("tp",), _init_backend=False)
            manager = FSDP2Manager(FSDP2Config(), MeshContext(device_mesh=mesh, tp_size=2))
            tower = self.model.core.audio_encoder
            self.assertEqual(_root_layouts(tower, {}, manager), {})
            tower.requires_grad_(False)
            layouts = _root_layouts(tower, {}, manager)
            self.assertEqual(set(layouts), set(dict(tower.named_parameters())))
            for placements, source_mesh in layouts.values():
                self.assertIs(source_mesh, mesh)
                self.assertEqual(len(placements), 1)
                self.assertTrue(placements[0].is_replicate())
            explicit = {"conv.weight": layouts["conv.weight"]}
            self.assertEqual(_root_layouts(tower, explicit, manager), explicit)
            self.assertIsNone(_root_layouts(tower, None, manager))

    def test_incomplete_or_shared_ownership_keeps_whole_model(self):
        """Undeclared stages and tied aliases must not install partial trees."""
        for reason in ("empty", "alias", "parent"):
            with self.subTest(reason=reason):
                self.model = _model()
                if reason == "empty":
                    self._set_visual_paths(())
                elif reason == "alias":
                    self.model.core.text[0].weight = self.model.core.visual.blocks[0].weight
                else:
                    self.model.core.scale = nn.Parameter(torch.ones(1))
                self.assertFalse(self._wrap(FSDP2Config()))
                self.assertFalse(any(isinstance(module, HSDPModule) for module in self.model.modules()))

    def _set_visual_paths(self, paths):
        adapter = _bind(self.model)
        visual, audio = adapter.stages
        adapter = replace(adapter, stages=(replace(visual, module_paths=paths), audio))
        self.model._hp_model_adapter_spec = replace(self.model._hp_model_adapter_spec, lego=lambda _: adapter)

    def test_invalid_ownership_or_selector_fails_before_wrapping(self):
        """Catch unknown paths and overlaps before mutating model parameters."""
        for paths in (("",), ("missing",), ("core",), ("core.audio_encoder",)):
            with self.subTest(paths=paths):
                self._set_visual_paths(paths)
                with self.assertRaises(ValueError):
                    self._wrap(FSDP2Config())
        self.model = _model()
        with self.assertRaisesRegex(ValueError, "missing"):
            self._wrap(FSDP2Config(comm_fusion_modules=["fqn:missing"]))
        self.assertFalse(any(isinstance(module, HSDPModule) for module in self.model.modules()))
