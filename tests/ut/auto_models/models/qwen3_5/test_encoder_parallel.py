# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Regression coverage for Qwen's first Encoder Parallel batch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from transformers import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration,
)

from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.parallel import DataLoaderParallelContext, TPBatchBroadcaster
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.qwen3_5.components.encoder_parallel import (
    QwenEncoderAttention, QwenVisionBridge, get_encoder_parallel_spec, replace_vision_attention,
)
from hyper_parallel.models.qwen3_5.components.vision_parallel import select_local_image_features
from hyper_parallel.models.qwen3_5.data.batch import QwenVLMDataCollator, QwenVLMParallelBatch
from hyper_parallel.models.qwen3_5.modeling_qwen3_5 import Qwen35ForConditionalGeneration
from hyper_parallel.models.replacement import ModuleReplacementRequest
from tests.ut.auto_models.models.qwen3_5.test_qwen3_5_checkpoint_fidelity import eager_attention


def _tiny_model(*, moe: bool = False) -> Qwen35ForConditionalGeneration | Qwen3_5MoeForConditionalGeneration:
    """Build a test model without loading a checkpoint."""
    settings = {
        "image_token_id": 15,
        "video_token_id": 16,
        "text_config": {
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "layer_types": ["full_attention"], "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1], "partial_rotary_factor": 1.0},
        },
        "vision_config": {
            "depth": 1, "hidden_size": 16, "out_hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
            "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
            "num_position_embeddings": 16,
        },
    }
    if moe:
        settings["text_config"].update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                                       shared_expert_intermediate_size=16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        if moe:
            return Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeConfig.from_dict(settings))
        model = Qwen35ForConditionalGeneration(Qwen3_5Config.from_dict(settings))
        for module in model.modules():
            if isinstance(module, GroupedQueryAttentionModule):
                module.attention_interface = eager_attention
        return model


def _batch(with_images: bool) -> dict[str, torch.Tensor]:
    """Create a text batch or a batch with two differently shaped image grids."""
    ids = torch.tensor([[1, 15, 2, 15, 15, 3, 4] if with_images else [1, 2, 3, 4]])
    batch = {"input_ids": ids, "labels": ids.masked_fill(ids == 15, -100)}
    if with_images:
        batch["pixel_values"] = torch.linspace(-1, 1, 12 * 24).reshape(12, 24)
        batch["image_grid_thw"] = torch.tensor([[1, 2, 2], [1, 4, 2]])
        batch["mm_token_type_ids"] = ids.eq(15).long()
    return batch


class TestQwenEncoderTransport(TestCase):
    """Drive the ordinary Omni-to-Qwen forward on a CPU-only mesh."""

    def tearDown(self) -> None:
        """Remove temporary meshes built with the backend disabled."""
        _DEVICE_MESH_MAP.clear()

    def test_tp_cp_decoder_plan(self) -> None:
        """Verify GDN, GQA, embedding and output ownership with and without SP."""
        config = _tiny_model().config
        text = config.text_config
        text.num_hidden_layers = 2
        text.layer_types = ["linear_attention", "full_attention"]
        text.num_key_value_heads = text.num_attention_heads = 4
        text.linear_num_key_heads = text.linear_num_value_heads = 4
        text.linear_key_head_dim = text.linear_value_head_dim = 8
        mesh = init_device_mesh("cpu", (1, 2, 2), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0, 1, 2, 3), init_backend=False)
        for sp in (False, True):
            options = {"tp_size": 2, "cp_size": 2, "sequence_parallel": sp}
            model = Qwen35ForConditionalGeneration(config, context=options)
            plan = ShardingPlanner().plan(model, mesh, **options)
            prefix = "model.language_model."
            for path in ("embed_tokens", "layers.0.linear_attn", "layers.1.self_attn", "layers.0.mlp"):
                with self.subTest(sp=sp, path=path):
                    output = plan.modules[prefix + path].out_dst["output"]
                    self.assertEqual(output["tp"], Shard(1) if sp else Replicate())
                    self.assertEqual(output["cp"], Shard(1))
            self.assertEqual(plan.modules["lm_head"].out_dst["output"]["tp"], Replicate())
            self.assertEqual(plan.modules[prefix + "layers.0.linear_attn"].params["dt_bias"]["tp"], Shard(0))
            self.assertEqual(plan.modules[prefix + "layers.1.self_attn"].params["linear_qkv.weight"]["tp"], Shard(0))

    def test_sp_image_and_label_intervals(self) -> None:
        """Keep targets CP-local while embedding output owns only its SP interval."""
        bridge = QwenVisionBridge(_tiny_model(), install_forward=False)
        samples = []
        for start in (31, 1):
            ids = torch.ones(70, dtype=torch.long)
            ids[start:start + 2] = 15
            samples.append({
                "input_ids": ids,
                "labels": ids.clone(),
                "pixel_values": torch.zeros(8, 24),
                "image_grid_thw": torch.tensor([[1, 4, 2]]),
            })
        batch = QwenVLMDataCollator()(samples)
        items = bridge.parse_images(batch)
        self.assertEqual([(item.batch_index, item.decoder_token_start) for item in items], [(0, 31), (1, 1)])
        features = torch.arange(4.0, requires_grad=True)
        records = list(reversed(list(zip(items, features.reshape(2, 2, 1)))))
        outputs = []
        for tp_rank in range(2):
            mesh = SimpleNamespace(cp_size=2, tp_size=2, sequence_parallel=True)
            context = DataLoaderParallelContext(distributed_enabled=True, cp_world_size=2, tp_world_size=2,
                                                tp_rank=tp_rank, build_on_rank=lambda rank=tp_rank: rank == 0)
            runtime = QwenVLMParallelBatch(mesh_context=mesh, device="cpu", dataloader_context=context)
            runtime.tp_broadcaster = Mock()
            runtime.tp_broadcaster.broadcast.return_value = runtime._pad(batch)
            inputs, loss = runtime(iter([batch]) if tp_rank == 0 else None)
            self.assertEqual(runtime.tp_broadcaster.broadcast.call_args.args[0] is None, tp_rank == 1)
            torch.testing.assert_close(loss["shift_labels"], batch["labels"][:, 1:65])
            hidden = torch.zeros(2, 32, 1)
            outputs.append(select_local_image_features(records, inputs["vlm_cp_inputs"], hidden,
                                                       inputs["input_ids"], 15))
        result = torch.cat(outputs, dim=1)
        torch.testing.assert_close(result[batch["input_ids"][:, :64] == 15].flatten(), features)
        result.sum().backward()
        torch.testing.assert_close(features.grad, torch.ones_like(features))

    def test_invalid_decoder_batch_reaches_transport_validation(self) -> None:
        """Reject misaligned labels through the same collective guard as bad images."""
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        runtime = SimpleNamespace(bridge=QwenVisionBridge(_tiny_model(), install_forward=False))
        context = DataLoaderParallelContext(distributed_enabled=True, cp_world_size=2, build_on_rank=lambda: True)
        loader = QwenVLMParallelBatch(mesh_context=mesh, device="cpu", dataloader_context=context)
        loader.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        batch = _batch(False)
        batch["labels"] = batch["labels"][:, :-1]
        with self.assertRaisesRegex(ValueError, "invalid encoder CPU input: .*aligned labels"):
            loader(iter([batch]))

    def test_image_cannot_cross_samples(self) -> None:
        """An image spanning two conversations is invalid even if its total token count matches."""
        bridge = QwenVisionBridge(_tiny_model(), install_forward=False)
        with self.assertRaisesRegex(ValueError, "within one conversation"):
            bridge.parse_images({
                "input_ids": torch.tensor([[1, 15], [15, 1]]),
                "pixel_values": torch.zeros(8, 24),
                "image_grid_thw": torch.tensor([[1, 4, 2]]),
            })

    def test_visual_fsdp_boundaries(self) -> None:
        """Feature: Patch embedding and merger share the root mixed-precision scope.
        Description: Inspect the declared FSDP plan for the native and HF backbones.
        Expectation: Only transformer blocks become visual children.
        """
        native = _tiny_model()
        for model in (native, Qwen3_5ForConditionalGeneration(native.config)):
            with self.subTest(model=type(model).__name__):
                # Exercise the planner before wrapping, without a process group.
                discover = FSDP2Manager._find_adapter_declared_wrap_modules  # pylint: disable=protected-access
                visual_units = {unit.fqn for unit in discover(model) if unit.fqn.startswith("model.visual.")}
                expected = {f"model.visual.blocks.{i}" for i in range(len(model.model.visual.blocks))}
                self.assertEqual(visual_units, expected)

    def test_first_batches_match_native_qwen(self) -> None:
        """Feature: Qwen CPU encoder payload transport.
        Description: Compare text-only and differently sized image batches to native Qwen.
        Expectation: Text skips vision work and image logits, loss and gradients preserve token order.
        """
        self._check_batches(_tiny_model())

    def test_moe_batches_match_native_qwen(self) -> None:
        """Exercise the MoE decoder with both inactive and active vision transport."""
        self._check_batches(_tiny_model(moe=True))

    def test_moe_cp_layout_and_unsupported_video(self) -> None:
        """Keep CP-local lengths and report unsupported videos before collective planning."""
        runtime = self._runtime(_tiny_model(moe=True))
        runtime.mesh_context.cp_size = 2
        runtime.mesh_context.cp_rank = 1
        batch = _batch(False)
        _, layout = runtime.preflight_batch(batch)
        self.assertEqual((layout.global_start, layout.global_stop), (4, 8))
        transport = EncoderParallelBatchTransport(runtime=runtime)
        broadcaster = TPBatchBroadcaster(DataLoaderParallelContext(), "cpu")
        batch["video_grid_thw"] = torch.tensor([[2, 2, 2]])
        with patch.object(runtime, "finalize_plan") as plan:
            with self.assertRaisesRegex(ValueError, "invalid encoder CPU input: .*not videos"):
                transport(batch, broadcaster)
            plan.assert_not_called()

    def _runtime(self, model: torch.nn.Module) -> EncoderParallelRuntime:
        """Bind the model's vision attention without initializing process groups."""
        fqn = "model.visual.blocks.0.attn"
        request = ModuleReplacementRequest(
            match=("model.visual.blocks.*.attn",), target=replace_vision_attention,
        )
        model, _ = prepare_model_components(model, {"module_replacement_requests": (request,)})
        self.assertIsInstance(model.get_submodule(fqn), QwenEncoderAttention)
        mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0,), init_backend=False)
        context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                                  pp_size=1, sequence_parallel=False, loss_parallel=False)
        return EncoderParallelRuntime(
            config=EncoderParallelConfig(enabled=True), mesh_context=context, model=model,
            spec=get_encoder_parallel_spec(), execution_options={"micro_batch_size": 2},
        )

    def _check_batches(self, model: torch.nn.Module) -> None:
        """Compare native and transported outputs and patch projection gradients."""
        runtime = self._runtime(model)
        get_batch = OmniParallelBatch(mesh_context=runtime.mesh_context, device="cpu",
                                      dataloader_context=DataLoaderParallelContext())
        get_batch.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        visual = model.model.visual
        probes = {
            "patch": visual.patch_embed.proj.weight,
            "attention": visual.blocks[0].attn.qkv.weight,
            "merger": visual.merger.linear_fc2.weight,
        }
        for with_images, count in ((False, 1), (True, 1), (True, 2)):
            with self.subTest(with_images=with_images, count=count):
                model.zero_grad(set_to_none=True)
                batch = _batch(with_images)
                if count == 2:
                    batch = QwenVLMDataCollator()([batch, _batch(False)])
                    self.assertEqual(batch["labels"][1, 4:].tolist(), [-100] * 3)
                model_inputs, _ = get_batch(iter([batch]))
                self.assertNotIn("pixel_values", model_inputs)
                self.assertEqual(model_inputs["encoder_parallel_plan"].active, with_images)

                reference = model(**batch, use_cache=False)
                actual = model(**model_inputs, use_cache=False)
                torch.testing.assert_close(actual.logits, reference.logits)
                torch.testing.assert_close(actual.loss, reference.loss)
                if with_images:
                    reference.loss.backward()
                    expected = {}
                    for name, parameter in probes.items():
                        self.assertIsNotNone(parameter.grad, name)
                        expected[name] = parameter.grad.clone()
                    model.zero_grad(set_to_none=True)
                    actual.loss.backward()
                    for name, parameter in probes.items():
                        self.assertIsNotNone(parameter.grad, name)
                        torch.testing.assert_close(parameter.grad, expected[name], msg=name)
                else:
                    self.assertNotIn("encoder_parallel_inputs", model_inputs)
