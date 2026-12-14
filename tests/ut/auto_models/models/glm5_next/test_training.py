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
"""GLM training semantics for packed KDA, KPool distillation and label alignment."""

import unittest
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
import yaml

hf = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")


# GLM is optional on releases of Transformers that precede the native model.
# pylint: disable=wrong-import-position
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig, Glm5NextTextConfig

from examples.training_demo.glm5_next.data import Glm5NextBatch, Glm5NextRuntimeInputs
from hyper_parallel.components.checkpoint.weight_conversion import get_model_conversion_mapping
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.components.ops import moe_token_unpermute, ops
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import LogicalDeviceMesh, MeshContext
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.glm5_next.components.linear_attention import Glm5NextCPKDA, Glm5NextPackedKDA
from hyper_parallel.models.glm5_next.modeling_glm5_next import (
    MODEL_SPEC,
    Glm5NextForConditionalGeneration,
    Glm5NextTextDecoderLayer,
    Glm5NextTextMoE,
    GlmMhc,
    GlmVisionAttention,
    GlmVisionPatchEmbed,
    load_config,
)
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.trainer.config.resolver import import_target
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from tests.common.grouped_experts_family import cpu_grouped_matmul, cpu_token_permute

_CONFIG = Path(__file__).resolve().parents[5] / "examples/training_demo/glm5_next/config_a5.json"


class TestGlmTraining(unittest.TestCase):
    """Compare native component and boundary behavior without requiring an NPU."""

    def setUp(self) -> None:
        """Use the released crop and portable operator backends."""
        self.config = load_config(str(_CONFIG))
        for name, implementation in (("grouped_matmul", cpu_grouped_matmul), ("moe_token_permute", cpu_token_permute)):
            mock = patch("hyper_parallel.components.modules.moe.grouped_experts.grouped_experts." + name,
                         implementation)
            mock.start()
            self.addCleanup(mock.stop)
        self.old_backends = ops.get_backends()
        ops.set_backends({
            "attention": "native", "block_sparse_attention": "native", "kda": "native",
            "pooled_indexer": "native", "pooled_indexer_kl": "native", "moe_token_unpermute": "native",
        })
        self.addCleanup(ops.set_backends, self.old_backends)
        self.generator = torch.Generator().manual_seed(713)

    def _small_config(self, *, vocab_size: int) -> Glm5NextConfig:
        config = self.config
        config.vision_config.depth = 1
        text = cast(Glm5NextTextConfig, config.get_text_config())
        text.num_hidden_layers = 4
        text.layer_types = text.layer_types[:4]
        text.indexer_types = text.indexer_types[:4]
        text.mlp_layer_types = text.mlp_layer_types[:4]
        text.n_routed_experts = text.num_experts_per_tok
        text.vocab_size = vocab_size
        text.pad_token_id = 0
        return config

    def test_crop_structure_and_checkpoint_names(self) -> None:
        """Verify glm checkpoint layout.

        Feature: GLM checkpoint layout.
        Description: Compare the training crop and source model on meta.
        Expectation: The training crop preserves all source keys and adds the expected MTP keys.
        """
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(self.config)
            upstream = hf.Glm5NextForConditionalGeneration(self.config)
        layers = model.model.language_model.layers
        self.assertEqual(len(layers), 46)
        self.assertEqual(len(model.model.visual.blocks), 24)
        # pylint: disable=unidiomatic-typecheck
        self.assertEqual(sum(type(layer.self_attn) is Glm5NextPackedKDA for layer in layers), 34)
        self.assertEqual(sum(isinstance(layer.self_attn, KPoolSparseAttentionModule) for layer in layers), 12)
        # pylint: enable=unidiomatic-typecheck
        self.assertEqual(sum(isinstance(layer.mlp, Glm5NextTextMoE) for layer in layers), 43)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 371_822_658)
        self.assertIsNot(model.lm_head.weight, model.get_input_embeddings().weight)
        self.assertIs(type(layers[0]), Glm5NextTextDecoderLayer)
        state = model.state_dict()
        upstream_state = upstream.state_dict()
        self.assertTrue(all(state[name].shape == value.shape for name, value in upstream_state.items()))
        extra_keys = state.keys() - upstream_state
        self.assertTrue(all(name.startswith("model.language_model.layers.45.") for name in extra_keys))
        self.assertIn("model.language_model.layers.45.shared_head.norm.weight", state)
        self.assertNotIn("model.visual.rotary_pos_emb.inv_freq", state)
        mapped_targets = {name for rule in get_model_conversion_mapping(model, add_legacy=False)
                          for name in rule.target_patterns}
        self.assertIn("self_attn.conv1d.weight", mapped_targets)
        self.assertIn("mlp.experts.gate_up_proj", mapped_targets)

    def test_fsdp_wraps_each_declared_block_once(self) -> None:
        """Select the GLM vision, text and MTP units without duplicate wrappers.

        Feature: FSDP child-module selection.
        Description: Resolve adapter declarations together with the automatic planner.
        Expectation: Only the exact declared units appear, each exactly once.
        """
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(self.config)
        manager = FSDP2Manager(FSDP2Config(), MeshContext())
        units = manager._find_wrap_modules(model)  # pylint: disable=protected-access
        expected = {f"model.visual.blocks.{index}" for index in range(24)}
        expected.update(f"model.language_model.layers.{index}" for index in range(46))
        self.assertEqual(len(units), len(expected))
        self.assertEqual({unit.fqn for unit in units}, expected)
        self.assertEqual(len({id(unit.module) for unit in units}), len(units))

    def test_cp_attention_variants_preserve_checkpoint_layout(self) -> None:
        """Verify cp attention replacement.

        Feature: CP attention replacement.
        Description: Directly construct CP attention modules using a simulated mesh.
        Expectation: Local and CP models expose identical checkpoint names.
        """
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(self.config)
        original_keys = model.state_dict().keys()
        mesh = SimpleNamespace(cp_size=2, cp_mesh=LogicalDeviceMesh(("cp",), (2,)),
                               tp_size=1, ep_size=1, pp_size=1)
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(self.config, context={"mesh": mesh, "cp_size": 2})

        layers = model.model.language_model.layers
        self.assertIsInstance(layers[0].self_attn, Glm5NextCPKDA)
        self.assertIsInstance(layers[3].self_attn, CPKPoolSparseAttentionModule)
        self.assertIsInstance(layers[-1].self_attn, CPKPoolSparseAttentionModule)
        self.assertEqual(model.state_dict().keys(), original_keys)

    def test_native_logits_and_single_device_mtp_backward(self) -> None:
        """Verify single-device mtp.

        Feature: Single-device MTP.
        Description: Load common weights into both models and backpropagate standard labels.
        Expectation: Logits match the source model and MTP receives finite nonzero gradients.
        """
        config = self._small_config(vocab_size=32)
        model = Glm5NextForConditionalGeneration(config).float()
        reference = hf.Glm5NextForConditionalGeneration(config).float()
        reference.load_state_dict({key: model.state_dict()[key] for key in reference.state_dict()})
        tokens = torch.arange(2, 24).reshape(2, 11)
        with patch.object(hf, "chunk_kimi_delta_attention", unwrap(hf.recurrent_kimi_delta_attention)):
            expected = reference(tokens, use_cache=False).logits
            actual = model(tokens, labels=tokens, use_cache=False)
            packed = tokens.reshape(1, -1)
            losses = model(packed, labels=packed, packed_doc_bounds=torch.tensor([0, 11, 22]), use_cache=False).loss
        torch.testing.assert_close(sum(losses.values()), actual.loss)
        torch.testing.assert_close(actual.logits, expected)
        actual.loss.backward()
        mtp_grad = model.model.language_model.layers[-1].eh_proj.weight.grad
        self.assertTrue(mtp_grad.isfinite().all() and mtp_grad.norm() > 0)

    def test_align_two_targets_before_cp_slicing(self) -> None:
        """Verify packed labels.

        Feature: Packed labels.
        Description: Split a padded two-document row across two CP ranks.
        Expectation: LM and MTP targets are aligned before the split and respect document ends.
        """
        labels = torch.tensor([[-100, 1, 2, 3, 4, -100, 6, 7]])
        valid = torch.tensor([[False, True, True, True, True, True, True, True]])
        bounds = torch.tensor([0, 6, 8], dtype=torch.int32)
        media = torch.arange(8).reshape(2, 4)
        batch = {
            "input_ids": labels.clamp_min(0), "labels": labels, "attention_mask": valid,
            "cu_seq_lens": bounds, "pixel_values": media,
        }
        expected_shift = torch.tensor([[-100, 2, 3, 4, -100, -100, 7, -100]])
        expected_mtp = torch.tensor([[-100, 3, 4, -100, -100, -100, -100, -100]])
        for rank in (0, 1):
            with self.subTest(rank=rank):
                runtime = Glm5NextBatch(
                    mesh_context=SimpleNamespace(sequence_parallel=False),
                    device=torch.device("cpu"),
                    dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
                    runtime_input_adapter=Glm5NextRuntimeInputs(),
                )
                model_inputs, loss_inputs = runtime(None, external_batch=batch)
                shard = slice(rank * 4, (rank + 1) * 4)
                torch.testing.assert_close(model_inputs["shift_labels"], expected_shift[:, shard])
                torch.testing.assert_close(model_inputs["mtp_labels"], expected_mtp[:, shard])
                torch.testing.assert_close(model_inputs["loss_normalizer"], torch.tensor([4, 2]))
                torch.testing.assert_close(model_inputs["packed_doc_bounds"], bounds)
                torch.testing.assert_close(model_inputs["pixel_values"], media)
                count = valid[:, shard].sum()
                torch.testing.assert_close(count_loss_token(loss_inputs)["foundation_tokens"], count)

    def test_packed_mixed_decoder_trains_both_indexers(self) -> None:
        """Run mixed packed training with the KPool family and MTP.

        Feature: Packed KDA, NoPE and MTP.
        Description: Enable auxiliary KL on the recipe-selected NoPE modules.
        Expectation: Both indexers and the MTP projection receive finite nonzero gradients.
        """
        config = self._small_config(vocab_size=64)
        config.text_config.index_topk = 8
        model = Glm5NextForConditionalGeneration(config).float()
        ids = torch.arange(2, 35).unsqueeze(0)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 7] = False
        with aux_loss_scale_context():
            output = model(input_ids=ids, labels=ids, attention_mask=mask,
                           mm_token_type_ids=torch.zeros_like(ids),
                           packed_doc_bounds=torch.tensor([0, 20, 33]), use_cache=False)
            loss = sum(output.loss.values())
            bind_aux_loss_scale(loss)
            loss.backward()
        layers = model.model.language_model.layers
        for layer in (layers[3], layers[-1]):
            self.assertGreater(layer.self_attn.indexer_loss.item(), 0)
            grad = layer.self_attn.indexer.wq_b.weight.grad
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
        mtp_grad = layers[-1].eh_proj.weight.grad
        self.assertTrue(mtp_grad.isfinite().all() and mtp_grad.norm() > 0)

    def test_packed_kda_resets_at_document_boundary(self) -> None:
        """Verify packed kda resets.

        Feature: Packed KDA resets.
        Description: Compare packed KDA with independent forwards for each document.
        Expectation: Outputs and input gradients agree across the two forms.
        """
        config = self.config.text_config
        candidate = Glm5NextPackedKDA(config, 0)
        with torch.no_grad():
            for parameter in candidate.parameters():
                parameter.normal_(std=0.05, generator=self.generator)
        reference = hf.Glm5NextTextLinearAttention(config, 0)
        reference.load_state_dict(candidate.state_dict())
        x = torch.randn(1, 17, getattr(config, "hidden_size"), generator=self.generator, requires_grad=True)
        with patch.object(hf, "chunk_kimi_delta_attention", unwrap(hf.recurrent_kimi_delta_attention)):
            expected = torch.cat((reference(x[:, :9]), reference(x[:, 9:])), dim=1)
        dy = torch.randn(expected.shape, generator=self.generator)
        expected_gradient, = torch.autograd.grad(expected, x, dy)
        for offsets in ((0, 9, 17), torch.tensor([0, 9, 17], dtype=torch.int32)):
            with self.subTest(offsets=offsets):
                actual = candidate(x, cu_seq_lens=offsets)
                torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
                actual_gradient, = torch.autograd.grad(actual, x, dy)
                torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-4, atol=3e-5)
        with self.assertRaisesRegex(ValueError, "span the full packed token row"):
            candidate(x, cu_seq_lens=(0, 9, 18))

    def test_vision_patch_embedding_preserves_projection_gradients(self) -> None:
        """Compare the recipe's linear patch projection against the Transformers convolution.

        Feature: Visual patch projection.
        Description: Compare direct linear projection with HF Conv3d.
        Expectation: Outputs and input/parameter gradients agree.
        """
        reference = hf.Glm5NextVisionPatchEmbed(self.config.vision_config)
        candidate = GlmVisionPatchEmbed(self.config.vision_config)
        candidate.load_state_dict(reference.state_dict())
        weight = reference.proj.weight
        self.assertEqual(candidate.state_dict().keys(), reference.state_dict().keys())

        patches = torch.randn(3, weight[0].numel(), generator=self.generator)
        reference_input = patches.clone().requires_grad_()
        candidate_input = patches.clone().requires_grad_()
        expected = reference(reference_input)
        actual = candidate(candidate_input)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

        grad_output = torch.randn(expected.shape, generator=self.generator)
        for got, want in zip(
            torch.autograd.grad(actual, (candidate_input, *candidate.parameters()), grad_outputs=grad_output),
            torch.autograd.grad(expected, (reference_input, *reference.parameters()), grad_outputs=grad_output),
        ):
            torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)

    def test_expert_token_restore_preserves_slot_order_and_gradients(self) -> None:
        """Restore NPU-style inverse indices with finite output and router gradients.

        Feature: Expert token restoration.
        Description: Evaluate native weighted restoration with inverse slot indices.
        Expectation: Slot order and route-weight gradients match explicit indexing.
        """
        module = GroupedExpertsModule(config=GroupedExpertsConfig(
            num_experts=2, hidden_size=3, intermediate_size=4, num_layers=1,
            routing_weight_mode="output", token_restore=moe_token_unpermute,
        ))
        restore = module.unpermute
        values = torch.randn(4, 3, generator=self.generator, requires_grad=True)
        weights = torch.randn(2, 2, generator=self.generator, requires_grad=True)
        positions = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
        actual = restore(values, positions, weights, (1, 2, 3))
        expected = (values[positions.long()].reshape(2, 2, 3) * weights.unsqueeze(-1)).sum(dim=1).unsqueeze(0)
        torch.testing.assert_close(actual, expected)
        for got, want in zip(torch.autograd.grad(actual.square().sum(), (values, weights)),
                             torch.autograd.grad(expected.square().sum(), (values, weights))):
            torch.testing.assert_close(got, want)

    def test_optimized_vision_and_mhc_keep_reference_math(self) -> None:
        """Verify vision and mhc replacements.

        Feature: Vision and mHC replacements.
        Description: Copy the source parameters and compare the component outputs.
        Expectation: Per-frame attention and residual pre-mixing match the source.
        """
        source = hf.Glm5NextVisionAttention(self.config.vision_config)
        vision = GlmVisionAttention(self.config.vision_config)
        vision.load_state_dict(source.state_dict())
        hidden = torch.randn(13, 128, generator=self.generator, requires_grad=True)
        angle = torch.randn(13, 32, generator=self.generator).repeat(1, 2)
        boundaries = torch.tensor([0, 5, 13], dtype=torch.int32)
        args = (hidden, boundaries, (angle.cos(), angle.sin()))
        torch.testing.assert_close(vision(*args), source(*args), rtol=2e-4, atol=2e-5)

        connection = hf.Glm5NextTextHyperConnection(self.config.text_config)
        with torch.no_grad():
            for parameter in connection.parameters():
                parameter.normal_(std=0.05, generator=self.generator)
        mhc = GlmMhc(self.config.text_config)
        mhc.load_state_dict(connection.state_dict())
        residual = torch.randn(1, 5, 4, 128, generator=self.generator)
        post, combine, collapse = connection(residual)
        fused_post, fused_combine, fused_collapse = mhc(residual)
        torch.testing.assert_close((fused_post, fused_combine, fused_collapse), (post, combine, collapse))
        mhc.reset_parameters()
        torch.testing.assert_close(mhc.scale, torch.ones_like(mhc.scale))
        torch.testing.assert_close(mhc.base, torch.zeros_like(mhc.base))


    def test_recipe_constructs_final_components_without_replacement(self) -> None:
        """The published recipe contains no structural replacements and its builder passes context.

        Feature: Direct construction.
        Description: Build from the published recipe and finalize model components.
        Expectation: No replacement rules or structural mutation are required.
        """
        recipe_path = _CONFIG.with_name("train_a5.yaml")
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        self.assertNotIn("plan_overrides", recipe)
        builder = import_target(recipe["model"]["_target_"], location="model")
        with patch(
            "hyper_parallel.models.glm5_next.modeling_glm5_next.HyperAutoModelForImageTextToText.from_config"
        ) as construct:
            builder(str(_CONFIG), indexer_loss_coeff=0.03, query_chunk_size=32)
        self.assertIs(construct.call_args.kwargs["model_factory"], Glm5NextForConditionalGeneration)
        self.assertIs(construct.call_args.kwargs["model_spec"], MODEL_SPEC)
        config = construct.call_args.args[0]
        self.assertEqual(config.text_config.hp_indexer_loss_coeff, 0.03)
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(config)
        identities = {name: id(module) for name, module in model.named_modules()}
        model, _ = prepare_model_components(model, {"model_spec": MODEL_SPEC})
        self.assertEqual({name: id(module) for name, module in model.named_modules()}, identities)

    def test_ep_direct_construction_keeps_expert_math(self) -> None:
        """EP selects the public expert family with the same weights and restore policy.

        Feature: EP construction.
        Description: Compare local and EP final module trees on meta.
        Expectation: Expert math configuration and checkpoint shapes are identical.
        """
        config = self._small_config(vocab_size=32)
        with torch.device("meta"):
            local = Glm5NextForConditionalGeneration(config)
            parallel = Glm5NextForConditionalGeneration(config, context={"ep_size": 2})
        expert = parallel.model.language_model.layers[3].mlp.experts
        self.assertIsInstance(expert, EPGroupedExperts)
        self.assertIs(expert.config.token_restore, moe_token_unpermute)
        self.assertEqual({name: value.shape for name, value in local.state_dict().items()},
                         {name: value.shape for name, value in parallel.state_dict().items()})

    def test_meta_materialization_restores_initialization_and_rope(self) -> None:
        """Direct components retain GLM initialization after empty allocation.

        Feature: Meta materialization.
        Description: Allocate empty storage and run the normal initialization lifecycle.
        Expectation: mHC, expert variance and non-persistent RoPE state are restored.
        """
        config = self._small_config(vocab_size=32)
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(config)
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        rebuild_materialized_state(model, MaterializationContext("random_init", torch.device("cpu")))
        for layer in model.model.language_model.layers[:-1]:
            torch.testing.assert_close(layer.attn_hc.scale, torch.ones(3))
            torch.testing.assert_close(layer.attn_hc.base, torch.zeros_like(layer.attn_hc.base))
        rotary = model.model.visual.rotary_pos_emb
        expected, _ = rotary.compute_axial_rope_parameters(config.vision_config)
        torch.testing.assert_close(rotary.inv_freq, expected)
        experts = model.model.language_model.layers[3].mlp.experts
        expected_std = getattr(config.text_config, "initializer_range")
        self.assertAlmostEqual(experts.down_proj.std().item(), expected_std, delta=0.002)
        self.assertTrue(all(parameter.isfinite().all() for parameter in model.parameters()))

    def test_explicit_forward_output_options(self) -> None:
        """Local forward retains tuple outputs and router-loss observations.

        Feature: Training forward API.
        Description: Exercise router outputs, tuple mode and rejected cache state.
        Expectation: Output types and requested loss observations match the public API.
        """
        config = self._small_config(vocab_size=32)
        model = Glm5NextForConditionalGeneration(config)
        tokens = torch.arange(2, 13).unsqueeze(0)
        output = model(tokens, labels=tokens, output_router_logits=True, use_cache=False)
        self.assertIsNotNone(output.aux_loss)
        self.assertTrue(output.router_logits)
        tuple_output = model(tokens, use_cache=False, return_dict=False)
        self.assertIsInstance(tuple_output, tuple)
        config.return_dict = False
        config.text_config.return_dict = False
        self.assertIsInstance(model(tokens, labels=tokens, use_cache=False), tuple)
        self.assertIsNotNone(model(tokens, labels=tokens, use_cache=False, return_dict=True).loss)
        with self.assertRaisesRegex(ValueError, "use_cache=False"):
            model(tokens, use_cache=True)


    def test_packed_image_training_reaches_vision_parameters(self) -> None:
        """Packed metadata and explicit return_dict survive visual feature extraction.

        Feature: Multimodal packed training.
        Description: Backpropagate a packed image and text sample.
        Expectation: Visual patch and merger parameters receive finite nonzero gradients.
        """
        config = self._small_config(vocab_size=64)
        config.image_token_id = 63
        model = Glm5NextForConditionalGeneration(config)
        ids = torch.arange(2, 35).unsqueeze(0)
        ids[0, 3] = config.image_token_id
        vision = config.vision_config
        patch_width = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        output = model(
            input_ids=ids, labels=ids, pixel_values=torch.randn(4, patch_width, generator=self.generator),
            image_grid_thw=torch.tensor([[1, 2, 2]]), packed_doc_bounds=torch.tensor([0, 20, 33]),
            use_cache=False, return_dict=True,
        )
        sum(output.loss.values()).backward()
        for parameter in (model.model.visual.patch_embed.proj.weight, model.model.visual.merger.proj.weight):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.norm().item(), 0)
