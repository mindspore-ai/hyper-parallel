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

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
import torch

hf = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# GLM is optional on releases of Transformers that precede the native model.
# pylint: disable=wrong-import-position
from hyper_parallel.components.checkpoint.weight_conversion import get_model_conversion_mapping
from hyper_parallel.components.ops import ops
from hyper_parallel.data.batching import OmniParallelBatch
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.models.glm5_next.adapter.build import load_config
from hyper_parallel.models.glm5_next.adapter.context_parallel import (
    Glm5NextCPKDA, Glm5NextCPSparseAttention, replace_text_attention,
)
from hyper_parallel.models.glm5_next.adapter.data import Glm5NextRuntimeInputs
from hyper_parallel.models.glm5_next.adapter.linear_attention import Glm5NextPackedKDA
from hyper_parallel.models.glm5_next.adapter.replacements import GlmMhc, GlmVisionAttention
from hyper_parallel.models.glm5_next.adapter.sparse_attention import (
    Glm5NextAlignedSparseAttention, Glm5NextSparseAttention,
)
from hyper_parallel.models.glm5_next.modeling_glm5_next import (
    DecoderInput, DocumentFragment, Glm5NextForConditionalGeneration, PackedTraining,
)
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec, apply_module_replacements, compile_module_replacements,
)
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from tests.common.mark_utils import arg_mark


_CONFIG = Path(__file__).resolve().parents[5] / "examples/training_demo/glm5_next/config_a5.json"


class TestGlmTraining(unittest.TestCase):
    """Compare native component and boundary behavior without requiring an NPU."""

    def setUp(self) -> None:
        """Use the released crop and portable operator backends."""
        self.config = load_config(str(_CONFIG))
        self.old_backends = ops.get_backends()
        ops.set_backends({
            "attention": "native", "deepseek_sparse_attention": "native", "dsa_indexer": "native", "kda": "native",
        })
        self.addCleanup(ops.set_backends, self.old_backends)
        self.generator = torch.Generator().manual_seed(713)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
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
        self.assertEqual(sum(type(layer.self_attn) is hf.Glm5NextTextLinearAttention for layer in layers), 34)
        self.assertEqual(sum(type(layer.self_attn) is hf.Glm5NextTextAttention for layer in layers), 12)
        # pylint: enable=unidiomatic-typecheck
        self.assertEqual(sum(isinstance(layer.mlp, hf.Glm5NextTextMoE) for layer in layers), 43)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 371_822_658)
        self.assertIsNot(model.lm_head.weight, model.get_input_embeddings().weight)
        self.assertIs(type(layers[0]), hf.Glm5NextTextDecoderLayer)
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

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_cp_attention_variants_preserve_checkpoint_layout(self) -> None:
        """Verify cp attention replacement.

        Feature: CP attention replacement.
        Description: Install the CP attention modules using a simulated mesh.
        Expectation: The replacement preserves parameter identity and checkpoint names.
        """
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration(self.config)
        original_keys = tuple(model.state_dict())
        original_params = dict(model.named_parameters())
        mesh = SimpleNamespace(cp_size=2, cp_mesh=object())
        rule = ModuleReplacementSpec(match=("model.language_model.layers.*.self_attn",), factory=replace_text_attention)
        plan = compile_module_replacements(model, (rule,))
        with patch("hyper_parallel.models.glm5_next.adapter.context_parallel.CPContext",
                   return_value=SimpleNamespace(size=2, rank=1)):
            model, _ = apply_module_replacements(model, plan, context={"mesh": mesh})

        layers = model.model.language_model.layers
        self.assertIsInstance(layers[0].self_attn, Glm5NextCPKDA)
        self.assertIsInstance(layers[3].self_attn, Glm5NextCPSparseAttention)
        self.assertIsInstance(layers[-1].self_attn, Glm5NextCPSparseAttention)
        self.assertEqual(tuple(model.state_dict()), original_keys)
        for name, parameter in model.named_parameters():
            self.assertIs(parameter, original_params[name])

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_native_logits_and_single_device_mtp_backward(self) -> None:
        """Verify single-device mtp.

        Feature: Single-device MTP.
        Description: Load common weights into both models and backpropagate standard labels.
        Expectation: Logits match the source model and MTP receives finite nonzero gradients.
        """
        config = self.config
        config.vision_config.depth = 1
        text = config.get_text_config()
        text.num_hidden_layers = 4
        text.layer_types = text.layer_types[:4]
        text.indexer_types = text.indexer_types[:4]
        text.mlp_layer_types = text.mlp_layer_types[:4]
        text.n_routed_experts = text.num_experts_per_tok
        text.vocab_size = 32
        text.pad_token_id = 0
        model = Glm5NextForConditionalGeneration(config).float()
        reference = hf.Glm5NextForConditionalGeneration(config).float()
        reference.load_state_dict({key: model.state_dict()[key] for key in reference.state_dict()})
        tokens = torch.arange(2, 13).unsqueeze(0)
        with patch.object(hf, "chunk_kimi_delta_attention", hf.recurrent_kimi_delta_attention):
            expected = reference(tokens, use_cache=False).logits
            actual = model(tokens, labels=tokens, use_cache=False)
        torch.testing.assert_close(actual.logits, expected)
        actual.loss.backward()
        mtp_grad = model.model.language_model.layers[-1].eh_proj.weight.grad
        self.assertTrue(mtp_grad.isfinite().all() and mtp_grad.norm() > 0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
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
                runtime = OmniParallelBatch(
                    mesh_context=SimpleNamespace(sequence_parallel=False),
                    device=torch.device("cpu"),
                    dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
                    runtime_input_adapter=Glm5NextRuntimeInputs(),
                )
                model_inputs, loss_inputs = runtime(None, external_batch=batch)
                shard = slice(rank * 4, (rank + 1) * 4)
                torch.testing.assert_close(model_inputs["shift_labels"], expected_shift[:, shard])
                torch.testing.assert_close(model_inputs["mtp_labels"], expected_mtp[:, shard])
                torch.testing.assert_close(model_inputs["packed_doc_bounds"], bounds)
                torch.testing.assert_close(model_inputs["pixel_values"], media)
                count = valid[:, shard].sum()
                torch.testing.assert_close(model_inputs["loss_normalizer"], count)
                torch.testing.assert_close(count_loss_token(loss_inputs)["foundation_tokens"], count)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_aligned_indices_preserve_native_sparse_math(self) -> None:
        """Verify sparse index alignment.

        Feature: Sparse index alignment.
        Description: Compare aligned and unaligned sparse execution with common weights.
        Expectation: Padding the selections preserves output, auxiliary loss and input gradients.
        """
        config = self.config.text_config
        config.index_topk = 8
        base = Glm5NextSparseAttention(config, 3)
        aligned = Glm5NextAlignedSparseAttention(config, 3)
        with torch.no_grad():
            for parameter in base.parameters():
                parameter.normal_(std=0.05, generator=self.generator)
        aligned.load_state_dict(base.state_dict())
        hidden = torch.randn(1, 17, getattr(config, "hidden_size"), generator=self.generator, requires_grad=True)
        kwargs = {"fragments": (DocumentFragment(0, 17, 0),), "local_start": 0, "indexer_mode": "sparse"}
        expected, actual = base.packed_forward(hidden, **kwargs), aligned.packed_forward(hidden, **kwargs)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            torch.autograd.grad(actual.hidden.sum() + actual.indexer_loss, hidden),
            torch.autograd.grad(expected.hidden.sum() + expected.indexer_loss, hidden),
            atol=2e-6, rtol=2e-5,
        )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_sparse_matches_hf_and_distills_only_indexer(self) -> None:
        """Verify nope and kpool distillation.

        Feature: NoPE and KPool distillation.
        Description: Compare with native attention and backpropagate both distillation modes.
        Expectation: NoPE matches the source and the auxiliary objective updates only indexer parameters.
        """
        config = self.config.text_config
        config.index_topk = 8
        reference = hf.Glm5NextTextAttention(config, 3)
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.normal_(std=0.1, generator=self.generator)
        reference.next_skip_topk = True
        candidate = Glm5NextSparseAttention(config, 3)
        candidate.load_state_dict(reference.state_dict())
        x = torch.randn(1, 17, getattr(config, "hidden_size"), generator=self.generator, requires_grad=True)
        expected = reference(x, attention_mask=torch.ones_like(x[..., 0], dtype=torch.bool))[0]
        args = {"fragments": (DocumentFragment(0, 17, 0),), "local_start": 0}
        training = PackedTraining(DecoderInput((0, 17), args["fragments"], 0, 17), "frozen")
        valid = torch.ones_like(x[..., 0], dtype=torch.bool)
        actual, attention, topk = candidate(x, valid, hp_training=training)
        self.assertIsNone(attention)
        self.assertIsNone(topk)
        torch.testing.assert_close(candidate(x, valid)[0], expected)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        dy = torch.randn(actual.shape, generator=self.generator)
        torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], torch.autograd.grad(expected, x, dy)[0],
                                   rtol=2e-4, atol=2e-5)

        for mode in ("dense_warmup", "sparse"):
            with self.subTest(mode=mode):
                result = candidate.packed_forward(x, indexer_mode=mode, **args)
                self.assertEqual(result.indexer_count.item(), 10)
                self.assertGreater(result.indexer_loss.item(), 0)
                bank = candidate.indexer
                parameters = (bank.wq_b.weight, bank.wk.weight, bank.weights_proj.weight,
                              bank.index_kpool_compress_gate, bank.index_kpool_compress_ape, x,
                              candidate.kv_a_proj_with_mqa.weight)
                grads = torch.autograd.grad(result.indexer_loss, parameters, allow_unused=True)
                self.assertTrue(all(grad.isfinite().all() and grad.norm() > 0 for grad in grads[:5]))
                self.assertTrue(all(grad is None or torch.count_nonzero(grad) == 0 for grad in grads[-2:]))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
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
        geometry = DecoderInput((0, 9, 17), (), 0, 17)
        actual = candidate(x, hp_training=PackedTraining(geometry, "frozen"))
        with patch.object(hf, "chunk_kimi_delta_attention", hf.recurrent_kimi_delta_attention):
            expected = torch.cat((reference(x[:, :9]), reference(x[:, 9:])), dim=1)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
        dy = torch.randn(actual.shape, generator=self.generator)
        torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], torch.autograd.grad(expected, x, dy)[0],
                                   rtol=3e-4, atol=3e-5)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_optimized_vision_and_mhc_keep_reference_math(self) -> None:
        """Verify vision and mhc replacements.

        Feature: Vision and mHC replacements.
        Description: Copy the source parameters and compare the component outputs.
        Expectation: Per-frame attention and residual pre-mixing match the source.
        """
        source = hf.Glm5NextVisionAttention(self.config.vision_config)
        vision = GlmVisionAttention(deepcopy(source))
        hidden = torch.randn(13, 128, generator=self.generator, requires_grad=True)
        angle = torch.randn(13, 32, generator=self.generator).repeat(1, 2)
        boundaries = torch.tensor([0, 5, 13], dtype=torch.int32)
        args = (hidden, boundaries, (angle.cos(), angle.sin()))
        torch.testing.assert_close(vision(*args), source(*args), rtol=2e-4, atol=2e-5)

        connection = hf.Glm5NextTextHyperConnection(self.config.text_config)
        with torch.no_grad():
            for parameter in connection.parameters():
                parameter.normal_(std=0.05, generator=self.generator)
        mhc = GlmMhc(module=deepcopy(connection))
        residual = torch.randn(1, 5, 4, 128, generator=self.generator)
        post, combine, collapse = connection(residual)
        fused_post, fused_combine, fused_collapse = mhc(residual)
        torch.testing.assert_close((fused_post, fused_combine, fused_collapse), (post, combine, collapse))
        mhc.reset_parameters()
        torch.testing.assert_close(mhc.scale, torch.ones_like(mhc.scale))
        torch.testing.assert_close(mhc.base, torch.zeros_like(mhc.base))
