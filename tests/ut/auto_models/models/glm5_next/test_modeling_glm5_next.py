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
"""HF compatibility and parallel ownership for GLM-5.3-Flash."""

from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pytest
import torch
import yaml

hf = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# The architecture is optional in earlier Transformers releases.
# pylint: disable=wrong-import-position
from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale, aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.ops import ops
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.glm5_next import Glm5NextForConditionalGeneration
from hyper_parallel.models.glm5_next.components.batch import Glm5NextBatch
from hyper_parallel.models.glm5_next.components.linear_attention import CPGlmKimiDeltaAttentionModule
from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC
from hyper_parallel.models.glm5_next.modeling_glm5_next import load_config
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.tools.model_integration.evidence_store import EvidenceStore
from hyper_parallel.tools.model_integration.glm5_next_validation import get_validation_spec
from hyper_parallel.tools.model_integration.manifest import load_manifest
from hyper_parallel.tools.model_integration.module_parity import ParityContext, run_module_parity
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from hyper_parallel.trainer.runtime.metrics import mean_global_loss

_ROOT = Path(__file__).resolve().parents[5]
_CONFIG = _ROOT / "examples/training_demo/glm5_next/config_a5.json"
_RECIPE = _ROOT / "hyper_parallel/models/glm5_next/recipes/train_sparse_offline.yaml"


class TestGlmFlash(unittest.TestCase):
    """Exercise text training without accelerator libraries or process groups."""

    def setUp(self) -> None:
        """Keep one recurrent layer and one indexed MoE layer from the released crop."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({
            "pooled_indexer": "native", "block_sparse_mla": "native",
            "pooled_indexer_kl": "native", "rms_norm": "native",
        })
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(71)
        self.config = load_config(str(_CONFIG))
        self.config.vision_config.depth = 1
        text = self.config.text_config
        text.use_grouped_experts = False  # CPU reference uses HF experts.
        text.num_hidden_layers = 2
        for name in ("layer_types", "mlp_layer_types", "indexer_types"):
            setattr(text, name, getattr(text, name)[2:4])
        text.n_routed_experts = 8
        text.vocab_size = 128
        text.pad_token_id = 0
        text.index_topk = 8
        self.tokens = torch.arange(16)[None]

    def test_hf_forward_backward(self) -> None:
        """Feature: HF parity.
        Description: Compare strict HF loading, logits, loss and parameter gradients in FP32.
        Expectation: Logits, loss and all parameter gradients match.
        """
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        reference = hf.Glm5NextForConditionalGeneration(self.config).float()
        self.assertEqual(signature(model.forward), signature(reference.forward))
        model.load_state_dict(reference.state_dict(), strict=True)
        actual = model(self.tokens, labels=self.tokens, attention_mask=torch.ones_like(self.tokens))
        expected = reference(self.tokens, labels=self.tokens)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(actual.loss, expected.loss)
        actual.loss.backward()
        expected.loss.backward()
        for name, param in reference.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(model.get_parameter(name).grad, param.grad, atol=1e-5, rtol=1e-4)

    def test_bf16_attention_gradients(self) -> None:
        """Feature: GLM BF16 module parity.
        Description: Replay the packed 65+2 KDA and NoPE cases with identical BF16 weights.
        Expectation: Every output, input gradient and active parameter gradient meets both original limits.
        """
        manifest = load_manifest(str(_CONFIG.with_name("validation.yaml")))
        with TemporaryDirectory() as root:
            tolerance = manifest.acceptance["parameters"]["module_parity"]
            context = ParityContext(manifest, "bfloat16", "cpu", EvidenceStore(root), {"tolerance": tolerance})
            report = run_module_parity(get_validation_spec(), context)
        self.assertEqual(len(report["cases"]), 2)
        for case in report["cases"]:
            with self.subTest(module=case["case"]):
                metrics = case.get("metrics", [])
                failures = [m for m in metrics if m["status"] != "PASS"]
                self.assertEqual(case["status"], "PASS", f"{failures or case.get('error')}")
                self.assertGreaterEqual(len(metrics), 9)

    def test_bf16_packed_convolution(self) -> None:
        """Feature: Eager convolution rounding and document resets.
        Description: Compare two packed documents with separate depthwise convolutions.
        Expectation: Activations and gradients agree across document boundaries.
        """
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").bfloat16()
        layer = model.model.language_model.layers[0].self_attn
        offsets = (0, 65, 82)
        info = PackedSequenceInfo(offsets, 0, offsets[-1])
        inputs = torch.randn(1, offsets[-1], layer.conv1d.in_channels, dtype=torch.bfloat16, requires_grad=True)
        actual = torch.cat(layer.convolve_inputs(inputs.chunk(3, dim=-1), info), dim=-1)
        parts = []
        for start, end in zip(offsets, offsets[1:]):
            output = layer.conv1d(inputs[:, start:end].transpose(1, 2))[:, :, :end - start]
            parts.append(torch.nn.functional.silu(output))
        expected = torch.cat(parts, dim=2).transpose(1, 2)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        upstream = torch.randn_like(expected)
        leaves = (inputs, layer.conv1d.weight)
        torch.testing.assert_close(torch.autograd.grad(actual, leaves, upstream),
                                   torch.autograd.grad(expected, leaves, upstream), atol=0, rtol=0)

    def test_bf16_sparse_cross_entropy(self) -> None:
        """Feature: Sparse training gradients with both KV layouts.
        Description: Compare 32 tokens against HF with an eight-token routing budget.
        Expectation: Both layouts match CE and gradients with the indexer loss disabled.
        """
        tokens = torch.arange(32)[None]
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "eager"
        reference = hf.Glm5NextForConditionalGeneration(self.config).bfloat16()
        expected = reference(tokens, labels=tokens)
        expected.loss.backward()
        for layout in ("expanded", "absorbed"):
            with self.subTest(layout=layout):
                self.config.text_config.kpool_layout = layout
                model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
                model.bfloat16().load_state_dict(reference.state_dict(), strict=True)
                self.assertEqual(model.model.language_model.layers[1].self_attn.absorb_kv, layout == "absorbed")
                actual = model(tokens, labels=tokens)
                actual.loss.backward()
                torch.testing.assert_close(actual.loss, expected.loss, atol=0.01, rtol=0.02)
                delta_sq, norm_sq = 0.0, 0.0
                for name, param in reference.named_parameters():
                    grad = model.get_parameter(name).grad
                    self.assertEqual(grad is None, param.grad is None, f"Gradient presence differs for {name}")
                    if grad is not None:
                        torch.testing.assert_close(param.grad.float(), grad.float(), atol=0.01, rtol=0.02)
                        delta_sq += (grad.float() - param.grad.float()).square().sum()
                        norm_sq += param.grad.float().square().sum()
                self.assertGreater(norm_sq, 0)
                self.assertLessEqual(delta_sq, 0.02 ** 2 * norm_sq)

    def test_indexer_training(self) -> None:
        """Feature: Indexer training.
        Description: Exercise BF16 projections, FP32 convolution and explicit shifted targets.
        Expectation: Loss is finite and indexer gradients are nonzero.
        """
        self.config.text_config.indexer_loss_coeff = 0.01
        model = Glm5NextForConditionalGeneration.from_config(
            self.config, attn_implementation="eager", dtype=torch.bfloat16,
        )
        with aux_loss_scale_context():
            result = model(self.tokens, labels=self.tokens, shift_labels=self.tokens, use_cache=False)
            result.loss.backward()
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(result.logits.dtype, torch.bfloat16)
        indexer = model.model.language_model.layers[1].self_attn.indexer
        self.assertGreater(indexer.wq_b.weight.grad.abs().sum(), 0)

    def test_grouped_expert_restore(self) -> None:
        """Feature: GLM routed expert construction.
        Description: Exercise the model's restore callback with a stand-in for the fused NPU kernel.
        Expectation: Both the trunk and MTP preserve FP32 router gradients and match the expert output dtype.
        """
        text = self.config.get_text_config()
        del text.use_grouped_experts
        text.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        layers = model.model.language_model.layers
        self.assertIsInstance(layers[0].mlp, hf.Glm5NextTextMLP)
        indices = torch.tensor([1, 3, 2, 0], dtype=torch.int32)

        def restore(values: torch.Tensor, order: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            """Emulate the fused kernel after checking its input contract.

            Args:
                values: Expert outputs.
                order: Inverse permutation.
                weights: Per-token expert probabilities.
            """
            self.assertEqual(order.dtype, torch.int32)
            self.assertEqual(weights.dtype, values.dtype)
            return (values.index_select(0, order).view(2, 2, -1) * weights.unsqueeze(-1)).sum(dim=1)

        with patch("hyper_parallel.models.glm5_next.modeling_glm5_next.moe_token_unpermute", restore):
            for layer in layers[1:]:
                experts = layer.mlp.experts
                self.assertIsInstance(experts, GroupedExpertsModule)
                self.assertEqual(experts.config.routing_weight_mode, "output")
                for dtype in (torch.float32, torch.bfloat16):
                    values = torch.ones(4, text.hidden_size, dtype=dtype, requires_grad=True)
                    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]], requires_grad=True)
                    result = experts.unpermute(values, indices, weights, (2, text.hidden_size))
                    torch.testing.assert_close(result, torch.ones_like(values[:2]))
                    result.sum().backward()
                    torch.testing.assert_close(weights.grad, torch.full_like(weights, text.hidden_size))
                    expected = values.new_tensor([0.5, 0.25, 0.5, 0.75])
                    torch.testing.assert_close(values.grad, expected[:, None].expand_as(values))

    def test_recipe_ownership(self) -> None:
        """Feature: Hybrid recipe.
        Description: Resolve real recipe actions and verify CP/EP adoption before physical sharding.
        Expectation: Every CP and EP layer preserves the original parameter objects.
        """
        raw = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
        # Dataset resolution compiles a platform-specific C++ extension.
        self.assertNotIn("plan_overrides", raw)
        fields = ("model", "accelerator", "fsdp_config", "optimizer")
        recipe = resolve_config({key: raw[key] for key in fields})
        config = recipe.model.config.build(pretrained_model_name_or_path=str(_CONFIG))
        self.assertEqual(config.text_config.linear_attention_backend, "ascendc")
        self.assertEqual(config.text_config.mhc_backend, "cann")
        setup = SimpleNamespace(mesh_context=recipe.accelerator, module_replacement_requests=())
        context = build_module_context(setup, config=config, model_spec=MODEL_SPEC)
        layout = SimpleNamespace(axis_sizes={"cp": 2, "ep": 2})
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(config, attn_implementation="eager")
            original = dict(model.named_parameters())
            routed = [m for m in model.modules() if isinstance(m, GroupedExpertsModule)]
            self.assertEqual(len(routed), 43)
            restore = routed[0].config.token_restore
            self.assertIsNotNone(restore)
            with self.assertRaisesRegex(ValueError, "GroupedExperts"):
                MODEL_SPEC.sharding(model=model, context=layout)
            model, _ = prepare_model_components(model, context)
        layers = model.model.language_model.layers
        self.assertEqual(sum(isinstance(layer.self_attn, CPGlmKimiDeltaAttentionModule) for layer in layers), 34)
        self.assertEqual(sum(isinstance(layer.self_attn, CPKPoolSparseAttentionModule) for layer in layers), 12)
        parallel = [m for m in model.modules() if isinstance(m, EPGroupedExperts)]
        self.assertEqual(len(parallel), 43)
        self.assertTrue(all(m.config.token_restore is restore for m in parallel))
        self.assertEqual(layers[3].self_attn.indexer_loss_coeff, 0.01)
        self.assertTrue(layers[3].self_attn.absorb_kv)
        self.assertTrue(layers[-1].self_attn.absorb_kv)
        self.assertEqual(original.keys(), dict(model.named_parameters()).keys())
        for name, parameter in model.named_parameters():
            self.assertIs(parameter, original[name])
        root = MODEL_SPEC.sharding(model=model, context=layout)[""].params
        self.assertIn("model.language_model.layers.3.mlp.gate.weight", root)
        self.assertNotIn("model.language_model.layers.3.mlp.experts.down_proj", root)

    def test_meta_initialization(self) -> None:
        """Feature: Meta initialization.
        Description: Restore adapted indexer parameters after empty materialization.
        Expectation: Derived buffers and pooling parameters match initialization.
        """
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        rebuild_materialized_state(model, MaterializationContext("random_init", torch.device("cpu")))
        rotary = model.model.visual.rotary_pos_emb
        expected, _ = rotary.compute_axial_rope_parameters(self.config.vision_config)
        torch.testing.assert_close(rotary.inv_freq, expected)
        torch.testing.assert_close(rotary.original_inv_freq, expected)
        indexer = model.model.language_model.layers[1].self_attn.indexer
        gate = indexer.index_kpool_compress_gate
        torch.testing.assert_close(gate, torch.ones_like(gate))
        torch.testing.assert_close(indexer.index_kpool_compress_ape, torch.zeros_like(indexer.index_kpool_compress_ape))

    def test_mtp_matches_independent_loss(self) -> None:
        """Feature: MTP loss.
        Description: Verify the second target, shared head, gradient paths and HF tuple protocol.
        Expectation: The weighted loss matches independent CE and both paths train.
        """
        self.config.text_config.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        language = model.model.language_model
        self.assertEqual(len(language.layers), 3)
        self.assertIn("model.language_model.layers.2.eh_proj.weight", model.state_dict())
        tokens = self.tokens
        with torch.no_grad():
            hidden = model.model(input_ids=tokens).last_hidden_state
            prediction = language.layers[-1](hidden[:, :-2], language.embed_tokens(tokens[:, 1:-1]))
            mtp = torch.nn.functional.cross_entropy(model.lm_head(prediction).flatten(0, 1), tokens[:, 2:].flatten())
            lm = torch.nn.functional.cross_entropy(model.lm_head(hidden[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        result = model(tokens, labels=tokens)
        torch.testing.assert_close(result.loss, lm + 0.1 * mtp)
        result.loss.backward()
        for param in (language.layers[-1].eh_proj.weight, language.embed_tokens.weight, model.lm_head.weight):
            self.assertGreater(param.grad.norm(), 0)
        model.eval()
        torch.testing.assert_close(model(tokens, labels=tokens, return_dict=False)[0], lm)

    def test_mvbench_step_480_normalization(self) -> None:
        """Feature: Token-weighted GLM training with CP.
        Description: Replay the four text masks with equal query shards and uneven supervision.
        Expectation: LM and MTP weight targets equally and KL weights both halves of each row equally.
        """
        lengths = ((9, 38), (9, 60), (13, 22), (9, 22))
        attention = CPKPoolSparseAttentionModule(config=self.config.text_config, layer_idx=1)
        group = object()
        attention.cp_context = SimpleNamespace(size=2, mesh=SimpleNamespace(get_group=lambda: group))
        mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=2, cp_size=2)
        module = CPKPoolSparseAttentionModule.__module__
        terms = torch.ones(4, 2, 3, requires_grad=True)
        numerators = []
        for row, counts in enumerate(lengths):
            labels = torch.full((1, 1024), -100)
            for start, length in zip((393, 905), counts):
                labels[:, start:start + length] = 1
            for rank, length in enumerate(counts):
                batch = Glm5NextBatch(
                    mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
                    data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
                    attention_mode="compressed",
                    dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
                )
                inputs, _ = batch(iter([{"input_ids": torch.zeros_like(labels), "labels": labels}]))
                tokens = count_loss_token(inputs)
                self.assertEqual(tokens["foundation_tokens"].item(), length)
                self.assertEqual(tokens["mtp_tokens"].item(), length)
                torch.testing.assert_close(inputs["mtp_counts"], torch.tensor([sum(counts)] * 2))
                lm, mtp, kl = terms[row, rank].unbind()
                # Simulate the peer in the same graph so both backward contributions reach each shard.
                with patch(module + ".pooled_attention_kl", return_value=kl), patch(
                    module + ".differentiable_all_reduce", return_value=terms[row, :, 2].sum()
                ) as reduce, aux_loss_scale_context():
                    mean = attention.compute_indexer_loss(lm, lm, lm, None)
                    loss = aux_loss_auto_scale(lm + 0.1 * mtp, 0.01 * mean)
                    bind_aux_loss_scale(loss)
                    numerator = mean_global_loss(loss, tokens, mesh)["foundation_loss"]
                    numerators.append(numerator.detach())
                    # FSDP averages four gradients before Trainer divides by the step token count.
                    (numerator / (4 * 182)).backward()
                reduce.assert_called_once_with(kl, "sum", group)
        torch.testing.assert_close(torch.stack(numerators).sum() / 182, torch.tensor(1.1))
        weights = torch.tensor(lengths) / 182
        torch.testing.assert_close(terms.grad[..., 0], weights)
        torch.testing.assert_close(terms.grad[..., 1], 0.1 * weights)
        torch.testing.assert_close(terms.grad[..., 2], 0.01 * weights.mean(1, keepdim=True).expand_as(weights))

    def test_mtp_cp_boundaries(self) -> None:
        """Feature: CP target alignment.
        Description: Shift before CP, preserving supervision across ranks but never across rows.
        Expectation: Each shard keeps its global targets and token counts.
        """
        tokens = torch.arange(16).reshape(2, 8)
        labels = tokens + 1
        labels[1, 4] = -100
        expected = torch.tensor([[2, 3, 4, 5, 6, 7, 8, -100], [10, 11, 12, -100, 14, 15, 16, -100]])
        for rank in (0, 1):
            batch = Glm5NextBatch(
                mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
                data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
                attention_mode="compressed",
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            inputs, _ = batch(iter([{"input_ids": tokens, "labels": labels}]))
            local = slice(rank * 4, rank * 4 + 4)
            torch.testing.assert_close(inputs["shift_labels"], labels[:, local])
            torch.testing.assert_close(inputs["mtp_labels"], expected[:, local])
            torch.testing.assert_close(inputs["mtp_counts"], torch.tensor([15, 13]))
            if rank == 0:
                torch.testing.assert_close(inputs["mtp_input_ids"][:, -1], torch.tensor([4, 12]))

    def test_shifted_mtp_and_indexer_backward(self) -> None:
        """Feature: MTP indexer training.
        Description: Train both full indexers and compare explicit targets against the single-rank shift.
        Expectation: Both indexers receive gradients and losses agree.
        """
        self.config.text_config.mtp_weight = 0.1
        self.config.text_config.indexer_loss_coeff = 0.01
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        batch = Glm5NextBatch(
            mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99), pp_shared_data=False,
            data_config={"labels_are_shifted": True}, source_type="offline", attention_mode="compressed",
            dataloader_context=DataLoaderParallelContext(),
        )
        inputs, _ = batch(iter([{"input_ids": self.tokens, "labels": self.tokens + 1}]))
        with aux_loss_scale_context():
            result = model(**inputs)
            reference = model(self.tokens, labels=self.tokens + 1, shift_labels=self.tokens + 1)
            torch.testing.assert_close(result.loss, reference.loss)
            result.loss.backward()
        for layer in model.model.language_model.layers[1:]:
            self.assertGreater(layer.self_attn.indexer.wq_b.weight.grad.norm(), 0)
