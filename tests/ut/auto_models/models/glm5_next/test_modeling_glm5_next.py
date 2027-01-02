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

from contextlib import ExitStack
from importlib.resources import files
from inspect import signature, unwrap
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType
import yaml

hf = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# The architecture is optional in earlier Transformers releases.
# pylint: disable=wrong-import-position
from transformers import AutoConfig
from transformers.modeling_outputs import MoeModelOutputWithPast

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale, aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import EPMegaGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.ops import ops
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.models._transformers import HyperAutoModelForImageTextToText
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.glm5_next import Glm5NextForConditionalGeneration
from hyper_parallel.models.glm5_next.components.batch import Glm5NextBatch, Glm5NextOmniBatch
from hyper_parallel.models.glm5_next.components.packed import Glm5NextPackedRuntime, document_scales
from hyper_parallel.models.glm5_next.components.kpool_attention import CPGlmExpandedKPool, CPGlmKPool, GlmExpandedKPool
from hyper_parallel.models.glm5_next.components.mhc import Glm5NextFusedHyperConnection, Glm5NextMegaHyperConnection
from hyper_parallel.models.glm5_next.components.moe import Glm5NextTrainingMoE
from hyper_parallel.models.glm5_next.components.linear_attention import CPGlmKimiDeltaAttentionModule
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.planning import DecoderSequenceLayout
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.models.glm5_next.components.encoder_parallel import replace_vision_attention
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec, apply_module_replacements, compile_module_replacements,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC, _mask_padding_gradient
from hyper_parallel.models.glm5_next.modeling_glm5_next import _mtp_loss
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from hyper_parallel.trainer.runtime.metrics import mean_global_loss
from tests.common.grouped_experts_family import cpu_token_unpermute

_MODEL = files("hyper_parallel.models.glm5_next")
_RECIPE = _MODEL / "recipes" / "train.yaml"


class TestGlmFlash(unittest.TestCase):
    """Exercise text training without accelerator libraries or process groups."""

    @classmethod
    def setUpClass(cls) -> None:
        """Exercise the documented crop without executing any shell commands."""
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        # Keep the HF CPU reference on Torch even when the NPU extra installs FLA.
        stack.enter_context(patch.object(hf, "chunk_kimi_delta_attention", unwrap(hf.chunk_kimi_delta_attention)))
        root = Path(stack.enter_context(TemporaryDirectory()))
        readme = (_MODEL / "README.md").read_text(encoding="utf-8")
        crop = readme.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0]
        cls.config_path = root / "config.json"
        cls.config_path.write_text(crop, encoding="utf-8")

    def setUp(self) -> None:
        """Keep one recurrent layer and one indexed MoE layer from the released crop."""
        # CPU-only checkpoint inputs otherwise inherit the installed accelerator during recomputation.
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({
            "pooled_indexer": "native", "block_sparse_mla": "native",
            "pooled_indexer_kl": "native", "rms_norm": "native",
        })
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(71)
        self.config = AutoConfig.from_pretrained(self.config_path, local_files_only=True)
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

    def test_fused_mhc_norm_epsilon(self) -> None:
        """Pass the HF input norm epsilon separately from the Sinkhorn epsilon."""
        config = self.config.text_config
        config.rms_norm_eps = 3e-5
        module = Glm5NextFusedHyperConnection(hf.Glm5NextTextHyperConnection(config))
        streams = torch.zeros(1, 2, config.hc_mult, config.hidden_size)
        with patch("hyper_parallel.models.glm5_next.components.mhc.mhc_pre", return_value=(None,) * 4) as pre:
            module(streams)
        self.assertEqual(pre.call_args.kwargs["norm_eps"], config.rms_norm_eps)
        self.assertEqual(pre.call_args.kwargs["hc_eps"], config.hc_eps)

    def test_packed_text(self) -> None:
        """Packed KDA and KPool must isolate documents and retain the logical batch."""
        batch = Glm5NextBatch(
            mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
            data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
            runtime_input_adapter=Glm5NextPackedRuntime(), attention_mode="compressed",
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
        )
        ids = torch.arange(1, 65).reshape(2, 32)
        ends = [0, 11, 32, 64]
        inputs, loss = batch(iter([{"input_ids": ids, "labels": ids + 1, "cu_seq_lens": torch.tensor(ends)}]))
        self.assertEqual(loss["logical_batch_size"], 2)
        self.assertEqual(inputs["cu_seq_lens_q"], tuple(ends))
        self.assertEqual(inputs["shift_labels"][0, [10, 31, 63]].tolist(), [-100] * 3)
        self.assertEqual(inputs["position_ids"][0, [0, 11, 32]].tolist(), [0] * 3)
        self.config.text_config.mtp_weight = 0
        self.config.text_config.indexer_loss_coeff = 0
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        packed = model(**inputs).logits
        separate = [model(input_ids=ids.reshape(1, -1)[:, i:j]).logits for i, j in zip(ends, ends[1:])]
        torch.testing.assert_close(packed, torch.cat(separate, dim=1), rtol=1e-4, atol=1e-5)


    def test_packed_isolation(self) -> None:
        """Changing an earlier document must not introduce a gradient from later logits."""
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        for ends in ((0, 1, 3, 7, 32), (0, 31, 98, 191)):
            with self.subTest(ends=ends):
                ids = (torch.arange(ends[-1]) % 71 + 1)[None]
                hidden = model.get_input_embeddings()(ids).detach().requires_grad_()
                bounds = {"cu_seq_lens_q": ends, "cu_seq_lens_k": ends}
                logits = model(inputs_embeds=hidden, **bounds).logits[:, ends[1]:]
                gradient, = torch.autograd.grad(logits.sum(), hidden)
                self.assertEqual(gradient[:, :ends[1]].count_nonzero().item(), 0)
                ids[:, :ends[1]] = 77
                changed = model(input_ids=ids, **bounds).logits[:, ends[1]:]
                torch.testing.assert_close(changed, logits, atol=1e-5, rtol=1e-5)

    def test_packed_gradients(self) -> None:
        """Compare document-local LM, MTP and KL to independent token-weighted backwards."""
        self.config.text_config.mtp_weight = 0.1
        self.config.text_config.indexer_loss_coeff = 0.01
        self.config.text_config.kpool_layout = "absorbed"
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        ids = torch.arange(1, 65)[None]
        labels = ids + 1
        ends = [0, 11, 32, 64]
        labels[:, [10, 31, 63]] = -100
        labels[:, 11:25] = -100

        def run(packed):
            batch = Glm5NextBatch(
                mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
                data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
                runtime_input_adapter=Glm5NextPackedRuntime() if packed else None, attention_mode="compressed",
                dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
            )
            model.zero_grad(set_to_none=True)
            total = 0
            for start, stop in ([(0, 64)] if packed else zip(ends, ends[1:])):
                source = {"input_ids": ids[:, start:stop], "labels": labels[:, start:stop]}
                if packed:
                    source["cu_seq_lens"] = torch.tensor(ends)
                inputs, _ = batch(iter([source]))
                with aux_loss_scale_context():
                    loss = model(**inputs).loss
                    bind_aux_loss_scale(loss)
                    weighted = loss * source["labels"].ne(-100).sum() / labels.ne(-100).sum()
                    weighted.backward()
                    total += weighted.detach()
            return total, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        reference, separate = run(False)
        actual, combined = run(True)
        torch.testing.assert_close(actual, reference)
        self.assertEqual(set(separate), set(combined))
        for name, grad in separate.items():
            with self.subTest(name=name):
                torch.testing.assert_close(combined[name], grad, atol=2e-6, rtol=1e-4)

    def test_packed_cp(self) -> None:
        """Preserve the next two targets across CP cuts and use document-local pooled prefixes."""
        ends = (0, 3, 12, 16)
        ids = torch.arange(1, 17)[None]
        scales = torch.tensor([2 / 3, 8 / 9, 3 / 4]) * 16 / 13
        for rank in range(2):
            batch = Glm5NextBatch(
                mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
                data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
                runtime_input_adapter=Glm5NextPackedRuntime(), attention_mode="compressed",
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            inputs, _ = batch(iter([{"input_ids": ids, "labels": ids + 1, "cu_seq_lens": torch.tensor(ends)}]))
            self.assertEqual(inputs["cu_seq_lens_q"], ends)
            self.assertEqual(inputs["mtp_labels"].tolist()[0], (
                [3, -100, -100, 6, 7, 8, 9, 10], [11, 12, -100, -100, 15, 16, -100, -100])[rank])
            q, k = document_scales(ends, inputs["document_counts"][0], rank, 8, 4)
            torch.testing.assert_close(q, scales[[0]*3 + [1]*5 if rank == 0 else [1]*4 + [2]*4])
            torch.testing.assert_close(k, scales[[1] if rank == 0 else [1, 1, 2]])

    def test_packed_images(self) -> None:
        """Flatten two image rows, split their documents and reject a divided image."""
        self.config.image_token_id = 99
        self.config.text_config.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        batch = Glm5NextOmniBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=99, mtp=True,
            runtime_input_adapter=Glm5NextPackedRuntime(),
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
        )
        ids = torch.arange(1, 33).reshape(2, 16)
        ids[:, 2:6] = 99
        vision = self.config.vision_config
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        source = {
            "input_ids": ids,
            "labels": ids.masked_fill(ids == 99, -100),
            "pixel_values": torch.randn(32, width),
            "image_grid_thw": torch.tensor([[1, 4, 4], [1, 4, 4]]),
            "cu_seq_lens": torch.tensor([0, 9, 16, 32]),
        }
        inputs, info = batch(iter([source]))
        self.assertEqual(info["logical_batch_size"], 2)
        self.assertEqual(inputs["mtp_input_ids"][0, [8, 15, 31]].tolist(), [0, 0, 0])
        result = model(**inputs)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        with self.assertRaisesRegex(ValueError, "span multiple"):
            batch(iter([dict(source, cu_seq_lens=torch.tensor([0, 4, 16, 32]))]))
        batch.batch_transport = object()
        prepared = batch._normalize_source_batch(source)
        self.assertEqual(prepared["image_token_starts"].tolist(), [2, 18])

    def test_pretrained_model_selection(self) -> None:
        """Feature: Select the training model from an HF state-dict checkpoint.
        Description: Load the same checkpoint with automatic selection and with force_hf.
        Expectation: Each path selects the requested implementation and preserves the embedding.
        """
        with TemporaryDirectory() as directory:
            reference = hf.Glm5NextForConditionalGeneration(self.config).float()
            reference.save_pretrained(directory, save_original_format=False)
            options = {"local_files_only": True, "attn_implementation": "eager", "torch_dtype": "float32"}
            training = HyperAutoModelForImageTextToText.from_pretrained(directory, **options)
            native = HyperAutoModelForImageTextToText.from_pretrained(directory, force_hf=True, **options)
            self.assertIs(type(training), Glm5NextForConditionalGeneration)
            self.assertIs(type(native), hf.Glm5NextForConditionalGeneration)
            for model in (training, native):
                torch.testing.assert_close(model.get_input_embeddings().weight.cpu(),
                                           reference.get_input_embeddings().weight)

    def test_omni_native_and_encoder_parity(self) -> None:
        """Compare native image insertion and the actual encoder transport with the same decoder."""
        self.config.image_token_id = 99
        self.config.text_config.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0,), init_backend=False)
        context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                                  pp_size=1, sequence_parallel=False, loss_parallel=False)
        batcher = Glm5NextOmniBatch(mesh_context=context, device="cpu", image_token_id=99, mtp=True,
                                    dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0))
        ids = self.tokens.clone()
        ids[:, 3:7] = 99
        vision = self.config.vision_config
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        source = {
            "input_ids": ids,
            "labels": ids.masked_fill(ids == 99, -100),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "pixel_values": torch.randn(16, width),
        }
        native, _ = batcher(iter([source]))
        reference = model(**native)
        reference.loss.backward()
        grads = {name: param.grad.clone() for name, param in model.model.visual.named_parameters()
                 if param.grad is not None}
        self.assertTrue(grads)
        model.zero_grad(set_to_none=True)
        spec = MODEL_SPEC.encoder_parallel()
        rule = ModuleReplacementSpec(match=(spec.attention_pattern,), factory=replace_vision_attention,
                                     module_type=hf.Glm5NextVisionAttention)
        apply_module_replacements(model, compile_module_replacements(model, (rule,)), weights_mapping=[])
        runtime = EncoderParallelRuntime(config=EncoderParallelConfig(enabled=True, encoder_cp_size=1),
                                         mesh_context=context, model=model, spec=spec,
                                         execution_options={"micro_batch_size": 1, "validate_placement": False})
        batcher.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        routed, _ = batcher(iter([source]))
        for key in ("shift_labels", "mtp_labels", "mtp_counts", "mtp_input_ids"):
            torch.testing.assert_close(routed[key], native[key])
        self.assertNotIn("image_feature_indices", routed)
        self.assertNotIn("pixel_values", routed)
        with patch.object(model.model, "get_image_features", side_effect=AssertionError("duplicate image encoding")):
            actual = model(**routed)
        torch.testing.assert_close(actual.logits, reference.logits, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(actual.loss, reference.loss, atol=1e-5, rtol=1e-4)
        actual.loss.backward()
        for name, param in model.model.visual.named_parameters():
            if name in grads:
                torch.testing.assert_close(param.grad, grads[name], atol=1e-5, rtol=1e-4)

    def test_sp_image_routing_after_sequence_input(self) -> None:
        """Route image rows through HF and the real GLM SP boundary exactly once."""
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        language = model.model.language_model
        mesh = SimpleNamespace(cp_size=2, tp_size=2, cp_rank=1, tp_rank=1, sequence_parallel=True)
        layout = DecoderSequenceLayout.build(mesh_context=mesh, cp_local_length=8)
        ids = self.tokens[:, 8:]
        feature = torch.randn(4, self.config.text_config.hidden_size, requires_grad=True)
        item = SimpleNamespace(batch_index=0, decoder_token_start=10, feature_row_start=0)
        plan = SimpleNamespace(active=True, decoder_layout=layout,
                               encode_and_route=lambda _: ([(item, feature)], feature.sum() * 0))
        reference = language.embed_tokens(ids).clone()
        reference[:, 2:6] = feature
        with patch.object(language.sequence_input, "forward", side_effect=layout.localize) as split, \
                patch.object(hf.Glm5NextTextModel, "forward", return_value=MoeModelOutputWithPast()) as decoder:
            model.model(input_ids=ids, encoder_parallel_plan=plan, encoder_parallel_inputs=object())
        split.assert_called_once()
        self.assertEqual(split.call_args.args[0].size(1), 8)
        actual = decoder.call_args.kwargs["inputs_embeds"]
        expected = layout.localize(reference)
        torch.testing.assert_close(actual, expected)
        params = (feature, language.embed_tokens.weight)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), params),
                                   torch.autograd.grad(expected.sum(), params))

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
        torch.manual_seed(53)
        config = AutoConfig.from_pretrained(self.config_path, local_files_only=True)
        model = HyperAutoModelForImageTextToText.from_config(
            config, attn_implementation="eager", torch_dtype="float32", model_init_dtype="float32",
            freeze_config="model.visual*",
        )
        self.assertIsInstance(model, Glm5NextForConditionalGeneration)
        generator = torch.Generator().manual_seed(117)
        inputs = torch.randn(1, 67, config.text_config.hidden_size, generator=generator).bfloat16()
        for index, source, offsets in ((0, hf.Glm5NextTextLinearAttention, (0, 65, 67)),
                                       (3, hf.Glm5NextTextAttention, (0, 67))):
            with self.subTest(layer=index):
                candidate = model.model.language_model.layers[index].self_attn.cpu().bfloat16()
                reference_config = AutoConfig.from_pretrained(self.config_path, local_files_only=True)
                reference = source(reference_config.text_config, index).bfloat16()
                reference.load_state_dict(candidate.state_dict(), strict=True)
                hidden = inputs.clone().requires_grad_()
                native = inputs.clone().requires_grad_()
                actual = candidate(hidden, cu_seq_lens=offsets)
                if index == 0:
                    with patch.object(hf, "chunk_kimi_delta_attention", unwrap(hf.recurrent_kimi_delta_attention)):
                        expected = torch.cat([reference(native[:, :65]), reference(native[:, 65:])], dim=1)
                else:
                    actual = actual[0]
                    expected = reference(native, attention_mask=torch.ones_like(native[..., 0], dtype=torch.bool))[0]
                actual.float().sum().backward()
                expected.float().sum().backward()
                self._check_bf16(actual, expected)
                self._check_bf16(hidden.grad, native.grad)
                active = 0
                for name, param in reference.named_parameters():
                    grad = candidate.get_parameter(name).grad
                    if param.grad is None:
                        self.assertIsNone(grad)
                        continue
                    with self.subTest(parameter=name):
                        self._check_bf16(grad, param.grad)
                    active += 1
                self.assertGreaterEqual(active, 13 if index == 0 else 7)

    def _check_bf16(self, actual: torch.Tensor, expected: torch.Tensor) -> None:
        self.assertIsNotNone(actual)
        self.assertIsNotNone(expected)
        torch.testing.assert_close(expected, actual, atol=0.01, rtol=0.02)
        error = (actual.double() - expected.double()).norm()
        scale = expected.double().norm().clamp_min(torch.finfo(torch.float64).eps)
        self.assertLessEqual((error / scale).item(), 0.02)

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
        # Isolate KV layout rounding from discontinuous MoE top-k flips. The HF correction
        # bias only affects selection, so routing weights and their gradients remain live.
        router = reference.model.language_model.layers[1].mlp.gate
        router.e_score_correction_bias[:router.top_k].fill_(1.0)
        expected = reference(tokens, labels=tokens)
        expected.loss.backward()
        for layout in ("expanded", "absorbed"):
            with self.subTest(layout=layout):
                self.config.text_config.kpool_layout = layout
                model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
                model.bfloat16().load_state_dict(reference.state_dict(), strict=True)
                attention = model.model.language_model.layers[1].self_attn
                self.assertEqual(isinstance(attention, GlmExpandedKPool), layout == "expanded")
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

    def test_omni_tp_alignment(self) -> None:
        """An odd row padded for TP must survive both single and multirow batching."""
        batch = Glm5NextOmniBatch(
            mesh_context=SimpleNamespace(sequence_parallel=True), device="cpu", image_token_id=99, mtp=True,
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0,
                                                          tp_world_size=2, tp_source_rank=None),
        )
        for rows in (1, 2):
            ids = torch.arange(1, 9).expand(rows, -1)
            mask = ids.ne(8)
            source = {"input_ids": ids, "labels": ids, "attention_mask": mask}
            inputs, _ = batch(iter([source]))
            self.assertEqual(inputs["input_ids"].shape, (rows, 8))
            torch.testing.assert_close(inputs["kl_query_mask"], mask)
            torch.testing.assert_close(inputs["mtp_counts"], torch.tensor([6 * rows, 5 * rows]))

    def test_multirow_padding(self) -> None:
        """Right padding must not create LM, MTP or indexer targets in either row."""
        batch = Glm5NextOmniBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=99, mtp=True,
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
        )
        ids = torch.arange(1, 17).reshape(2, 8)
        mask = torch.arange(8)[None] < torch.tensor([[5], [8]])
        source = {"input_ids": ids, "labels": ids, "attention_mask": mask, "cu_seq_lens": torch.tensor([0, 5, 8, 16])}
        inputs, _ = batch(iter([source]))
        torch.testing.assert_close(inputs["lm_row_counts"], torch.tensor([4, 7]))
        torch.testing.assert_close(inputs["mtp_row_counts"], torch.tensor([3, 6]))
        torch.testing.assert_close(inputs["kl_valid_count"], torch.tensor([5, 8]))
        torch.testing.assert_close(inputs["kl_query_mask"], mask)
        self.config.text_config.mtp_weight = 0.1
        self.config.text_config.indexer_loss_coeff = 0.01
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        batched = model(**inputs).loss
        expected = 0
        for row, length in enumerate((5, 8)):
            tokens = ids[row:row + 1, :length]
            single, _ = batch(iter([{"input_ids": tokens, "labels": tokens}]))
            expected = expected + model(**single).loss * (length - 1) / 11
        torch.testing.assert_close(batched, expected)

    def test_multirow_mtp_gradients(self) -> None:
        """One row loses its first LM target to the second shift, the other loses none."""
        self.config.text_config.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        batch = Glm5NextOmniBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=99, mtp=True,
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
        )
        tokens = torch.arange(1, 33).reshape(2, 16)
        labels = torch.full_like(tokens, -100)
        labels[0, 1:5] = tokens[0, 1:5]
        labels[1, 8:] = tokens[1, 8:]

        def gradients(size):
            model.zero_grad(set_to_none=True)
            total = 0
            for ids, targets in zip(tokens.split(size), labels.split(size)):
                inputs, _ = batch(iter([{"input_ids": ids, "labels": targets}]))
                total = total + model(**inputs).loss * targets.ne(-100).sum() / 12
            total.backward()
            return total.detach(), model.model.language_model.layers[-1].eh_proj.weight.grad

        torch.testing.assert_close(gradients(2), gradients(1), rtol=1e-4, atol=1e-7)

    def test_multirow_indexer_gradients(self) -> None:
        """Unequal supervision must not change KL gradients when two rows are batched."""
        self.config.text_config.mtp_weight = 0.1
        self.config.text_config.indexer_loss_coeff = 0.01
        self.config.text_config.kpool_layout = "absorbed"
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        batch = Glm5NextOmniBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=99, mtp=True,
            dataloader_context=DataLoaderParallelContext(cp_world_size=1, cp_rank=0),
        )
        tokens = torch.arange(1, 65).reshape(2, 32)
        labels = tokens.clone()
        labels[0, :-4] = -100
        labels[1, :-16] = -100

        def gradients(size):
            model.zero_grad(set_to_none=True)
            for ids, targets in zip(tokens.split(size), labels.split(size)):
                inputs, _ = batch(iter([{"input_ids": ids, "labels": targets}]))
                with aux_loss_scale_context():
                    loss = model(**inputs).loss
                    bind_aux_loss_scale(loss)
                    (loss * targets.ne(-100).sum() / 20).backward()
            return torch.cat([param.grad.flatten() for name, param in model.named_parameters()
                              if ".indexer." in name and param.grad is not None])

        reference = gradients(1)
        self.assertGreater(reference.norm().item(), 0)
        torch.testing.assert_close(gradients(2), reference, rtol=1e-4, atol=1e-10)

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

    def test_strided_multirow_moe(self) -> None:
        """A sequence slice can leave a gap between rows when TP runs without SP."""
        text = self.config.text_config
        text.use_grouped_experts = True
        text.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        states = torch.randn(2, 8, text.hidden_size, requires_grad=True)
        local = states[:, :4]
        self.assertFalse(local.is_contiguous())
        with patch(GroupedExpertsModule.__module__ + ".moe_token_unpermute", wraps=cpu_token_unpermute):
            for layer in model.model.language_model.layers[1:]:
                mlp = layer.mlp
                expected = mlp(local.contiguous())
                actual = mlp(local)
                torch.testing.assert_close(actual, expected)
                leaves = (states, mlp.gate.weight, mlp.experts.down_proj)
                torch.testing.assert_close(torch.autograd.grad(actual.sum(), leaves),
                                           torch.autograd.grad(expected.sum(), leaves))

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
        path = GroupedExpertsModule.__module__
        with patch(path + ".moe_token_unpermute", wraps=cpu_token_unpermute) as restore:
            for layer in layers[1:]:
                self.assertIsInstance(layer.mlp, Glm5NextTrainingMoE)
                self.assertIsInstance(layer.mlp.experts, GroupedExpertsModule)
                self.assertEqual(layer.mlp.experts.config.routing_weight_mode, "output")
                for dtype in (torch.float32, torch.bfloat16):
                    mlp = layer.mlp.to(dtype)
                    mlp.gate.float()
                    mlp.zero_grad(set_to_none=True)
                    hidden = torch.randn(1, 2, text.hidden_size, dtype=dtype, requires_grad=True)
                    _, weights, _ = mlp.gate(hidden)
                    self.assertEqual(weights.dtype, torch.float32)
                    result = mlp(hidden)
                    values, order, probabilities = restore.call_args.args
                    self.assertEqual(order.dtype, torch.int64)
                    self.assertEqual(values.dtype, dtype)
                    self.assertEqual(probabilities.dtype, dtype)
                    torch.testing.assert_close(probabilities, weights.to(dtype), rtol=0, atol=0)
                    # Reference casts at restoration, after the local or EP expert work.
                    reference = cpu_token_unpermute(values, order, weights.to(values.dtype))
                    reference = reference.view_as(hidden) + mlp.shared_experts(hidden)
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)
                    leaves = (mlp.gate.weight, mlp.experts.down_proj, hidden)
                    actual = torch.autograd.grad(result.sum(), leaves, retain_graph=True)
                    expected = torch.autograd.grad(reference.sum(), leaves)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertGreater(actual[0].norm(), 0)

    def test_tp_attention_layout(self) -> None:
        """Feature: KDA and absorbed KPool TP.
        Description: Prepare TP2 after construction and inspect the GLM checkpoint owners.
        Expectation: Gate outputs are local, QKV banks align and both KPool layers can bind.
        """
        self.config.text_config.mtp_weight = 0.1
        self.config.text_config.kpool_layout = "absorbed"
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=1, ep_size=1, tp_size=2),
                                module_replacement_requests=())
        context = build_module_context(setup, config=self.config, model_spec=MODEL_SPEC)
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        model, _ = prepare_model_components(model, context)
        layers = model.model.language_model.layers
        kda = layers[0].self_attn
        member = get_family_build_info(kda).resolved
        layout = FamilyShardingContext(("tp",), {"tp": 2, "cp": 1}, {})
        spec = member.family.sharding(module=kda, module_fqn="", member=member, context=layout)
        for name in ("forget_gate.A_log", "forget_gate.dt_bias", "forget_gate.f_b_proj.weight"):
            self.assertEqual(spec.params[name]["tp"], Shard(0))
        for name in ("conv1d.weight", "forget_gate.f_a_proj.weight"):
            self.assertEqual(spec.params[name]["tp"], Replicate())
        for layer in layers[1:]:
            self.assertTrue(callable(layer.self_attn.bind_parallel))
        self._check_kda_shards(kda, spec)

    @staticmethod
    def _check_kda_shards(kda, spec):
        """Slice real KDA parameters and sum the row-parallel outputs without a process group."""
        hidden = torch.randn(1, 16, kda.hidden_size, requires_grad=True)
        params = dict(kda.named_parameters())
        inputs = (hidden, *params.values())
        expected = kda(hidden)
        seed = torch.randn_like(expected)
        reference = torch.autograd.grad(expected, inputs, seed)
        for attr in ("num_heads", *spec.tp_divide_attrs):
            setattr(kda, attr, getattr(kda, attr) // 2)
        partials = []
        for rank in range(2):
            mesh = SimpleNamespace(get_local_rank=lambda r=rank: r)
            kda.bind_parallel(SimpleNamespace(mesh_binding=SimpleNamespace(axis_mesh=lambda _, m=mesh: m)))
            local = {}
            for name, param in params.items():
                placement = spec.params[name]["tp"]
                if isinstance(placement, Shard):
                    local[name] = param.chunk(2, dim=placement.dim)[rank]
            partials.append(torch.func.functional_call(kda, local, (hidden,)))
        actual = sum(partials)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, seed), reference, atol=1e-5, rtol=1e-4)

    def test_tp_text_mtp_receiver(self) -> None:
        """Feature: Indexed TP batch.
        Description: Reconstruct MTP on a receiver from only the standard broadcast fields.
        Expectation: Masked labels stay ignored and counts describe the full row.
        """
        batch = Glm5NextBatch(
            mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
            data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
            attention_mode="compressed", dataloader_context=DataLoaderParallelContext(tp_world_size=2, tp_rank=1),
        )
        received = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "shift_labels": torch.tensor([[2, -100, 4, 5]]),
                    "labels": torch.tensor([[2, 3, 4, 5]]), "cu_seq_lens": None}
        inputs = batch._build_runtime_inputs(received)
        torch.testing.assert_close(inputs["mtp_input_ids"], torch.tensor([[2, 3, 4, 0]]))
        torch.testing.assert_close(inputs["mtp_labels"], torch.tensor([[-100, 4, 5, -100]]))
        torch.testing.assert_close(inputs["mtp_counts"], torch.tensor([3, 2]))

    def test_tp_padding(self) -> None:
        """Feature: Global padding gradient.
        Description: Compare padding and a token with the same index on the other shard.
        Expectation: A nonzero padding vector survives forward and only its gradient is zero.
        """
        embedding = torch.nn.Embedding(8, 2, padding_idx=6)
        with torch.no_grad():
            embedding.weight.fill_(1)
        _mask_padding_gradient(embedding)
        output = embedding(torch.tensor([[2, 6]]))
        torch.testing.assert_close(output, torch.ones_like(output))
        output.sum().backward()
        torch.testing.assert_close(embedding.weight.grad[2], torch.ones(2))
        torch.testing.assert_close(embedding.weight.grad[6], torch.zeros(2))

    def test_tp_mtp_gradients(self) -> None:
        """Feature: Chunked MTP loss.
        Description: Simulate gathered logits with labels spanning shards and an ignored chunk.
        Expectation: Global CE and both local weight gradients match the unsharded calculation.
        """
        class ParallelHead(torch.nn.Linear):
            """Expose a local weight with a simulated TP output boundary."""

            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                """Combine logits from the two simulated vocabulary partitions.

                Args:
                    hidden: Shared prediction states.
                """
                return torch.cat((super().forward(hidden), self.peer(hidden)), dim=-1)

        head = ParallelHead(4, 4, bias=False)
        head.peer = torch.nn.Linear(4, 4, bias=False)
        hidden = torch.randn(1, 259, 4, requires_grad=True)
        labels = torch.full((1, 259), -100)
        labels[0, -3:] = torch.tensor([0, 4, 7])
        actual = _mtp_loss(head, hidden, labels, 8)
        expected = torch.nn.functional.cross_entropy(head(hidden)[0], labels[0], reduction="sum")
        torch.testing.assert_close(actual, expected)
        inputs = (hidden, head.weight, head.peer.weight)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    def test_mega_selection(self) -> None:
        """Keep the GLM parameters and routed top-k when promoting to CP2/EP2."""
        text = self.config.text_config
        text.use_grouped_experts = True
        text.n_routed_experts = 24
        text.num_experts_per_tok = 8
        ops.set_backends({"kda": "mega", "causal_conv1d": "ascendc"})
        text.mhc_backend = "mega"
        text.use_megamoe = True
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=2, ep_size=2, tp_size=1),
                                module_replacement_requests=())
        context = build_module_context(setup, config=self.config, model_spec=MODEL_SPEC)
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
            original = dict(model.named_parameters())
            model, _ = prepare_model_components(model, context)
        layers = model.model.language_model.layers
        self.assertIsInstance(layers[0].self_attn, CPGlmKimiDeltaAttentionModule)
        self.assertTrue(layers[0].self_attn.convolve_after_exchange)
        self.assertIsInstance(layers[0].ffn_hc, Glm5NextMegaHyperConnection)
        self.assertIsInstance(layers[1].mlp.experts, EPMegaGroupedExperts)
        self.assertEqual(layers[1].mlp.experts.config.top_k, text.num_experts_per_tok)
        self.assertEqual(layers[1].mlp.experts.config.routing_weight_mode, "output")
        self.assertEqual(set(original), set(dict(model.named_parameters())))
        for name, parameter in model.named_parameters():
            self.assertIs(parameter, original[name])

    def test_mega_kda_uses_public_op(self) -> None:
        """The GLM local core must pass the original projections and packed boundaries to OpSelect."""
        ops.set_backends({"kda": "mega"})
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        layer = model.model.language_model.layers[0].self_attn
        shape = (1, 16, layer.num_heads, layer.head_dim)
        operands = tuple(torch.randn(shape) for _ in range(4)) + (torch.randn(shape[:-1]),)
        info = PackedSequenceInfo((0, 5, 16), 0, 16)
        with patch("hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention.kda") as op:
            result = layer.run_local_core(operands, info)
        self.assertIs(result, op.return_value)
        op.assert_called_once_with(*operands, info=info, a_log=layer.A_log, dt_bias=layer.dt_bias,
                                   lower_bound=layer.lower_bound, chunk_size=layer.chunk_size)

    def test_mega_mhc_current_mix(self) -> None:
        """Feature: GLM mixing with the shifted MegaMHC training interface.
        Description: Make the shifted output distinct from the current weighted input.
        Expectation: The unused normalization gets a nonzero mix and only current coefficients receive gradients.
        """
        config = SimpleNamespace(hidden_size=8, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-5)
        module = Glm5NextMegaHyperConnection(hf.Glm5NextTextHyperConnection(config))
        residual = torch.randn(1, 3, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        pre = torch.rand(1, 3, 4, requires_grad=True)
        post, comb = torch.rand_like(pre), torch.rand(1, 3, 4, 4)
        shifted = torch.zeros(1, 3, 8, dtype=torch.bfloat16, requires_grad=True)
        with patch.dict("sys.modules", {"hyper_multicore.modules.mega_mhc.function": unittest.mock.Mock()}) as modules:
            kernel = modules["hyper_multicore.modules.mega_mhc.function"].hyper_mega_mhc
            kernel.return_value = (residual, pre, post, comb, shifted)
            result = module(torch.ones_like(shifted), residual, post, comb)
        torch.testing.assert_close(kernel.call_args.args[2], torch.full_like(post, 0.25))
        self.assertIs(result[0], residual)
        self.assertIs(result[1], post)
        self.assertIs(result[2], comb)
        expected = (residual.float() * pre.unsqueeze(-1)).sum(-2).bfloat16()
        torch.testing.assert_close(result[3], expected)
        result[3].float().sum().backward()
        torch.testing.assert_close(pre.grad, residual.detach().float().sum(-1))
        self.assertIsNone(shifted.grad)
        self.assertEqual(kernel.call_args.kwargs["norm_eps"], config.rms_norm_eps)
        self.assertEqual(kernel.call_args.kwargs["hc_eps"], config.hc_eps)

    def test_mega_moe_requires_grouped_experts(self) -> None:
        """Reject a contradictory top-level override instead of skipping the requested experts."""
        self.config.use_megamoe = True
        self.config.use_grouped_experts = False
        with torch.device("meta"), self.assertRaisesRegex(ValueError, "requires use_grouped_experts"):
            Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")

    def test_hybrid_plan(self) -> None:
        """Feature: Combined CP, TP, EP and SP.
        Description: Plan the actual eight-layer crop on a logical four-rank mesh.
        Expectation: HF sees complete CP-local embeddings and the head gathers SP tokens.
        """
        config = AutoConfig.from_pretrained(self.config_path, local_files_only=True)
        config.text_config.kpool_layout = "absorbed"
        options = SimpleNamespace(cp_size=2, tp_size=2, ep_size=2, sequence_parallel=True)
        setup = SimpleNamespace(mesh_context=options, module_replacement_requests=())
        context = build_module_context(setup, config=config, model_spec=MODEL_SPEC)
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(config, attn_implementation="eager")
            model, _ = prepare_model_components(model, context)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("cp", "tp"), rank_list=tuple(range(4)),
                                init_backend=False)
        layout = FamilyShardingContext(("cp", "tp"), {"cp": 2, "tp": 2, "ep": 2}, {}, sequence_parallel=True)
        overrides = MODEL_SPEC.sharding(model=model, context=layout)
        plan = ShardingPlanner(overrides).plan(model, mesh, **vars(options))
        embedding = plan.modules["model.language_model.embed_tokens"]
        split = plan.modules["model.language_model.sequence_input"]
        self.assertEqual(embedding.out_dst["output"]["tp"], Replicate())
        self.assertEqual(split.in_dst["input"], {"tp": Shard(1), "cp": Shard(1)})
        self.assertEqual(plan.modules["lm_head"].in_src["hidden_states"]["tp"], Shard(1))
        self.assertEqual(plan.modules["lm_head"].in_dst["hidden_states"]["tp"], Replicate())

    def test_sp_mtp_chunks(self) -> None:
        """Feature: Chunked sequence-parallel MTP.
        Description: Simulate a TP head gathering different tokens from each rank.
        Expectation: Uneven final chunks match full-row loss and gradients.
        """
        head = torch.nn.Linear(4, 4, bias=False)
        hidden = torch.randn(2, 259, 4, requires_grad=True)
        targets = torch.randint(8, (2, 518))
        targets[0, 130:310] = -100

        def gather(module, args, output):
            del module, args
            rows = torch.cat((output, -output), dim=1)
            return torch.cat((rows, rows.square()), dim=2)

        head.register_forward_hook(gather)
        actual = _mtp_loss(head, hidden, targets, 8)
        expected = torch.nn.functional.cross_entropy(head(hidden).transpose(1, 2), targets, reduction="sum")
        torch.testing.assert_close(actual, expected)
        inputs = (hidden, head.weight)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    def test_cp_tp_kda_convolution(self) -> None:
        """Feature: KDA convolution after Ulysses.
        Description: Compare all TP and CP head blocks against the original fused convolution.
        Expectation: Each Q/K/V bank uses its own global channel offset.
        """
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        source = model.model.language_model.layers[0].self_attn
        layer = CPGlmKimiDeltaAttentionModule(module=source)
        inputs = torch.randn(1, 8, layer.conv1d.weight.size(0))
        expected = layer._convolve_channels(inputs, None, layer.conv1d.weight, layer.conv1d.bias)
        layer.cp_size = 2
        for index in range(4):
            layer._tp_rank, layer.cp_rank = divmod(index, 2)
            banks = tuple(bank.chunk(4, -1)[index] for bank in inputs.chunk(3, -1))
            actual = layer._convolve_local_heads((*banks, None, None), None)
            for value, bank in zip(actual[:3], expected.chunk(3, -1)):
                torch.testing.assert_close(value, bank.chunk(4, -1)[index])

    def test_kda_cp_protocols(self) -> None:
        """Promote an HF-built local layer to each state protocol on a logical CP mesh."""
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=4, ep_size=1, tp_size=1),
                                module_replacement_requests=())
        for method in ("p2p", "allgather", "alltoallv", "recursive_doubling", "grouped_allgather_p2p"):
            with self.subTest(method=method):
                options = {"ulysses_degree": 2 if method == "allgather" else 1, "state_cp_method": method,
                           "allgather_group_size": 2 if method == "grouped_allgather_p2p" else 1,
                           "p2p_head_chunks": 2 if method == "p2p" else 1, "reuse_cp_state_on_recompute": True}
                self.config.text_config.kda_cp = options
                options["state_backend"] = "ascendc"
                context = build_module_context(setup, config=self.config, model_spec=MODEL_SPEC)
                model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
                weight = model.model.language_model.layers[0].self_attn.conv1d.weight
                model, _ = prepare_model_components(model, context)
                layer = model.model.language_model.layers[0].self_attn
                self.assertIsInstance(layer, CPGlmKimiDeltaAttentionModule)
                self.assertIs(layer.conv1d.weight, weight)
                self.assertFalse(layer.convolve_after_exchange)
                for key, value in options.items():
                    self.assertEqual(getattr(layer, key), value)

    def test_kda_cp_validation(self) -> None:
        """Check backend and layout constraints at promotion, once the CP degree is known."""
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=4, ep_size=1, tp_size=1),
                                module_replacement_requests=())
        for backend, options, error, message in (
            (None, {"state_cp_method": "p2p"}, NotImplementedError, "state CP requires"),
            ("ascendc", {"ulysses_degree": 3}, ValueError, "positive divisor"),
            ("ascendc", {"ulysses_degree": 1, "state_cp_method": "invalid"}, ValueError, "state_cp_method"),
        ):
            with self.subTest(options=options):
                self.config.text_config.kda_cp = options
                options["state_backend"] = backend
                context = build_module_context(setup, config=self.config, model_spec=MODEL_SPEC)
                with self.assertRaisesRegex(error, message):
                    model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
                    prepare_model_components(model, context)

    def test_kda_halo_convolution(self) -> None:
        """Compare TP-local QKV and gradients with full convolution across a CP boundary and document reset."""
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        layer = CPGlmKimiDeltaAttentionModule(module=model.model.language_model.layers[0].self_attn,
                                              ulysses_degree=1)
        layer.cp_size, layer.cp_rank = 2, 1
        layer.cp_context = SimpleNamespace(mesh=None)
        layer.key_dim = layer.value_dim = layer.key_dim // 2
        weight = layer.conv1d.weight
        width = weight.size(-1) - 1
        inputs = torch.randn(1, 16, weight.size(0), requires_grad=True)
        for offsets in (None, (0, 10, 16)):
            full = None if offsets is None else PackedSequenceInfo(offsets, 0, 16)
            local = None if offsets is None else PackedSequenceInfo(offsets, 8, 16)
            expected = layer._convolve_channels(inputs, full, weight, layer.conv1d.bias)[:, 8:]
            for rank in range(2):
                layer._tp_rank = rank
                banks = [bank.chunk(2, -1)[rank] for bank in inputs.chunk(3, -1)]
                history = torch.cat([bank[:, 8 - width:8] for bank in banks], dim=-1)
                with patch("hyper_parallel.components.modules.attention.linear_attention_utils.cp_convolution."
                           "_exchange_previous_rank_halo", return_value=history):
                    actual = torch.cat(layer._convolve_with_halo(tuple(bank[:, 8:] for bank in banks), local), dim=-1)
                reference = torch.cat([bank.chunk(2, -1)[rank] for bank in expected.chunk(3, -1)], dim=-1)
                torch.testing.assert_close(actual, reference)
                seed = torch.randn_like(reference)
                torch.testing.assert_close(torch.autograd.grad(actual, (inputs, weight), seed),
                                           torch.autograd.grad(reference, (inputs, weight), seed, retain_graph=True))

    def test_expanded_cp_selection(self) -> None:
        """Feature: GLM reference attention with CP.
        Description: Prepare the expanded trunk and MTP against a logical CP mesh.
        Expectation: Both retain the GLM projections and the GLM CP KL implementation.
        """
        self.config.text_config.mtp_weight = 0.1
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=2, ep_size=1, tp_size=1),
                                module_replacement_requests=())
        context = build_module_context(setup, config=self.config, model_spec=MODEL_SPEC)
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        model, _ = prepare_model_components(model, context)
        self.assertTrue(model.model.language_model.layers[0].self_attn.convolve_after_exchange)
        for layer in model.model.language_model.layers[1:]:
            self.assertIsInstance(layer.self_attn, CPGlmExpandedKPool)
            self.assertIs(type(layer.self_attn).compute_indexer_loss, CPGlmKPool.compute_indexer_loss)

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
        config = recipe.model.config.build(pretrained_model_name_or_path=str(self.config_path))
        self.assertEqual(config.model_type, "glm5_next")
        self.assertEqual(config.architectures, ["Glm5NextForConditionalGeneration"])
        self.assertEqual(config.text_config.num_hidden_layers, 8)
        self.assertEqual(config.text_config.hidden_size, 512)
        self.assertEqual(config.text_config.mtp_weight, 0.1)
        self.assertEqual(config.text_config.indexer_loss_coeff, 0.01)
        self.assertEqual(config.text_config.kpool_layout, "absorbed")
        self.assertFalse(config.text_config.use_cache)
        self.assertEqual(raw["ops"]["kda"], "ascendc")
        self.assertEqual(raw["ops"]["causal_conv1d"], "ascendc")
        self.assertEqual(config.text_config.mhc_backend, "cann")
        setup = SimpleNamespace(mesh_context=recipe.accelerator, module_replacement_requests=())
        context = build_module_context(setup, config=config, model_spec=MODEL_SPEC)
        layout = FamilyShardingContext(("cp", "ep"), {"cp": 2, "ep": 2}, {})
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(config, attn_implementation="eager")
            original = dict(model.named_parameters())
            routed = [m for m in model.modules() if isinstance(m, GroupedExpertsModule)]
            self.assertEqual(len(routed), 6)
            with self.assertRaisesRegex(ValueError, "GroupedExperts"):
                MODEL_SPEC.sharding(model=model, context=layout)
            model, _ = prepare_model_components(model, context)
        layers = model.model.language_model.layers
        self.assertEqual(len(layers), 9)  # Eight decoder layers and one MTP layer.
        self.assertEqual(sum(isinstance(layer.self_attn, CPGlmKimiDeltaAttentionModule) for layer in layers), 6)
        self.assertEqual(sum(isinstance(layer.self_attn, CPKPoolSparseAttentionModule) for layer in layers), 3)
        parallel = [m for m in model.modules() if isinstance(m, EPGroupedExperts)]
        self.assertEqual(len(parallel), 6)
        self.assertEqual(sum(isinstance(layer.mlp, Glm5NextTrainingMoE) for layer in layers), 6)
        self.assertEqual(layers[3].self_attn.indexer_loss_coeff, 0.01)
        self.assertIs(type(layers[3].self_attn), CPGlmKPool)
        self.assertIs(type(layers[-1].self_attn), CPGlmKPool)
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

    def test_post_init_preserves_adopted_experts(self) -> None:
        """Feature: Adoption of already initialized GLM5-Next experts.
        Description: Wrap the main and prediction experts before an outer HF initialization pass.
        Expectation: Existing expert parameters retain their identities and values.
        """
        text = self.config.text_config
        text.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        layers = model.model.language_model.layers
        expected = []
        for layer in (layers[1], layers[text.num_hidden_layers]):
            source = layer.mlp.experts
            layer.mlp = Glm5NextTrainingMoE(layer.mlp, text.num_hidden_layers)
            for name in ("gate_up_proj", "down_proj"):
                parameter = getattr(layer.mlp.experts, name)
                self.assertIs(parameter, getattr(source, name))
                expected.append((parameter, parameter.detach().clone()))
        model.post_init()
        for parameter, value in expected:
            torch.testing.assert_close(parameter, value, rtol=0, atol=0)

    def test_adopted_experts_use_model_initialization(self) -> None:
        """Feature: GLM5-Next initialization after expert adoption.
        Description: Materialize the main and prediction layers with a non-default standard deviation.
        Expectation: Both projections retain the model's distribution without a component reset.
        """
        text = self.config.text_config
        text.use_grouped_experts = True
        text.mtp_weight = 0.1
        text.initializer_range = 0.017
        with torch.device("meta"):
            model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager")
        model.to_empty(device="cpu")
        with patch.object(GroupedExpertsModule, "reset_parameters") as reset:
            _initialize_model_weights(model)
        reset.assert_not_called()
        layers = model.model.language_model.layers
        for layer in (layers[1], layers[text.num_hidden_layers]):
            experts = layer.mlp.experts
            self.assertIsInstance(experts, GroupedExpertsModule)
            for weight in (experts.gate_up_proj, experts.down_proj):
                self.assertAlmostEqual(weight.detach().float().std().item(), text.initializer_range, delta=0.001)
            indexer = layer.self_attn.indexer
            self.assertEqual(indexer.index_kpool_compress_ape.count_nonzero().item(), 0)
            gate = indexer.index_kpool_compress_gate
            torch.testing.assert_close(gate, torch.ones_like(gate))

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

    def test_mtp_gradient_across_prompt_only_shard(self) -> None:
        """Feature: Global MTP weighting under CP.
        Description: Hold prediction states fixed and replay Trainer masking on both ranks.
        Expectation: The prompt shard's only target contributes the same gradient as CP1.
        """
        self.config.text_config.mtp_weight = 0.1
        model = Glm5NextForConditionalGeneration.from_config(self.config, attn_implementation="eager").float()
        mtp = model.model.language_model.layers[-1]
        labels = torch.tensor([[-100, -100, -100, -100, -100, 8, 9, 10]])
        row = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 8, 9, 10]]), "labels": labels}
        hidden = torch.randn(1, 8, model.lm_head.in_features, requires_grad=True)
        reference = torch.nn.functional.cross_entropy(model.lm_head(hidden[:, 3:6]).squeeze(0), labels[0, 5:])
        group = object()
        mtp.self_attn.cp_context = SimpleNamespace(mesh=SimpleNamespace(get_group=lambda: group))
        contributions = []
        weighted = []

        def reduce_loss(value: torch.Tensor, op: str, mesh_group: object) -> torch.Tensor:
            """Simulate the differentiable CP sum in rank order.

            Args:
                value: Local summed MTP cross entropy.
                op: Reduction requested by the model.
                mesh_group: Process group supplied by the test.
            """
            # Rank 0 has zero Trainer weight. Rank 1 must backpropagate into both shards.
            self.assertEqual(op, "sum")
            self.assertIs(mesh_group, group)
            contributions.append(value)
            return sum(contributions)

        for rank, states in enumerate(hidden.chunk(2, dim=1)):
            batch = Glm5NextOmniBatch(
                mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=99, mtp=True,
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            inputs, loss_inputs = batch(iter([row]))
            count = count_loss_token(loss_inputs)["foundation_tokens"]
            self.assertEqual(count.item(), 3 * rank)
            with patch.object(mtp, "forward", return_value=states), patch(
                Glm5NextForConditionalGeneration.__module__ + ".differentiable_all_reduce", side_effect=reduce_loss
            ):
                output = model(**inputs)
            loss = ModelOutputLoss()(model_output=output, labels=inputs["labels"], valid_token_count=count)
            weighted.append(loss * count)
        lm = torch.nn.functional.cross_entropy(output.logits[:, :3].flatten(0, 1), labels[0, 5:])
        actual = sum(weighted) / 3
        torch.testing.assert_close(actual, lm + 0.1 * reference)
        grad, = torch.autograd.grad(actual, hidden)
        expected, = torch.autograd.grad(0.1 * reference, hidden)
        self.assertGreater(grad[:, 3].norm().item(), 0)
        torch.testing.assert_close(grad, expected)

    def test_mvbench_step_480_normalization(self) -> None:
        """Feature: Token-weighted GLM training with CP.
        Description: Replay the four text masks with equal query shards and uneven supervision.
        Expectation: LM and MTP weight targets equally and KL weights both halves of each row equally.
        """
        lengths = ((9, 38), (9, 60), (13, 22), (9, 22))
        attention = CPGlmKPool(config=self.config.text_config, layer_idx=1)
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
                    CPGlmKPool.__module__ + ".differentiable_all_reduce", return_value=terms[row, :, 2].sum()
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

    def test_omni_image_and_target_boundaries(self) -> None:
        """Feature: Omni CP ownership.
        Description: Cut through the first image and place the second image entirely on rank zero.
        Expectation: Ordinals preserve HF scatter order and causal supervision survives the cut.
        """
        ids = torch.tensor([[1, 9, 9, 9, 9, 2, 3, 4], [9, 9, 1, 2, 3, 4, 5, 6]])
        labels = ids.masked_fill(ids == 9, -100)
        expected = torch.tensor([[-100, -100, -100, -100, 2, 3, 4, -100], [-100, 1, 2, 3, 4, 5, 6, -100]])
        pixels = torch.arange(6)
        for rank, indices in enumerate(([0, 1, 2, 4, 5], [3])):
            batch = Glm5NextOmniBatch(
                mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=9, mtp=True,
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            inputs, loss = batch(iter([{"input_ids": ids, "labels": labels, "pixel_values": pixels}]))
            local = slice(4 * rank, 4 * rank + 4)
            torch.testing.assert_close(inputs["input_ids"], ids[:, local])
            torch.testing.assert_close(inputs["pixel_values"], pixels)
            torch.testing.assert_close(inputs["image_feature_indices"], torch.tensor(indices))
            torch.testing.assert_close(inputs["shift_labels"], expected[:, local])
            torch.testing.assert_close(loss["loss_mask"], expected[:, local].ne(-100))
            torch.testing.assert_close(inputs["mtp_counts"], torch.tensor([9, 9]))
            if rank == 0:
                torch.testing.assert_close(inputs["mtp_input_ids"][:, -1], ids[:, 4])
                torch.testing.assert_close(inputs["mtp_labels"][:, -1], labels[:, 5])

    def test_omni_empty_image_shard(self) -> None:
        """Feature: Image prompt on one CP rank.
        Description: Place all placeholders in the first half and supervise the token at the boundary.
        Expectation: The second rank receives no features and the global count includes every target.
        """
        ids = torch.tensor([[9, 9, 9, 9, 1, 2, 3, 4]])
        count = 0
        for rank in (0, 1):
            batch = Glm5NextOmniBatch(
                mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=9,
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            row = {"input_ids": ids, "labels": ids.masked_fill(ids == 9, -100), "pixel_values": torch.arange(4)}
            inputs, loss = batch(iter([row]))
            count += count_loss_token(loss)["foundation_tokens"].item()
            self.assertEqual(inputs["image_feature_indices"].numel(), 4 if rank == 0 else 0)
            self.assertNotIn("mtp_labels", inputs)
        self.assertEqual(count, 4)

    def test_omni_padding_and_empty_supervision(self) -> None:
        """Feature: GLM Omni right padding.
        Description: The sole target is the second shard's first next-token label.
        Expectation: Its MTP predecessor is preserved on the prompt-only shard.
        """
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0]])
        labels = torch.tensor([[-100, -100, -100, -100, -100, 6, -100, -100]])
        data = {"input_ids": ids, "labels": labels, "attention_mask": ids.ne(0),
                "cu_seq_lens": torch.tensor([0, 7, 8])}
        for rank in (0, 1):
            batch = Glm5NextOmniBatch(
                mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", image_token_id=9, mtp=True,
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank),
            )
            inputs, loss = batch(iter([data]))
            self.assertTrue(inputs["empty_lm_shard"])
            self.assertEqual(count_loss_token(loss)["foundation_tokens"].item(), rank)
            self.assertEqual(inputs["kl_valid_count"].item(), 7)
            self.assertEqual(inputs["kl_query_mask"].sum().item(), 4 - rank)
            self.assertEqual(inputs["mtp_labels"].ne(-100).sum().item(), 1 - rank)
            with self.assertRaisesRegex(ValueError, "packed documents"):
                batch(iter([dict(data, cu_seq_lens=torch.tensor([0, 3, 7, 8]))]))
            with self.assertRaisesRegex(ValueError, "right padding"):
                batch(iter([dict(data, attention_mask=ids.ne(2))]))

    def test_mtp_cp_boundaries(self) -> None:
        """Feature: CP target alignment.
        Description: Shift before CP, preserving supervision across ranks but never across rows.
        Expectation: Each shard keeps its global targets and token counts.
        """
        tokens = torch.arange(16).reshape(2, 8)
        labels = tokens + 1
        labels[1, 4] = -100
        expected = torch.tensor([[2, 3, 4, 5, 6, 7, 8, -100], [10, 11, 12, -100, 14, 15, 16, -100]])
        for rank, tp in ((0, 1), (1, 1), (0, 2), (1, 2)):
            batch = Glm5NextBatch(
                mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=99),
                data_config={"labels_are_shifted": True}, pp_shared_data=False, source_type="offline",
                attention_mode="compressed",
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank, tp_world_size=tp,
                                                              tp_source_rank=None),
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
