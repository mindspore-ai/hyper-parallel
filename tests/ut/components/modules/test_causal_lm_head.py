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
"""Independent terminal-family, router objective and HF orchestration parity."""
# Transformers @strict generates keyword configuration constructors at runtime.
# pylint: disable=unexpected-keyword-arg

import copy
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config

from hyper_parallel.components.modules.common.causal_lm_head import (
    CausalLMHead, CausalLMHeadModule, frozen_projection_weight,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.quantizers.base import WeightQuantizationContext
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from tests.ut.auto_models.models.deepseek_v41.test_dspark import _batch, _build, _small_config
from tests.ut.components.modules.test_grouped_output_projection import _inject_cpu_ops
from tests.ut.components.quantization.test_mxfp8_memory import PreparedWeight


class TestCausalLMHead(unittest.TestCase):
    """Verify full logits, chunked gradients and source ownership."""

    def test_rejects_invalid_dimensions_bias_and_source_overrides(self) -> None:
        """Only new heads accept dimensions, and both construction paths require a bias-free projection."""
        with self.assertRaisesRegex(ValueError, "in_features must be a positive integer"):
            CausalLMHead(0, 8)
        with self.assertRaisesRegex(ValueError, "bias-free Linear"):
            CausalLMHead(4, 8, bias=True)
        with self.assertRaisesRegex(TypeError, "only used to construct a new layer"):
            CausalLMHead(4, 8, module=nn.Linear(4, 8, bias=False))
        with self.assertRaisesRegex(ValueError, "bias-free Linear source"):
            CausalLMHead(module=nn.Linear(4, 8))

    def test_qwen3_lm_head_policy(self) -> None:
        """Feature: Qwen3 vocabulary projection selection.
        Description: Match only the untied head and exercise sliced logits with CPU operator doubles.
        Expectation: Both formats preserve dense logits and gradients, and reject tied weights.
        """
        config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, use_cache=False,
            tie_word_embeddings=False, attn_implementation="eager",
        )
        reference = Qwen3ForCausalLM(copy.deepcopy(config)).bfloat16().eval()
        self.assertIsNone(reference.lm_head.strategy)
        tokens = torch.arange(16).reshape(1, -1)
        expected = reference(tokens, logits_to_keep=4).logits
        expected_grad, = torch.autograd.grad(expected.float().sum(), reference.lm_head.weight)
        factory = "hyper_parallel.components.quantization.functional.linear_strategy_factory."
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt), patch(factory + "validate_npu_runtime"), \
                    patch(factory + "validate_hifloat8_runtime"):
                context = {"low_precision": LowPrecisionConfig(enabled=True, linear=[
                    {"match": "lm_head", "weight_format": fmt, "act_format": fmt},
                ])}
                model = Qwen3ForCausalLM(copy.deepcopy(config), context=context).bfloat16().eval()
                prepare_model_components(model, context)
                model.load_state_dict(reference.state_dict(), strict=True)
                self.assertIs(type(model.model.layers[0].self_attn.q_proj), nn.Linear)
                _inject_cpu_ops(model.lm_head, fmt)
                quantizer = model.lm_head.quantized_parameter_specs()[0][1]
                prepared = PreparedWeight.apply(model.lm_head.weight, quantizer)
                actual = torch.func.functional_call(
                    model, {"lm_head.weight": prepared}, (tokens,), {"logits_to_keep": 4},
                ).logits
                self.assertEqual(actual.shape, (1, 4, 64))
                torch.testing.assert_close(actual, expected)
                actual_grad, = torch.autograd.grad(actual.float().sum(), model.lm_head.weight)
                torch.testing.assert_close(actual_grad, expected_grad)
                tied = copy.deepcopy(config)
                tied.tie_word_embeddings = True
                with self.assertRaisesRegex(ValueError, "tied input embeddings"):
                    Qwen3ForCausalLM(tied, context=context)

    def test_legacy_config_constructor(self) -> None:
        """Feature: Direct model-owned LM head construction.
        Description: Use the config constructor called by the Qwen4 text and vision models.
        Expectation: The bias-free head preserves the original parameter path and dense logits.
        """
        head = CausalLMHeadModule(config=SimpleNamespace(hidden_size=8, vocab_size=19))
        self.assertEqual(tuple(head.state_dict()), ("weight",))
        self.assertIsNone(head.strategy)
        hidden = torch.randn(2, 3, 8)
        torch.testing.assert_close(head(hidden), hidden @ head.weight.T)

    def test_head_preserves_weight_and_matches_dense_ce(self) -> None:
        """Feature: Terminal projection family.
        Description: Adopt a source weight and compute masked, pre-shifted CE in small chunks.
        Expectation: Loss and all input/weight gradients match the independent dense expression.
        """
        source = nn.Linear(8, 19, bias=False)
        target = CausalLMHead(module=source)
        self.assertIs(source.weight, target.weight)
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        labels = torch.randint(19, (2, 5))
        mask = torch.ones_like(labels, dtype=torch.bool)
        mask[0, 0] = False
        dense = F.cross_entropy(
            # Torch exposes this runtime callable through a native or generated descriptor.
            F.linear(hidden, source.weight).flatten(0, 1),  # pylint: disable=not-callable
            labels.masked_fill(~mask, -100).flatten(),
            reduction="sum",
        )
        expected = torch.autograd.grad(dense, (hidden, source.weight))
        result = target(hidden, targets=labels, loss_mask=mask, chunk_size=2)
        actual = torch.autograd.grad(result.loss_sum, (hidden, target.weight))
        torch.testing.assert_close(result.loss_sum, dense)
        self.assertEqual(result.valid_token_count.item(), 9)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(target(input=hidden), source(hidden), rtol=0, atol=0)

    def test_low_precision_logits(self) -> None:
        """Feature: Direct low-precision vocabulary projection.
        Description: Use identity arithmetic for both strategies with a three-dimensional input.
        Expectation: Logits and gradients match dense Linear and chunked CE is rejected.
        """
        config = SimpleNamespace(hidden_size=32, vocab_size=64)
        factory = "hyper_parallel.components.quantization.functional.linear_strategy_factory."
        for fmt in ("mxfp8", "hif8"):
            policy = LowPrecisionConfig(enabled=True, linear=[{
                "match": "lm_head", "weight_format": fmt, "act_format": fmt,
            }])
            with self.subTest(fmt=fmt), patch(factory + "validate_npu_runtime"), \
                    patch(factory + "validate_hifloat8_runtime"):
                head = CausalLMHead(
                    model_config=config, module_fqn="lm_head", context={"low_precision": policy},
                ).bfloat16()
                self.assertEqual(get_family_build_info(head).resolved.family.name, "causal_lm_head")
                self.assertEqual(tuple(head.state_dict()), ("weight",))
                self.assertFalse(head.supports_chunked_cross_entropy)
                _inject_cpu_ops(head, fmt)
                name, quantizer, direction = head.quantized_parameter_specs()[0]
                self.assertEqual((name, direction), ("weight", "row"))
                hidden = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
                prepared = PreparedWeight.apply(head.weight, quantizer)
                logits = torch.func.functional_call(head, {"weight": prepared}, (hidden,))
                reference = F.linear(hidden, head.weight)  # pylint: disable=not-callable
                torch.testing.assert_close(logits, reference)
                grad = torch.randn_like(logits)
                actual = torch.autograd.grad(logits, (hidden, head.weight), grad)
                expected = torch.autograd.grad(reference, (hidden, head.weight), grad)
                for left, right in zip(actual, expected):
                    torch.testing.assert_close(left, right)
                snapshot = frozen_projection_weight(prepared)
                self.assertFalse(snapshot.requires_grad)
                self.assertNotEqual(snapshot.row_data.data_ptr(), prepared.row_data.data_ptr())
                torch.testing.assert_close(head.project(hidden, snapshot), reference)
                with self.assertRaisesRegex(ValueError, "Chunk Loss.*lm_head"):
                    head(hidden, targets=torch.zeros((2, 16), dtype=torch.long))

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_tied_head_precision(self, probe) -> None:
        """Feature: Shared input and vocabulary weights.
        Description: Match another projection and then target the tied head.
        Expectation: Only a low-precision tied head is rejected.
        """
        del probe
        config = SimpleNamespace(hidden_size=32, vocab_size=64, tie_word_embeddings=True)
        context = {"low_precision": LowPrecisionConfig(enabled=True, linear=[{"match": "lm_head"}])}
        plain = CausalLMHead(model_config=config, module_fqn="other", context=context)
        self.assertEqual(plain.quantized_parameter_specs(), ())
        self.assertTrue(plain.supports_chunked_cross_entropy)
        with self.assertRaisesRegex(ValueError, "tied input embeddings"):
            CausalLMHead(model_config=config, module_fqn="lm_head", context=context)

    def test_dspark_frozen_head(self) -> None:
        """Feature: Reuse the quantized vocabulary projection for draft chunks.
        Description: Simulate two rank payloads and replay the draft checkpoint with identity arithmetic.
        Expectation: One gather serves all chunks and only the drafter receives gradients.
        """
        config = _small_config()
        config.vocab_size = 128
        draft, reference = _build(config)
        ids, labels, targets, embeds = _batch(config)
        draft.bfloat16()
        draft.confidence_head.float()
        reference.bfloat16()
        targets = [tensor.bfloat16() for tensor in targets]
        embeds = embeds.bfloat16()
        expected, _ = draft(targets, ids, labels, embeds, reference)
        expected_grad, = torch.autograd.grad(expected, draft.main_proj.weight)
        factory = "hyper_parallel.components.quantization.functional.linear_strategy_factory."
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt), patch(factory + "validate_npu_runtime"), \
                    patch(factory + "validate_hifloat8_runtime"):
                policy = LowPrecisionConfig(enabled=True, linear=[{
                    "match": "lm_head", "weight_format": fmt, "act_format": fmt,
                }])
                head = CausalLMHead(model_config=config, module_fqn="lm_head", context={"low_precision": policy})
                _inject_cpu_ops(head, fmt)
                quantizer = head.quantized_parameter_specs()[0][1]
                parts = [quantizer.quantize(w.detach(), rowwise=True, colwise=True)
                         for w in reference.weight.chunk(2)]
                group = object()
                shape, padded = tuple(reference.weight.shape), tuple(parts[0].shape)
                head.weight = nn.Parameter(parts[0])
                head.weight.weight_quantization_context = WeightQuantizationContext(shape, padded, 2, group)
                geometry = FSDPGatherContext(shape, padded, world_size=2, reshard_after_forward=False)
                peer, _ = parts[1].fsdp_pre_all_gather(geometry)

                def gather(output, local, *, group):
                    del group
                    output.copy_(torch.cat((local, peer)))

                replay = partial(checkpoint, use_reentrant=False, preserve_rng_state=False)
                draft.zero_grad(set_to_none=True)
                with patch("hyper_parallel.components.modules.common.causal_lm_head.dist.all_gather_into_tensor",
                           side_effect=gather) as collective, \
                        patch("torch.utils.checkpoint.DefaultDeviceType.get_device_type", return_value="cpu"), \
                        patch.object(draft.chunk_loss, "forward", partial(replay, draft.chunk_loss.forward)), \
                        patch.object(head.strategy, "wgrad", wraps=head.strategy.wgrad) as wgrad:
                    loss, _ = draft(targets, ids, labels, embeds, head)
                    loss.backward()
                    collective.assert_called_once()
                    self.assertIs(collective.call_args.kwargs["group"], group)
                    wgrad.assert_not_called()
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(draft.main_proj.weight.grad, expected_grad)
                self.assertIsNone(head.weight.grad)
