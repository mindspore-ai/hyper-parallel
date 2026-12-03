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


"""Native HF math, storage ownership, topology and loss-only model contracts."""

from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from hyper_parallel.components.losses.logits_chunked_cross_entropy import LogitsChunkedCausalLMLoss
from hyper_parallel.components.losses.native_projection_cross_entropy import (
    NativeProjectionCausalLMLoss,
    native_projection_cross_entropy,
)
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestNativeProjectionCrossEntropy(unittest.TestCase):
    """Exercise independent HF objectives and observable ownership guarantees."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_native_hf_loss_and_gradients(self) -> None:
        """Feature: native projection cross entropy.
        Description: Native hf loss and gradients.
        Expectation: Preserve head gradients, target shifting and upstream normalization."""
        for dtype in (torch.float32, torch.bfloat16):
            for shifted in (False, True):
                for normalizer in (None, 19):
                    with self.subTest(dtype=dtype, shifted=shifted, normalizer=normalizer):
                        torch.manual_seed(42)
                        hidden = torch.randn(2, 7, 8, dtype=dtype, requires_grad=True)
                        weight = torch.randn(17, 8, dtype=dtype, requires_grad=True)
                        candidate_hidden = hidden.detach().clone().requires_grad_(True)
                        candidate_weight = weight.detach().clone().requires_grad_(True)
                        labels = torch.randint(0, 17, (2, 7))
                        labels[0, 2] = -100
                        targets = labels if shifted else None
                        expected = ForCausalLMLoss(
                            functional.linear(hidden, weight),
                            labels,
                            17,
                            num_items_in_batch=normalizer,
                            shift_labels=targets,
                        )
                        actual = NativeProjectionCausalLMLoss(3).projection_loss(
                            candidate_hidden, candidate_weight, labels, targets, normalizer
                        )
                        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
                        (expected * 0.125).backward()
                        (actual * 0.125).backward()
                        torch.testing.assert_close(candidate_hidden.grad, hidden.grad, rtol=0, atol=0)
                        torch.testing.assert_close(candidate_weight.grad, weight.grad, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_private_storage_does_not_mutate_inputs(self) -> None:
        """Feature: native projection cross entropy.
        Description: Private storage does not mutate inputs.
        Expectation: Consuming private logits leaves caller hidden and weight values intact."""
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        hidden_before, weight_before = hidden.detach().clone(), weight.detach().clone()
        targets = torch.randint(0, 17, (2, 5))
        result = native_projection_cross_entropy(hidden, weight, targets, chunk_size=3)
        (result * -2).backward()
        self.assertEqual(result.dim(), 0)
        torch.testing.assert_close(hidden, hidden_before, rtol=0, atol=0)
        torch.testing.assert_close(weight, weight_before, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_ignored_only_matches_native_nan_and_zero_gradients(self) -> None:
        """Feature: native projection cross entropy.
        Description: Ignored only matches native nan and zero gradients.
        Expectation: Keep native empty-objective behavior instead of creating valid tokens."""
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        targets = torch.full((2, 5), -100)
        result = native_projection_cross_entropy(hidden, weight, targets, chunk_size=3)
        self.assertTrue(torch.isnan(result))
        result.backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden), rtol=0, atol=0)
        torch.testing.assert_close(weight.grad, torch.zeros_like(weight), rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_second_backward_is_explicitly_rejected(self) -> None:
        """Feature: native projection cross entropy.
        Description: Second backward is explicitly rejected.
        Expectation: A consumed private projection must not silently act as fresh logits."""
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        targets = torch.randint(0, 17, (2, 5))
        result = native_projection_cross_entropy(hidden, weight, targets, chunk_size=3)
        result.backward(retain_graph=True)
        with self.assertRaisesRegex(RuntimeError, "one backward per forward"):
            result.backward()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_invalid_boundaries_fail_before_projection(self) -> None:
        """Feature: native projection cross entropy.
        Description: Invalid boundaries fail before projection.
        Expectation: Reject malformed shapes, dtypes, workspace sizes and normalizers."""
        hidden = torch.randn(2, 5, 8)
        weight = torch.randn(17, 8)
        targets = torch.zeros(2, 5, dtype=torch.long)
        for chunk in (0, -1, True, 1.5):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                native_projection_cross_entropy(hidden, weight, targets, chunk_size=chunk)
        with self.assertRaisesRegex(ValueError, "targets must match"):
            native_projection_cross_entropy(hidden, weight, targets[:, :-1])
        with self.assertRaisesRegex(ValueError, "head weight"):
            native_projection_cross_entropy(hidden, weight[:, :-1], targets)
        with self.assertRaises(TypeError):
            native_projection_cross_entropy(hidden, weight.bfloat16(), targets)
        with self.assertRaises(TypeError):
            native_projection_cross_entropy(hidden, weight, targets.float())
        with self.assertRaisesRegex(ValueError, "constant scalar"):
            native_projection_cross_entropy(hidden, weight, targets, num_items_in_batch=torch.ones(2))
        with self.assertRaisesRegex(ValueError, "constant scalar"):
            native_projection_cross_entropy(
                hidden, weight, targets, num_items_in_batch=torch.ones((), requires_grad=True)
            )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_unsupported_topologies_and_families_fail_before_binding(self) -> None:
        """Feature: native projection cross entropy.
        Description: Unsupported topologies and families fail before binding.
        Expectation: An unsupported provider cannot silently use an unsharded local head."""
        model = SimpleNamespace(config=SimpleNamespace(model_type="not_registered", architectures=[]))
        loss_fn = NativeProjectionCausalLMLoss(3)
        for axis in ("tp_size", "cp_size", "pp_size"):
            setup = SimpleNamespace(mesh_context=SimpleNamespace(**{axis: 2}))
            with self.subTest(axis=axis), self.assertRaises(NotImplementedError):
                loss_fn.bind_model(model, setup)
        with self.assertRaises(NotImplementedError):
            loss_fn.bind_model(model, SimpleNamespace(mesh_context=SimpleNamespace(loss_parallel=True)))
        with self.assertRaisesRegex(ValueError, "must declare"):
            loss_fn.bind_model(model)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_llama_binding_preserves_native_inputs_inference_and_all_gradients(self) -> None:
        """Feature: native projection cross entropy.
        Description: Llama binding preserves native inputs inference and all gradients.
        Expectation: Verify the declared family route, tied parameters and every small-model gradient."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(42)
                config = LlamaConfig.from_dict(
                    {
                        "vocab_size": 31,
                        "hidden_size": 16,
                        "intermediate_size": 24,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "max_position_embeddings": 32,
                        "tie_word_embeddings": True,
                        "use_cache": False,
                        "_attn_implementation": "sdpa",
                    }
                )
                reference = LlamaForCausalLM(config).to(dtype=dtype)
                candidate = copy.deepcopy(reference)
                parameter_ids = {name: id(param) for name, param in candidate.named_parameters()}
                ids = torch.randint(0, 31, (2, 7))
                inference = reference(input_ids=ids).logits.detach().clone()
                LogitsChunkedCausalLMLoss(3).bind_model(reference)
                loss_fn = NativeProjectionCausalLMLoss(3)
                loss_fn.bind_model(candidate)
                loss_fn.bind_model(candidate)
                self.assertFalse(hasattr(loss_fn, "prepare_model_inputs"))
                self.assertIs(candidate.lm_head.weight, candidate.model.embed_tokens.weight)
                self.assertEqual(parameter_ids, {name: id(param) for name, param in candidate.named_parameters()})
                torch.testing.assert_close(candidate(input_ids=ids).logits, inference, rtol=0, atol=0)
                for shifted in (False, True):
                    reference.zero_grad(set_to_none=True)
                    candidate.zero_grad(set_to_none=True)
                    inputs = {"input_ids": ids, "labels": ids.clone(), "use_cache": False}
                    if shifted:
                        inputs["shift_labels"] = torch.randint(0, 31, (2, 7))
                    original_fields = set(inputs)
                    expected, actual = reference(**inputs), candidate(**inputs)
                    self.assertEqual(set(inputs), original_fields)
                    self.assertIsNone(actual.logits)
                    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
                    expected.loss.backward()
                    actual.loss.backward()
                    for (name, source), (target_name, target) in zip(
                        reference.named_parameters(), candidate.named_parameters()
                    ):
                        self.assertEqual(name, target_name)
                        torch.testing.assert_close(target.grad, source.grad, rtol=0, atol=0)
                torch.testing.assert_close(candidate(input_ids=ids).logits, inference, rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, "another objective"):
                    NativeProjectionCausalLMLoss(3).bind_model(candidate)
                with self.assertRaisesRegex(ValueError, "KV cache"):
                    candidate(input_ids=ids, labels=ids, use_cache=True)
