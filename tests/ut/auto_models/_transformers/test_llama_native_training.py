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

"""HF execution, ownership and inference contracts for native-boundary Llama."""
import copy
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from hyper_parallel.models.llama.adapter import native_training
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestLlamaNativeTraining(unittest.TestCase):
    """Validate optional execution against an independent unmodified HF model."""

    @staticmethod
    def _pair(*, rematerialize_up: bool = False, rotary_layout: bool = False, retain_up_layers: int = 0) -> tuple:
        torch.manual_seed(42)
        config = LlamaConfig.from_dict(
            {
                "vocab_size": 97,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "tie_word_embeddings": True,
                "attention_dropout": 0.0,
            }
        )
        config._attn_implementation = "sdpa"
        reference = LlamaForCausalLM(config)
        candidate = copy.deepcopy(reference)
        identities = {name: id(parameter) for (name, parameter) in candidate.named_parameters()}
        with patch.object(
            native_training, "configure_attention_checkpoint_cache", side_effect=lambda model, count: model
        ):
            native_training.configure_native_training(
                candidate,
                rematerialize_up=rematerialize_up,
                rotary_layout=rotary_layout,
                retain_up_layers=retain_up_layers,
            )
        actual = {name: id(parameter) for (name, parameter) in candidate.named_parameters()}
        if identities != actual:
            raise AssertionError(f"Parameter identities changed: before={identities}, after={actual}")
        return (reference, candidate)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_training_logits_and_all_parameter_gradients(self) -> None:
        """Feature: llama native training.
        Description: Training logits and all parameter gradients.
        Expectation: Training retains tied weights, logits and all source optimizer matrices."""
        (reference, candidate) = self._pair()
        reference.train()
        candidate.train()
        tokens = torch.randint(0, 97, (2, 7))
        expected = reference(input_ids=tokens, labels=tokens, use_cache=False)
        actual = candidate(input_ids=tokens, labels=tokens, use_cache=False)
        torch.testing.assert_close(
            actual.logits, expected.logits, rtol=0, atol=0, msg=f"actual={actual.logits}, expected={expected.logits}"
        )
        actual.loss.backward()
        expected.loss.backward()
        self.assertIs(
            candidate.lm_head.weight,
            candidate.model.embed_tokens.weight,
            msg=f"head={id(candidate.lm_head.weight)}, embedding={id(candidate.model.embed_tokens.weight)}",
        )
        (left, right) = (dict(candidate.named_parameters()), dict(reference.named_parameters()))
        self.assertEqual(set(left), set(right), msg=f"actual={set(left)}, expected={set(right)}")
        for name, parameter in left.items():
            torch.testing.assert_close(
                parameter.grad,
                right[name].grad,
                rtol=0,
                atol=0,
                msg=f"{name}: actual={parameter.grad}, expected={right[name].grad}",
            )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_inference_mode_and_cache_continuation(self) -> None:
        """Feature: llama native training.
        Description: Inference mode and cache continuation.
        Expectation: Inference-mode tensors need no version counter and native KV cache remains usable."""
        (reference, candidate) = self._pair()
        reference.eval()
        candidate.eval()
        tokens = torch.randint(0, 97, (2, 7))
        with torch.inference_mode():
            expected = reference(input_ids=tokens, use_cache=True)
            actual = candidate(input_ids=tokens, use_cache=True)
            torch.testing.assert_close(
                actual.logits,
                expected.logits,
                rtol=0,
                atol=0,
                msg=f"actual={actual.logits}, expected={expected.logits}",
            )
            expected_next = reference(input_ids=tokens[:, :1], past_key_values=expected.past_key_values, use_cache=True)
            actual_next = candidate(input_ids=tokens[:, :1], past_key_values=actual.past_key_values, use_cache=True)
        torch.testing.assert_close(
            actual_next.logits,
            expected_next.logits,
            rtol=0,
            atol=0,
            msg=f"actual={actual_next.logits}, expected={expected_next.logits}",
        )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_padding_mask_retains_source_attention(self) -> None:
        """Feature: llama native training.
        Description: Padding mask retains source attention.
        Expectation: Masked training delegates attention to HF rather than assuming pure causal input."""
        (reference, candidate) = self._pair()
        tokens = torch.randint(0, 97, (2, 7))
        mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
        expected = reference(input_ids=tokens, attention_mask=mask, use_cache=False).logits
        actual = candidate(input_ids=tokens, attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"actual={actual}, expected={expected}")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_native_keyword_arguments(self) -> None:
        """Feature: llama native training.
        Description: Native keyword arguments.
        Expectation: Rewritten forwards retain HF RMSNorm and MLP keyword argument names."""
        reference, candidate = self._pair()
        hidden = torch.randn(2, 7, 64)
        expected = reference.model.layers[0].input_layernorm(hidden_states=hidden)
        actual = candidate.model.layers[0].input_layernorm(hidden_states=hidden)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected = reference.model.layers[0].mlp(x=hidden)
        actual = candidate.model.layers[0].mlp(x=hidden)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_rematerialized_training_gradients(self) -> None:
        """Feature: llama native training.
        Description: Rematerialized training gradients.
        Expectation: Optional activation storage retains all HF parameter and input gradients."""
        reference, candidate = self._pair(rematerialize_up=True, rotary_layout=True)
        tokens = torch.randint(0, 97, (2, 7))
        expected = reference(input_ids=tokens, labels=tokens, use_cache=False)
        actual = candidate(input_ids=tokens, labels=tokens, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        actual.loss.backward()
        expected.loss.backward()
        oracle = dict(reference.named_parameters())
        for name, parameter in candidate.named_parameters():
            torch.testing.assert_close(parameter.grad, oracle[name].grad, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_lazy_projection_bias_cache_and_mutation(self) -> None:
        """Feature: llama native training.
        Description: Lazy projection bias cache and mutation.
        Expectation: One reconstruction preserves bias and refuses mutated source tensors."""
        projection = torch.nn.Linear(5, 7, bias=True)
        hidden = torch.randn(2, 3, 5)
        lazy = native_training._LazyUpProjection(hidden, projection)
        expected = projection(hidden)
        actual = lazy()
        self.assertIs(actual, lazy(), msg="Projection should be reconstructed once")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with torch.no_grad():
            hidden.add_(1)
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            lazy()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_storage_options_cannot_change_after_rewriting(self) -> None:
        """Feature: llama native training.
        Description: Storage options cannot change after rewriting.
        Expectation: A repeated configure call cannot silently retain stale storage closures."""
        _, candidate = self._pair(rematerialize_up=True)
        with self.assertRaisesRegex(ValueError, "cannot change"):
            native_training.configure_native_training(candidate, rematerialize_up=False)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_partial_up_retention_matches_native(self) -> None:
        """Feature: selective activation retention.
        Description: Retain a suffix while rebuilding the preceding up projection.
        Expectation: Full logits and all parameter gradients equal native HF.
        """
        reference, candidate = self._pair(rematerialize_up=True, retain_up_layers=1)
        tokens = torch.randint(0, 97, (2, 7))
        expected = reference(input_ids=tokens, labels=tokens, use_cache=False)
        actual = candidate(input_ids=tokens, labels=tokens, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        expected.loss.backward()
        actual.loss.backward()
        for (name, param), (other_name, other_param) in zip(reference.named_parameters(), candidate.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(param.grad, other_param.grad, rtol=0, atol=0)
