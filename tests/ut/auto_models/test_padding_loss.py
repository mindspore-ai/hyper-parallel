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
"""Padding and independent loss-mask regressions at model boundaries."""

import copy
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMLoss
from hyper_parallel.models.qwen3_moe.adapter.runtime.chunked_loss import _assemble_qwen3_moe_chunk_loss
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token


class TestPaddingLoss(unittest.TestCase):
    """Preserve separate token-validity and supervision contracts."""

    def test_default_model_loss_masks_before_causal_alignment(self) -> None:
        """Feature: ModelOutputLoss agrees with Trainer token accounting.

        Description: Run real Qwen3 with raw/aligned labels and an independent mask.
        Expectation: Dense masked CE, gradients and valid counts agree without mutating inputs.
        """
        config = Qwen3Config.from_dict({
            "vocab_size": 19, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "use_cache": False,
        })
        config._attn_implementation = "eager"
        input_ids = torch.tensor([[1, 2, 3, 4]])
        targets = torch.tensor([[2, 3, 4, 5]])
        mask = torch.tensor([[1, 0, 1, 1]])
        for shifted in (False, True):
            with self.subTest(shifted=shifted):
                model = Qwen3ForCausalLM(config)
                reference = copy.deepcopy(model)
                loss_inputs = {"labels": targets, "loss_mask": mask}
                model_inputs = {"input_ids": input_ids, "labels": targets}
                if shifted:
                    loss_inputs["shift_labels"] = targets
                    model_inputs["shift_labels"] = targets
                prepared = ModelOutputLoss().prepare_model_inputs(model_inputs, loss_inputs)
                actual = model(**prepared).loss
                expected_targets = targets.masked_fill(mask.eq(0), -100)
                if not shifted:
                    expected_targets = F.pad(expected_targets[..., 1:], (0, 1), value=-100)
                logits = reference(input_ids=input_ids).logits
                expected = F.cross_entropy(logits.flatten(0, 1).float(), expected_targets.flatten())
                torch.testing.assert_close(actual, expected)
                actual.backward()
                expected.backward()
                for parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, reference_parameter.grad)
                self.assertEqual(count_loss_token(loss_inputs)["foundation_tokens"], expected_targets.ne(-100).sum())
                torch.testing.assert_close(targets, torch.tensor([[2, 3, 4, 5]]), rtol=0, atol=0)
                self.assertIs(prepared["input_ids"], input_ids)

    def test_qwen_chunk_adapter_receives_only_its_declared_padding_argument(self) -> None:
        """Feature: Model-owned routing metadata at the loss preparation boundary.

        Description: Bind Qwen3-MoE and forward a dense causal mask with real-token metadata.
        Expectation: The adapter gets the local padding mask without leaking canonical data fields.
        """
        config = Qwen3MoeConfig.from_dict({
            "vocab_size": 19, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "use_cache": False,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
            "output_router_logits": True,
        })
        config._attn_implementation = "eager"
        model = Qwen3MoeForCausalLM(config)
        loss_fn = ChunkedCausalLMLoss(chunk_size=2)
        loss_fn.bind_model(model)
        targets = torch.tensor([[-100, 3, 4, -100]])
        valid = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
        model_inputs = {"input_ids": torch.tensor([[1, 2, 3, 0]]), "labels": targets,
                        "attention_mask": torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()}
        loss_inputs = {"shift_labels": targets, "token_mask": valid}
        prepared = loss_fn.prepare_model_inputs(model_inputs, loss_inputs)
        self.assertIs(prepared["router_attention_mask"], valid)
        self.assertNotIn("token_mask", prepared)
        output = model(**prepared)
        self.assertTrue(bool(output.aux_loss.isfinite()), f"invalid aux loss: {output.aux_loss}")
        self.assertIsNone(output.logits)
        default_inputs = ModelOutputLoss().prepare_model_inputs(model_inputs, loss_inputs)
        self.assertNotIn("router_attention_mask", default_inputs)

    def test_router_aux_uses_token_validity_not_attention_edges_or_supervision(self) -> None:
        """Feature: Qwen3-MoE chunk loss padding-aware auxiliary objective.

        Description: Supply dense/packed attention with an independent real-token mask.
        Expectation: Prompt tokens count, padding does not; empty shards stay finite.
        """
        torch.manual_seed(13)
        hidden = torch.randn(1, 4, 5, requires_grad=True)
        router_logits = torch.randn(4, 3, requires_grad=True)
        model = SimpleNamespace(lm_head=torch.nn.Linear(5, 7, bias=False), num_experts=3,
                                num_experts_per_tok=2, router_aux_loss_coef=0.01)
        outputs = SimpleNamespace(last_hidden_state=hidden, router_logits=(router_logits,))
        targets = torch.tensor([[-100, -100, 3, -100]])
        valid = torch.tensor([[True, True, True, False]])
        probabilities = router_logits[:3].softmax(-1)
        assignments = F.one_hot(  # pylint: disable=not-callable
            probabilities.topk(2, dim=-1).indices, 3).float().sum(1).mean(0)
        expected = 3 * (assignments * probabilities.mean(0)).sum()
        for attention_mask in (None, torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()):
            output = _assemble_qwen3_moe_chunk_loss(model, outputs, targets, None, 2, -100,
                                                  attention_mask, True, valid)
            torch.testing.assert_close(output.aux_loss, expected)
            self.assertEqual(int(output.valid_token_count), 1)
        actual_grad = torch.autograd.grad(output.aux_loss, router_logits, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, router_logits)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        empty = _assemble_qwen3_moe_chunk_loss(model, outputs, targets, None, 2, -100,
                                             None, True, torch.zeros_like(valid))
        torch.testing.assert_close(empty.aux_loss, torch.zeros_like(empty.aux_loss), rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(empty.aux_loss, router_logits)[0],
                                   torch.zeros_like(router_logits), rtol=0, atol=0)
