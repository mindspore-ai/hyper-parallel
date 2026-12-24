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
"""Check the shared Qwen3.5 chunked objective and multimodal forwarding."""

from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn
from torch.nn import functional

from hyper_parallel.models.qwen3_5.components.chunk_loss import bind_chunk_loss


class _Backbone(nn.Module):
    def forward(self, hidden, use_cache, output_router_logits=False, past_key_values=None):
        if use_cache or past_key_values is not None:
            raise AssertionError("Unexpected cache in training")
        router = (hidden.flatten(0, 1)[:, :2],) if output_router_logits else None
        return SimpleNamespace(last_hidden_state=hidden, router_logits=router)


class _Model(nn.Module):
    """Minimal causal-LM shell exposing the attributes used by chunked loss."""

    def __init__(self, kind):
        super().__init__()
        self.config = SimpleNamespace(model_type=kind, text_config=SimpleNamespace(), output_router_logits=True)
        self.model = _Backbone()
        self.lm_head = nn.Linear(4, 7, bias=False)
        self.num_experts = 2
        self.num_experts_per_tok = 1
        self.router_aux_loss_coef = 0.01

    def forward(self, **kwargs):
        return kwargs


class TestChunkLoss(TestCase):
    """Exercise masks, CP-local labels and router behavior without a process group."""

    def test_masked_loss_and_gradients(self) -> None:
        """Pre-shifted labels keep their positions across chunks and independent rows."""
        targets = torch.tensor([[2, 3, -100], [4, 1, 0]])
        mask = torch.tensor([[True, False, True], [True, True, True]])
        for kind in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe_text"):
            with self.subTest(kind=kind):
                model = _Model(kind)
                bind_chunk_loss(model)
                bound = model.forward
                bind_chunk_loss(model)
                self.assertIs(model.forward, bound)
                hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).div(24).requires_grad_()
                extra = {"labels": targets} if kind == "qwen3_5" else {}
                output = model(hidden=hidden, chunk_loss_targets=targets, chunk_loss_mask=mask,
                               chunk_loss_chunk_size=2, chunk_loss_ignore_index=-100, **extra)
                expected = functional.cross_entropy(
                    model.lm_head(hidden).flatten(0, 1), targets.masked_fill(~mask, -100).flatten(), reduction="sum",
                )
                self.assertEqual(output.valid_token_count.item(), 4)
                torch.testing.assert_close(output.loss_sum, expected)
                params = (hidden, model.lm_head.weight)
                torch.testing.assert_close(torch.autograd.grad(output.loss_sum, params),
                                           torch.autograd.grad(expected, params))
                if kind == "qwen3_5_moe_text":
                    self.assertIsNotNone(output.aux_loss)
                    self.assertEqual(output.aux_loss_coef, 0.01)
                else:
                    self.assertIsNone(output.aux_loss)

    def test_parallel_wrappers_receive_visual_inputs_first(self) -> None:
        """CP and Encoder-CP must finish visual processing before the loss consumes targets."""
        model = _Model("qwen3_5")
        bind_chunk_loss(model)
        self.assertEqual(model(input_ids=1), {"input_ids": 1})
        for field in ("vlm_cp_inputs", "encoder_parallel_plan"):
            inputs = {field: object(), "chunk_loss_targets": object()}
            self.assertEqual(model(**inputs), inputs)
        with self.assertRaisesRegex(NotImplementedError, "router"):
            model(chunk_loss_targets=torch.zeros(1, 1, dtype=torch.long), chunk_loss_mask=None,
                  chunk_loss_chunk_size=1, chunk_loss_ignore_index=-100, output_router_logits=True)
