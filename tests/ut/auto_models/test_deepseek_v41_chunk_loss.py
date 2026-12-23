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
"""Compare native DeepSeek-V4.1 chunked loss with ordinary full logits."""

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional

from hyper_parallel.components.losses import ChunkedCausalLMLoss
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from tests.common.deepseek_v41_pipeline import make_config


def _tiny_model() -> DeepseekV41ForCausalLM:
    """Use one sliding-attention layer with no Engram table."""
    with tempfile.TemporaryDirectory() as directory:
        config = make_config(directory)
        config.num_hidden_layers = 1
        config.v41_compress_ratios = [0]
        config.v41_engram_layer_ids = []
        config.v41_kv_source_layer_ids = []
        config.v41_index_source_layer_ids = []
        config.use_cache = False
        return DeepseekV41ForCausalLM(config)


class TestDeepseekV41ChunkLoss(unittest.TestCase):
    """Check native binding, loss parity, and unchanged ordinary forwards."""

    def test_chunk_loss_matches_full_logits_and_gradients(self) -> None:
        """Feature: Native chunked loss.
        Description: Mask aligned labels and run the same model with and without chunking.
        Expectation: Loss and gradients match full logits, with no logits in the chunked output.
        """
        torch.manual_seed(31)
        model = _tiny_model()
        reference = copy.deepcopy(model)
        input_ids = torch.randint(0, 17, (1, 7))
        targets = torch.randint(0, 17, (1, 7))
        targets[0, -1] = IGNORE_INDEX
        loss_mask = torch.ones_like(targets)
        loss_mask[0, 2] = 0
        masked_targets = targets.masked_fill(loss_mask.eq(0), IGNORE_INDEX)

        logits = reference(input_ids).logits.float()
        eager_loss = functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            masked_targets.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
        eager_loss.backward()

        loss_fn = ChunkedCausalLMLoss(chunk_size=3, fp32_accum=True)
        setup = SimpleNamespace(
            mesh_context=SimpleNamespace(tp_size=1, pp_size=1, loss_parallel=False)
        )
        loss_fn.bind_model(model, setup)
        prepared = loss_fn.prepare_model_inputs(
            {"input_ids": input_ids, "labels": targets},
            {"shift_labels": targets, "loss_mask": loss_mask},
        )
        with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as head:
            output = model(**prepared)
        self.assertIs(head.call_args.kwargs["targets"], targets)
        self.assertIs(head.call_args.kwargs["fp32_accum"], True)
        self.assertIsNone(output.logits)
        chunk_loss = loss_fn(model_output=output, labels=targets)
        chunk_loss.backward()

        torch.testing.assert_close(chunk_loss, eager_loss, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(model.lm_head.weight.grad, reference.lm_head.weight.grad)
        torch.testing.assert_close(
            model.model.embed_tokens.weight.grad,
            reference.model.embed_tokens.weight.grad,
        )

    def test_binding_preserves_ordinary_forward(self) -> None:
        """Feature: Native loss binding.
        Description: Bind twice and invoke the model without chunked targets.
        Expectation: The forward method and ordinary logits are unchanged.
        """
        model = _tiny_model()
        input_ids = torch.tensor([[1, 2, 3]])
        expected = model(input_ids=input_ids).logits
        loss_fn = ChunkedCausalLMLoss(chunk_size=2)
        loss_fn.bind_model(model)
        loss_fn.bind_model(model)
        self.assertNotIn("forward", vars(model))
        torch.testing.assert_close(model(input_ids=input_ids).logits, expected)

    def test_binding_rejects_incompatible_head(self) -> None:
        """Feature: Chunked loss head validation.
        Description: Replace the vocabulary projection with a plain linear layer.
        Expectation: Binding rejects the incompatible head before training.
        """
        model = _tiny_model()
        model.lm_head = torch.nn.Linear(32, 64, bias=False)
        with self.assertRaisesRegex(TypeError, "compatible terminal head"):
            ChunkedCausalLMLoss(chunk_size=2).bind_model(model)
