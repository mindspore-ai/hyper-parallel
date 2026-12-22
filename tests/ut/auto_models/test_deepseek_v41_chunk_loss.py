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
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional

from hyper_parallel.components.losses import ChunkedCausalLMLoss
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.models.deepseek_v41.components.mega_lm_head import MegaLMHeadLoss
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

        loss_fn = ChunkedCausalLMLoss(chunk_size=3)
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


class _ReferenceHead(torch.nn.Module):
    """CPU stand-in for the optional HyperMulticore operator."""

    def __init__(self, *, use_shmem: bool) -> None:
        super().__init__()
        self.use_shmem = use_shmem

    def forward(
        self, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, ignore_index: int,
    ) -> torch.Tensor:
        """Return the aligned CE sum for one microbatch."""
        logits = functional.linear(hidden, weight).flatten(0, 1)  # pylint: disable=not-callable
        return functional.cross_entropy(logits.float(), targets.flatten(), ignore_index=ignore_index, reduction="sum")


class TestMegaLMHeadLoss(unittest.TestCase):
    """Exercise the optional backend on the native model and terminal module."""

    def test_mega_loss_and_gradients(self) -> None:
        """Feature: MegaLMHead text training.
        Description: Compare masked and fully ignored batches with ordinary model logits.
        Expectation: Both gradients match, the head's hooks run and the original model is unchanged.
        """
        torch.manual_seed(31)
        model = _tiny_model()
        ids = torch.tensor([[1, 3, 6, 4]])
        labels = torch.tensor([[3, 6, 4, IGNORE_INDEX]])
        mask = torch.tensor([[1, 0, 1, 1]])
        original = model(ids).logits
        weights = (model.lm_head.weight, model.model.embed_tokens.weight)
        keys = tuple(model.state_dict())
        loss = MegaLMHeadLoss()
        with patch.dict(sys.modules, {"hyper_multicore": SimpleNamespace(MegaLMHead=_ReferenceHead)}):
            loss.bind_model(model)
        self.assertEqual(keys, tuple(model.state_dict()))
        self.assertIs(model.lm_head.weight, weights[0])
        self.assertNotIn("forward", vars(model))
        torch.testing.assert_close(model(ids).logits, original)
        for valid in (True, False):
            active_mask = mask if valid else mask * 0
            targets = labels.masked_fill(active_mask.eq(0), IGNORE_INDEX)
            # Even with zero CE, the decoder can contribute independent MoE auxiliary gradients.
            expected = functional.cross_entropy(
                model(ids).logits.flatten(0, 1).float(), targets.flatten(), reduction="sum",
                ignore_index=IGNORE_INDEX,
            ) / targets.ne(IGNORE_INDEX).sum().clamp_min(1)
            expected_grads = torch.autograd.grad(expected, weights)
            prepared = loss.prepare_model_inputs(
                {"input_ids": ids}, {"shift_labels": labels, "loss_mask": active_mask},
            )
            with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as head, patch(
                "hyper_parallel.components.modules.common.causal_lm_head.chunked_cross_entropy",
                side_effect=AssertionError("unexpected chunked loss fallback"),
            ):
                output = model(**prepared)
            self.assertIsInstance(head.call_args.kwargs["loss_backend"], _ReferenceHead)
            self.assertIsNone(output.logits)
            actual = loss(model_output=output, labels=labels)
            torch.testing.assert_close(actual, expected)
            grads = torch.autograd.grad(actual, weights)
            if not valid:
                torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
                torch.testing.assert_close(grads[0], torch.zeros_like(grads[0]), rtol=0, atol=0)
            for grad, ref in zip(grads, expected_grads):
                torch.testing.assert_close(grad, ref)

    def test_reject_unsupported_objectives_before_backend_import(self) -> None:
        """Feature: Optional backend validation.
        Description: Request incompatible topologies and DSpark without HyperMulticore.
        Expectation: Binding fails before constructing a fused objective.
        """
        model = _tiny_model()
        with patch.dict(sys.modules, {"hyper_multicore": None}):
            for size in ("cp_size", "pp_size", "tp_size"):
                setup = SimpleNamespace(mesh_context=SimpleNamespace(**{size: 2}))
                with self.subTest(size=size), self.assertRaises(NotImplementedError):
                    MegaLMHeadLoss().bind_model(model, setup)
            model.dspark = torch.nn.Identity()
            with self.assertRaisesRegex(NotImplementedError, "DSpark"):
                MegaLMHeadLoss().bind_model(model)

    def test_workspace_uses_bound_vocabulary(self) -> None:
        """Feature: Symmetric projection workspace.
        Description: Build a training context before and after binding a native model.
        Expectation: Allocation requires binding and uses the local token budget and full vocabulary.
        """
        model = _tiny_model()
        loss = MegaLMHeadLoss(use_shmem=True, max_tokens=8)
        with self.assertRaisesRegex(RuntimeError, "Bind MegaLMHeadLoss"):
            loss.training_context()
        with patch.dict(sys.modules, {"hyper_multicore": SimpleNamespace(MegaLMHead=_ReferenceHead)}):
            loss.bind_model(model)
        with patch.object(_ReferenceHead, "shared_workspace", create=True) as allocate:
            self.assertIs(loss.training_context(), allocate.return_value)
            allocate.assert_called_once_with(8, model.lm_head.out_features)
