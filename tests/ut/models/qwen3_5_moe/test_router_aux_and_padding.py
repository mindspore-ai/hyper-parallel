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
"""Router auxiliary-loss masking and real-token padding contracts."""

import inspect
import unittest
from types import SimpleNamespace

import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func

from hyper_parallel.data.batching.packed_runtime import PackedLinearAttentionRuntime
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.models.qwen3_5.components.chunk_loss import _chunk_loss_forward, bind_chunk_loss
from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    _aux_loss_mask,
    load_balancing_aux_loss,
)


class TestAuxLossMaskCombination(unittest.TestCase):
    """The model builds one mask from padded positions and the batch's real-token mask."""

    def test_no_mask_stays_none(self) -> None:
        self.assertIsNone(_aux_loss_mask(None, None))

    def test_attention_mask_is_used_alone(self) -> None:
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        self.assertIs(_aux_loss_mask(mask, None), mask)

    def test_token_valid_mask_is_used_alone(self) -> None:
        valid = torch.tensor([[True, False, True]])
        self.assertIs(_aux_loss_mask(None, valid), valid)

    def test_both_masks_multiply(self) -> None:
        # A real token inside padding or a padded position inside the valid range
        # is only kept when both sources agree.
        attention = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
        valid = torch.tensor([[True, True, False, True]])
        combined = _aux_loss_mask(attention, valid)
        torch.testing.assert_close(combined, torch.tensor([[1.0, 0.0, 0.0, 1.0]]))


class TestAuxLossMasking(unittest.TestCase):
    """Padding must not contribute to the load-balancing objective."""

    @staticmethod
    def _router_logits(rows: int = 6, experts: int = 4, layers: int = 2) -> tuple[torch.Tensor, ...]:
        generator = torch.Generator().manual_seed(7)
        return tuple(torch.randn(rows, experts, generator=generator) for _ in range(layers))

    def test_balanced_top1_matches_reference_value(self) -> None:
        # Two tokens prefer expert 0, two prefer expert 1: both the assignment
        # fraction and the mean probability are 0.5, so the objective is
        # num_experts * (0.5 * 0.5 + 0.5 * 0.5) = 1.
        logits = torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
        loss = load_balancing_aux_loss((logits,), num_experts=2, top_k=1, attention_mask=None)
        torch.testing.assert_close(loss, torch.tensor(1.0), rtol=0, atol=1e-4)

    def test_masked_rows_do_not_contribute(self) -> None:
        logits = self._router_logits()
        mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        baseline = load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=mask)

        changed = tuple(layer.clone() for layer in logits)
        for layer in changed:
            layer[4:] = 1000.0  # arbitrary values on the padded rows
        shifted = load_balancing_aux_loss(changed, num_experts=4, top_k=2, attention_mask=mask)
        torch.testing.assert_close(shifted, baseline, rtol=0, atol=0)

    def test_unmasked_padding_changes_the_objective(self) -> None:
        # Documents why the mask matters: the same logits without a mask move the
        # objective, so a padded batch cannot rely on CE labels alone.
        logits = self._router_logits()
        masked = load_balancing_aux_loss(
            logits, num_experts=4, top_k=2,
            attention_mask=torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]))
        unmasked = load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=None)
        self.assertGreater(abs(float(unmasked) - float(masked)), 1e-6)

    def test_matches_the_released_reference_function(self) -> None:
        logits = self._router_logits()
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        ours = load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=mask)
        reference = load_balancing_loss_func(logits, 4, 2, mask)
        torch.testing.assert_close(ours, reference, rtol=0, atol=0)


class TestModelForwardContract(unittest.TestCase):
    """The forward signature must accept the batch field instead of swallowing it."""

    def test_forward_accepts_token_valid_mask(self) -> None:
        # A **kwargs-only signature silently drops the field, which is exactly the
        # regression this guards: padding then reaches the router auxiliary loss.
        parameters = inspect.signature(Qwen3_5MoeForCausalLM.forward).parameters
        self.assertIn("token_valid_mask", parameters)


class TestAuxLossGradient(unittest.TestCase):
    """The auxiliary objective must keep its graph so load balancing actually trains."""

    def test_skewed_routing_keeps_graph_and_router_gradients(self) -> None:
        """The router auxiliary objective must keep its graph and produce finite gradients."""
        # Every token strongly prefers expert 0, so the objective has a real
        # gradient; a no_grad wrapper would silently drop it.
        logits = tuple(
            torch.tensor([[8.0, 0.0, 0.0, 0.0]] * 4, requires_grad=True) for _ in range(2)
        )
        aux = load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=None)

        self.assertTrue(aux.requires_grad)
        aux.backward()
        for layer in logits:
            self.assertIsNotNone(layer.grad)
            self.assertTrue(torch.isfinite(layer.grad).all())
            self.assertGreater(layer.grad.abs().sum().item(), 0.0)


class _StubOutputs:
    """Minimal base-model output for the chunk-loss path."""

    def __init__(self, hidden: torch.Tensor, router_logits: tuple[torch.Tensor, ...]) -> None:
        self.last_hidden_state = hidden
        self.router_logits = router_logits
        self.hidden_states = None
        self.attentions = None


class _StubModel:
    """Expose only what the chunk-loss adapter reads."""

    def __init__(self, hidden: torch.Tensor, router_logits: tuple[torch.Tensor, ...]) -> None:
        self.model = lambda **kwargs: _StubOutputs(hidden, router_logits)
        self.lm_head = torch.nn.Linear(hidden.shape[-1], 8, bias=False)
        self.num_experts = router_logits[0].shape[-1]
        self.num_experts_per_tok = 2
        self.router_aux_loss_coef = 0.001
        self.config = SimpleNamespace(model_type="qwen3_5_moe_text", output_router_logits=True)


class TestAuxLossPathConsistency(unittest.TestCase):
    """Native forward and chunk loss must agree on value and router gradients."""

    def test_shared_helper_uses_both_masks_and_keeps_gradients(self) -> None:
        """The shared helper must combine both masks and keep router gradients."""
        generator = torch.Generator().manual_seed(13)
        logits = tuple(
            torch.randn(6, 4, generator=generator, requires_grad=True) for _ in range(2)
        )
        attention = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        valid = torch.tensor([[True, True, False, True, False, False]])

        ours = load_balancing_aux_loss(logits, 4, 2, attention, valid)
        reference = load_balancing_loss_func(logits, 4, 2, attention * valid.float())

        torch.testing.assert_close(ours, reference)
        ours.backward()
        for layer in logits:
            self.assertGreater(layer.grad.abs().sum().item(), 0.0)

    def test_all_padding_returns_zero_without_dividing_by_zero(self) -> None:
        generator = torch.Generator().manual_seed(17)
        logits = tuple(
            torch.randn(4, 4, generator=generator, requires_grad=True) for _ in range(2)
        )
        aux = load_balancing_aux_loss(logits, 4, 2, torch.zeros(1, 4), None)

        self.assertTrue(torch.isfinite(aux))
        self.assertEqual(aux.item(), 0.0)
        aux.backward()

    def test_chunk_loss_matches_native_aux_loss(self) -> None:
        """Chunked and native paths must return the same auxiliary loss and router gradients."""
        torch.manual_seed(0)
        hidden = torch.randn(1, 6, 8)
        logits = tuple(torch.randn(6, 4, requires_grad=True) for _ in range(2))
        attention = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        valid = torch.tensor([[True, True, False, True, False, False]])
        model = _StubModel(hidden, logits)

        chunked = _chunk_loss_forward(
            model,
            chunk_loss_targets=torch.zeros(1, 6, dtype=torch.long),
            chunk_loss_mask=None,
            chunk_loss_chunk_size=4,
            chunk_loss_ignore_index=-100,
            output_router_logits=True,
            attention_mask=attention,
            token_valid_mask=valid,
        )
        native = load_balancing_aux_loss(logits, 4, 2, attention, valid)

        torch.testing.assert_close(chunked.aux_loss, native)

        chunked.aux_loss.backward(retain_graph=True)
        chunk_gradients = [layer.grad.clone() for layer in logits]
        for layer in logits:
            layer.grad = None
        native.backward()
        for layer, expected in zip(logits, chunk_gradients):
            torch.testing.assert_close(layer.grad, expected, rtol=0, atol=0)


class TestRouterMaskSelection(unittest.TestCase):
    """Only per-token validity signals may reach the router objective."""

    @staticmethod
    def _logits(rows: int = 6, experts: int = 4, layers: int = 2) -> tuple[torch.Tensor, ...]:
        generator = torch.Generator().manual_seed(11)
        return tuple(torch.randn(rows, experts, generator=generator) for _ in range(layers))

    def test_four_dimensional_mask_is_not_used_as_router_mask(self) -> None:
        logits = self._logits()
        document_mask = torch.zeros(1, 1, 6, 6)

        aux = load_balancing_aux_loss(logits, 4, 2, document_mask, None)

        torch.testing.assert_close(aux, load_balancing_loss_func(logits, 4, 2, None))

    def test_token_valid_mask_intersects_with_padding_mask(self) -> None:
        logits = self._logits()
        attention = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        valid = torch.tensor([[True, True, False, True, False, False]])

        aux = load_balancing_aux_loss(logits, 4, 2, attention, valid)

        expected = load_balancing_loss_func(logits, 4, 2, attention * valid.float())
        torch.testing.assert_close(aux, expected)


class TestPackedBoundaryAdapter(unittest.TestCase):
    """The runtime adapter hands boundaries and validity to the model forward."""

    def test_forwards_boundaries_and_token_validity(self) -> None:
        """The packed runtime adapter must forward boundaries and token validity unchanged."""
        adapter = PackedLinearAttentionRuntime(dense_passthrough=True)
        batch = {
            "cu_seq_lens": torch.tensor([0, 4, 8]),
            "token_valid_mask": torch.ones(1, 8, dtype=torch.bool),
        }

        context = RuntimeInputContext((1, 4), {"cp": 1}, {"cp": 2}, {"attention_mode": "dense"})
        runtime_inputs = adapter.build_runtime_inputs(batch=batch, context=context)
        self.assertIs(runtime_inputs["cu_seq_lens"], batch["cu_seq_lens"])
        self.assertIs(runtime_inputs["token_valid_mask"], batch["token_valid_mask"])

        self.assertEqual(sorted(runtime_inputs), ["cu_seq_lens", "token_valid_mask"])

    def test_unpacked_batch_adds_nothing(self) -> None:
        adapter = PackedLinearAttentionRuntime(dense_passthrough=True)

        context = RuntimeInputContext((2, 8), {}, {}, {"attention_mode": "dense"})
        self.assertEqual(adapter.build_runtime_inputs(batch={}, context=context), {})
        offsets = torch.tensor([0, 8, 16])
        result = adapter.build_runtime_inputs(batch={"cu_seq_lens": offsets}, context=context)
        self.assertIs(result["cu_seq_lens"], offsets)


class TestNativeAndChunkLossAgreement(unittest.TestCase):
    """Both loss paths must produce the same auxiliary value and router gradients."""

    def test_real_model_paths_agree(self) -> None:
        """Native and chunked model paths must agree on auxiliary loss and gate gradients."""
        torch.manual_seed(0)
        config = Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "full_attention"],
            use_cache=False,
        )
        config._experts_implementation = "eager"  # pylint: disable=protected-access
        model = Qwen3_5MoeForCausalLM(config).cpu()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        labels = input_ids.clone()
        document_mask = torch.zeros(1, 1, 8, 8, device="cpu")
        valid = torch.tensor([[True] * 6 + [False, False]], device="cpu")
        boundaries = torch.tensor([0, 8], device="cpu")
        gates = [layer.mlp.gate for layer in model.model.layers]

        native = model(
            input_ids=input_ids, labels=labels, attention_mask=document_mask,
            token_valid_mask=valid, cu_seq_lens=boundaries, output_router_logits=True,
        )
        native.aux_loss.backward()
        native_gradients = [gate.weight.grad.clone() for gate in gates]
        model.zero_grad(set_to_none=True)

        bind_chunk_loss(model)
        chunked = model(
            input_ids=input_ids, chunk_loss_targets=labels, chunk_loss_mask=None,
            chunk_loss_chunk_size=4, chunk_loss_ignore_index=-100,
            attention_mask=document_mask, token_valid_mask=valid,
            cu_seq_lens=boundaries, output_router_logits=True,
        )
        chunked.aux_loss.backward()

        torch.testing.assert_close(chunked.aux_loss, native.aux_loss, rtol=0, atol=1e-5)
        for gate, expected in zip(gates, native_gradients):
            torch.testing.assert_close(gate.weight.grad, expected, rtol=0, atol=1e-5)


class TestPackedValidityContract(unittest.TestCase):
    """Native and chunk paths must reject packed batches without validity."""

    @staticmethod
    def _model():
        """Build an eager model for packed validity rejection checks."""
        config = Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "full_attention"],
            use_cache=False,
        )
        config._experts_implementation = "eager"  # pylint: disable=protected-access
        return Qwen3_5MoeForCausalLM(config).cpu()

    def test_both_paths_reject_missing_validity(self) -> None:
        """Both native and chunked paths must reject packed batches missing validity."""
        torch.manual_seed(0)
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        document_mask = torch.zeros(1, 1, 8, 8, device="cpu")
        boundaries = torch.tensor([0, 8], device="cpu")

        with self.assertRaisesRegex(ValueError, "token_valid_mask"):
            model(
                input_ids=input_ids, labels=input_ids.clone(), attention_mask=document_mask,
                cu_seq_lens=boundaries, output_router_logits=True,
            )

        bind_chunk_loss(model)
        with self.assertRaisesRegex(ValueError, "token_valid_mask"):
            model(
                input_ids=input_ids, chunk_loss_targets=input_ids.clone(),
                chunk_loss_mask=None, chunk_loss_chunk_size=4, chunk_loss_ignore_index=-100,
                attention_mask=document_mask, cu_seq_lens=boundaries, output_router_logits=True,
            )



if __name__ == "__main__":
    unittest.main()
