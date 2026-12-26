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
"""CPU tests for the DeepSeek-V4.1 clamped grouped-GEMM EP adapter."""
# pylint: disable=wrong-import-position

import copy
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from torch.nn import functional

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.distributed._builder.rule_resolver import _resolve_local_compute_fn
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import (
    _deepseek_v41_grouped_expert_forward,
    deepseek_v41_ep_compute_fn,
)
from hyper_parallel.trainer.config.parallelism import PlanOverride, entries_to_plan_overrides
from hyper_parallel.trainer.config.resolver import resolve_component


# This fixture exercises the installed package's configuration contract, not the
# contents of repository-only training examples.
_EP_OVERRIDE_YAML = """
match: "*.mlp.forward"
when: ep
region_dispatch: false
replace:
  kind: method
  implementation:
    _target_: >-
      hyper_parallel.models.deepseek_v41.deepseek_v41_spec.deepseek_v41_ep_compute_fn
    use_grouped_gemm: {use_grouped_gemm}
"""


_GROUPED_MATMUL = "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts.grouped_matmul"


def _expert_config(limit: float = 1.5) -> GroupedExpertsConfig:
    """Build a standalone expert family with the decoder's activation and routing semantics."""
    return GroupedExpertsConfig(
        num_experts=4, hidden_size=16, intermediate_size=24, num_layers=1, swiglu_limit=limit,
        routing_weight_mode="output", activation_dtype="float32",
    )


class TestV41ClampedGroupedGemm(unittest.TestCase):
    """Verify grouped GEMM retains the authoritative V4.1 clamp semantics."""

    @staticmethod
    def _cpu_grouped_matmul(
            inputs: torch.Tensor,
            weight: torch.Tensor,
            *,
            group_list: torch.Tensor,
    ) -> torch.Tensor:
        """Emulate m-axis grouped GEMM while retaining ordinary autograd."""
        outputs = []
        group_start = 0
        for expert_id, group_end in enumerate(group_list.tolist()):
            outputs.append(inputs[group_start:group_end] @ weight[expert_id])
            group_start = group_end
        return torch.cat(outputs, dim=0)

    def test_grouped_forward_and_backward_match_clamped_oracle(self) -> None:
        """
        Feature: Model-owned grouped expert activation.
        Description: Exercise FP32 and BF16 grouped execution with enabled and disabled clamps.
        Expectation: Outputs and gradients match an independent FP32 activation oracle.
        """
        for dtype in (torch.float32, torch.bfloat16):
            for limit in (-1.0, 0.0, 1.5, 10.0):
                with self.subTest(dtype=dtype, limit=limit):
                    self._check_grouped_parity(dtype, limit)

    def _check_grouped_parity(self, dtype: torch.dtype, limit: float) -> None:
        """Compare packed projections around the official FP32 activation formula."""
        torch.manual_seed(83)
        config = _expert_config(limit)
        experts = GroupedExperts(config=config).to(dtype=dtype)
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter)
        reference = copy.deepcopy(experts)
        counts = torch.tensor([2, 0, 3, 1])
        inputs = torch.randn(counts.sum(), config.hidden_size, dtype=dtype, requires_grad=True)
        expected_inputs = inputs.detach().clone().requires_grad_()
        grouped = Mock(side_effect=self._cpu_grouped_matmul)
        with patch(_GROUPED_MATMUL, grouped):
            output = _deepseek_v41_grouped_expert_forward(experts, inputs, counts)
        self.assertEqual(grouped.call_count, 2)
        self.assertEqual(output.dtype, dtype)
        for call in grouped.call_args_list:
            self.assertEqual(call.args[0].dtype, dtype)
            torch.testing.assert_close(call.kwargs["group_list"], counts.cumsum(0))

        expected_parts = []
        group_start = 0
        for expert_id, token_count in enumerate(counts.tolist()):
            group_end = group_start + token_count
            gate, up = functional.linear(  # pylint: disable=not-callable
                expected_inputs[group_start:group_end], reference.gate_up_proj[expert_id],
            ).chunk(2, dim=-1)
            gate, up = gate.float(), up.float()
            if limit > 0:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            intermediate = functional.silu(gate) * up
            expected_parts.append(
                functional.linear(  # pylint: disable=not-callable
                    intermediate.to(dtype),
                    reference.down_proj[expert_id],
                )
            )
            group_start = group_end
        expected = torch.cat(expected_parts, dim=0)
        upstream = torch.randn_like(output)
        (output * upstream).sum().backward()
        (expected * upstream).sum().backward()
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(inputs.grad, expected_inputs.grad)
        for actual, oracle in zip(experts.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, oracle.grad)

    def test_ep_nonpositive_limit_matches_unclamped_oracle(self) -> None:
        """
        Feature: Disabled expert activation clamping.
        Description: Exercise eager and grouped EP bindings with nonpositive clamp limits.
        Expectation: Outputs and gradients match the unclamped oracle, including an empty expert.
        """
        for dtype, limit, grouped in product((torch.float32, torch.bfloat16), (-1.0, 0.0), (False, True)):
            with self.subTest(dtype=dtype, limit=limit, grouped=grouped):
                self._check_nonpositive_ep_parity(dtype, limit, grouped)

    def _check_nonpositive_ep_parity(self, dtype: torch.dtype, limit: float, grouped: bool) -> None:
        """Compare unsorted local tokens and an empty expert through the real binder."""
        torch.manual_seed(84)
        config = _expert_config(limit)
        experts = GroupedExperts(config=config).to(dtype=dtype)
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter)
        reference = copy.deepcopy(experts)
        parameters = dict(experts.named_parameters())
        state_keys = set(experts.state_dict())
        module = SimpleNamespace(
            gate=Mock(), experts=experts, shared_experts=Mock(), is_hash=False, num_experts=4,
            forward=lambda hidden_states, input_ids=None: hidden_states,
        )
        ep_mesh = Mock()
        ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 1))
        deepseek_v41_ep_compute_fn(
            module=module, mesh=None, tp_mesh=None, cp_mesh=None,
            ep_mesh=ep_mesh, use_grouped_gemm=grouped,
        )
        self.assertEqual(set(experts.state_dict()), state_keys)
        for name, parameter in experts.named_parameters():
            self.assertIs(parameter, parameters[name])
        indices = torch.tensor([2, 0, 2, 3, 0, 2])
        inputs = torch.randn(len(indices), config.hidden_size, dtype=dtype, requires_grad=True)
        reference_inputs = inputs.detach().clone().requires_grad_()
        matmul = Mock(side_effect=self._cpu_grouped_matmul)
        with patch(_GROUPED_MATMUL, matmul):
            actual = experts(inputs, indices)
        self.assertEqual(matmul.call_count, 2 if grouped else 0)
        expected = torch.zeros_like(reference_inputs)
        for expert_id in range(config.num_experts):
            selected = (indices == expert_id).nonzero(as_tuple=True)[0]
            gate, up = functional.linear(  # pylint: disable=not-callable
                reference_inputs[selected], reference.gate_up_proj[expert_id],
            ).float().chunk(2, dim=-1)
            projected = functional.linear(  # pylint: disable=not-callable
                (functional.silu(gate) * up).to(dtype), reference.down_proj[expert_id],
            )
            expected = expected.index_add(0, selected, projected)
        upstream = torch.randn_like(actual)
        (actual * upstream).sum().backward()
        (expected * upstream).sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs.grad, reference_inputs.grad)
        for actual_parameter, reference_parameter in zip(experts.parameters(), reference.parameters()):
            torch.testing.assert_close(actual_parameter.grad, reference_parameter.grad)

    def test_grouped_bfloat16_rounds_only_after_swiglu(self) -> None:
        """
        Feature: Grouped expert BF16 activation precision.
        Description: Use a BF16 witness that distinguishes FP32 activation from early BF16 rounding.
        Expectation: Rounding occurs after SwiGLU and matches the exact expected value.
        """
        config = GroupedExpertsConfig(
            num_experts=1, hidden_size=1, intermediate_size=1, num_layers=1,
            routing_weight_mode="output", swiglu_limit=10.0,
        )
        experts = GroupedExperts(config=config).to(dtype=torch.bfloat16)
        with torch.no_grad():
            experts.gate_up_proj.copy_(torch.tensor([[[2.421875], [-4.40625]]]))
            experts.down_proj.fill_(1.0)
        grouped = Mock(side_effect=self._cpu_grouped_matmul)
        with patch(_GROUPED_MATMUL, grouped):
            actual = _deepseek_v41_grouped_expert_forward(
                experts, torch.ones(1, 1, dtype=torch.bfloat16), torch.tensor([1]),
            )
        expected = torch.tensor([[-9.8125]], dtype=torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gate, up = experts.gate_up_proj.flatten().unbind()
        old_result = functional.silu(gate) * up
        self.assertNotEqual(actual.item(), old_result.item())

    def test_ep_grouped_path_binds_model_owned_forward(self) -> None:
        """
        Feature: Model-owned grouped EP execution.
        Description: Enable grouped GEMM through the DeepSeek V4.1 EP factory.
        Expectation: The factory binds the model-owned clamped grouped callable.
        """
        experts = GroupedExperts(config=_expert_config())
        module = SimpleNamespace(
            gate=Mock(), experts=experts, shared_experts=Mock(), is_hash=False, num_experts=4,
            forward=lambda hidden_states, input_ids=None: hidden_states,
        )
        ep_mesh = Mock()
        ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
        prefix = "hyper_parallel.models.deepseek_v41.deepseek_v41_spec"
        with patch(f"{prefix}.bind_local_expert_forward") as bind:
            compute = deepseek_v41_ep_compute_fn(
                module=module, mesh=None, tp_mesh=None, cp_mesh=None,
                ep_mesh=ep_mesh, use_grouped_gemm=True,
            )
        self.assertTrue(callable(compute))
        self.assertIs(experts.forward_expert_major.__func__, _deepseek_v41_grouped_expert_forward)
        bind.assert_called_once_with(module, 2, use_grouped_gemm=True, apply_gate=None)

    def test_yaml_override_selects_grouped_or_eager_factory(self) -> None:
        """
        Feature: DSV4.1 EP factory selection.
        Description: Resolve typed grouped/eager YAML for text and VLM contracts.
        Expectation: Both contracts keep the benchmark router disabled by default.
        """
        for grouped, multimodal in product((True, False), (False, True)):
            with self.subTest(grouped=grouped, multimodal=multimodal):
                raw = yaml.safe_load(_EP_OVERRIDE_YAML.format(use_grouped_gemm=str(grouped).lower()))
                entry = resolve_component(raw, annotation=PlanOverride, path="$.plan_overrides[0]")
                spec = entries_to_plan_overrides([entry], ep_size=2)["*.mlp"]
                self.assertIs(spec.local_compute_fn.callable, deepseek_v41_ep_compute_fn)
                self.assertIs(spec.local_compute_fn.use_grouped_gemm, grouped)
                self.assertIs(spec.region_dispatch, False)
                module = SimpleNamespace(
                    gate=Mock(), experts=GroupedExperts(config=_expert_config()), shared_experts=Mock(), is_hash=False,
                    forward=lambda hidden_states, input_ids=None: hidden_states,
                )
                if multimodal:
                    module.forward = lambda hidden_states, input_ids=None, image_mask=None: hidden_states
                ep_mesh = Mock()
                ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
                prefix = "hyper_parallel.models.deepseek_v41.deepseek_v41_spec"
                with patch(f"{prefix}.bind_local_expert_forward") as bind:
                    compute = _resolve_local_compute_fn(
                        module, spec, mesh=None, mesh_dim_names=(), expert_mesh=ep_mesh,
                    )
                self.assertTrue(callable(compute))
                bind.assert_called_once()
                self.assertEqual(bind.call_args.args, (module, 2))
                self.assertIs(bind.call_args.kwargs["use_grouped_gemm"], grouped)
                states = torch.randn(1, 2, 16)
                mask = torch.tensor([[False, True]]) if multimodal else None
                with patch(f"{prefix}._routed_and_shared_forward", return_value=states) as routed:
                    output = compute(states, image_mask=mask) if multimodal else compute(states)
                self.assertIs(output, states)
                routed.assert_called_once_with(
                    module, states, mask, ep_mesh.get_group.return_value, ep_size=2, fix_router=False,
                )

    def test_yaml_override_requires_active_ep(self) -> None:
        """
        Feature: Conditional EP configuration.
        Description: Resolve the same typed YAML override with EP disabled and enabled.
        Expectation: The override is applied only when expert parallelism is active.
        """
        raw = yaml.safe_load(_EP_OVERRIDE_YAML.format(use_grouped_gemm="true"))
        entry = resolve_component(raw, annotation=PlanOverride, path="$.plan_overrides[0]")
        self.assertEqual(entries_to_plan_overrides([entry], ep_size=1), {})
        self.assertIn("*.mlp", entries_to_plan_overrides([entry], ep_size=2))

    def test_eager_path_preserves_clamped_activation(self) -> None:
        """
        Feature: Eager expert activation compatibility.
        Description: Disable grouped GEMM through the DeepSeek V4.1 EP factory.
        Expectation: The bound activation agrees with the clamped reference.
        """
        experts = GroupedExperts(config=_expert_config())
        module = SimpleNamespace(
            gate=Mock(), experts=experts, shared_experts=Mock(), is_hash=False, num_experts=4,
            forward=lambda hidden_states, input_ids=None: hidden_states,
        )
        ep_mesh = Mock()
        ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
        prefix = "hyper_parallel.models.deepseek_v41.deepseek_v41_spec"
        with patch(f"{prefix}.bind_local_expert_forward") as bind:
            deepseek_v41_ep_compute_fn(
                module=module, mesh=None, tp_mesh=None, cp_mesh=None,
                ep_mesh=ep_mesh, use_grouped_gemm=False,
            )
        self.assertFalse(hasattr(experts, "forward_expert_major"))
        bind.assert_called_once()
        gate_up = torch.tensor([[-4.0, 4.0, 4.0, -4.0]])
        gate, up = gate_up.chunk(2, dim=-1)
        expected = functional.silu(gate.clamp(max=experts.limit)) * up.clamp(-experts.limit, experts.limit)
        torch.testing.assert_close(
            bind.call_args.kwargs["apply_gate"](gate_up), expected,
        )
