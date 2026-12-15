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
"""Preserve routed-expert precision contracts across unified ModuleFamily strategies."""

import unittest
from typing import Optional
from unittest import mock

import torch
from torch import nn

from hyper_parallel.components.modules.mlp import swiglu_activation
from hyper_parallel.components.modules.moe.grouped_experts.quantized_grouped_experts import (
    QuantizedGroupedExperts,
)
from hyper_parallel.components.quantization.functional.fake_w4a8_gmm_func import FakeW4A8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_gmm_func import HiFloat8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.w4a8_gmm_func import W4A8GroupedLinear
from hyper_parallel.components.ops import moe_token_permute
from tests.common.grouped_experts_family import cpu_token_permute, cpu_token_unpermute

_GE_MOD = "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts."
_LOW_PRECISION_MODULE = "hyper_parallel.components.modules.moe.grouped_experts.quantized_grouped_experts."


def _cpu_projection(
    inputs: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor,
    strategy: object, group_list_type: int,
) -> torch.Tensor:
    """Replace only the projection backend, isolating the shell's routing arithmetic."""
    del strategy, group_list_type
    parts = inputs.split(counts.tolist())
    return torch.cat([
        (part.float() @ expert.float().T).to(inputs.dtype)
        for part, expert in zip(parts, weight)
    ])


def _reference_output(
    module: QuantizedGroupedExperts,
    hidden: torch.Tensor,
    indices: torch.Tensor,
    probabilities: torch.Tensor,
    activation_limit: Optional[float] = None,
) -> torch.Tensor:
    """Mirror the canonical staged expert permutation, SwiGLU, and unpermute contract on CPU."""
    routed, unpermute_indices = cpu_token_permute(hidden.contiguous(), indices.to(torch.int32).contiguous())
    ids = indices.reshape(-1).to(torch.int64)
    counts = ids.new_zeros(module.config.num_experts).scatter_add_(0, ids, torch.ones_like(ids))
    gate_up = _cpu_projection(routed, module.gate_up_proj, counts, None, 1)
    gate, up = gate_up.chunk(2, dim=-1)
    precision = "float32" if activation_limit is not None else module.config.activation_dtype
    activated = swiglu_activation(
        gate, up, activation_dtype=precision, limit=activation_limit or 0.0,
    ).to(hidden.dtype)
    outputs = _cpu_projection(activated, module.down_proj, counts, None, 1)
    combined = cpu_token_unpermute(outputs.contiguous(), unpermute_indices, probabilities.contiguous())
    return combined.to(dtype=hidden.dtype)


class TestGroupedExpertsRoutingPrecision(unittest.TestCase):
    """Use real format strategies and differentiable CPU projections for routing contracts."""

    def setUp(self) -> None:
        """Keep random inputs isolated from other tests."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    @staticmethod
    def _source(dtype: torch.dtype, activation_limit: Optional[float] = None) -> nn.Module:
        source = nn.Module()
        source.gate_up_proj = nn.Parameter(torch.randn(6, 128, 32, dtype=dtype) * 0.25)
        source.down_proj = nn.Parameter(torch.randn(6, 32, 64, dtype=dtype) * 0.25)
        source.act_fn = nn.SiLU()
        if activation_limit is not None:
            source.limit = activation_limit
        return source

    def _check_case(
        self,
        factory,
        dtype: torch.dtype,
        route_dtype: torch.dtype,
        top_k: int,
        activation_limit: Optional[float] = None,
    ):
        """Compare one format and routing configuration with the output-dtype contract."""
        torch.manual_seed(20261020)
        module = QuantizedGroupedExperts(
            module=self._source(dtype, activation_limit),
            module_fqn="experts",
            context={"num_layers": 1},
            strategy=factory(),
        )
        hidden = torch.randn(5, 32, dtype=dtype, requires_grad=True)
        indices = torch.stack([torch.arange(top_k).roll(token) for token in range(hidden.shape[0])])
        probabilities = torch.softmax(torch.randn(5, top_k), dim=-1).to(route_dtype).requires_grad_(True)
        with (
            mock.patch(_GE_MOD + "moe_token_permute", wraps=moe_token_permute),
            mock.patch(_GE_MOD + "moe_token_unpermute", side_effect=cpu_token_unpermute),
            mock.patch(_LOW_PRECISION_MODULE + "_GroupedLinearFunction.apply", side_effect=_cpu_projection),
        ):
            actual = module(hidden, indices, probabilities)
        expected = _reference_output(module, hidden, indices, probabilities, activation_limit)
        self.assertEqual(actual.dtype, dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        parameters = (module.gate_up_proj, module.down_proj, probabilities)
        variables = (hidden, *parameters)
        actual_gradients = torch.autograd.grad(actual.float().square().sum(), variables)
        expected_gradients = torch.autograd.grad(expected.float().square().sum(), variables)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

        reference_parameters = [nn.Parameter(parameter.detach().clone()) for parameter in parameters]
        for parameter, gradient in zip(parameters, actual_gradients[1:]):
            parameter.grad = gradient
        for parameter, gradient in zip(reference_parameters, expected_gradients[1:]):
            parameter.grad = gradient
        torch.optim.SGD(parameters, lr=0.01, foreach=False).step()
        torch.optim.SGD(reference_parameters, lr=0.01, foreach=False).step()
        for parameter, reference_parameter in zip(parameters, reference_parameters):
            torch.testing.assert_close(parameter, reference_parameter, rtol=0, atol=0)

    def test_outputs_gradients_and_update_keep_each_formats_original_precision(self) -> None:
        """Every grouped strategy restores dtype once after routed reduction."""
        cases = (
            ("mxfp8", MXFP8GroupedLinear),
            ("hif8", HiFloat8GroupedLinear),
            ("w4a8_32", W4A8GroupedLinear),
            ("fake_w4a8_32", FakeW4A8GroupedLinear),
        )
        for name, factory in cases:
            for dtype in (torch.bfloat16, torch.float16):
                for route_dtype in (torch.float32, dtype):
                    for top_k in (1, 2, 6):
                        with self.subTest(format=name, dtype=dtype, route_dtype=route_dtype, top_k=top_k):
                            self._check_case(
                                factory,
                                dtype,
                                route_dtype,
                                top_k,
                            )

    def test_v41_activation_limit_is_preserved(self) -> None:
        """V4.1's clipped SwiGLU is retained by the unified expert replacement."""
        self._check_case(
            FakeW4A8GroupedLinear,
            torch.bfloat16,
            torch.float32,
            top_k=2,
            activation_limit=0.05,
        )
