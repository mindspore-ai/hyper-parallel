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

"""Native OpSelect precision through the legacy EP local expert entry."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.expert_parallel.experts import _local_swiglu_expert_forward
from tests.common.op_precision import assert_precision


class TestEPOpSelect(unittest.TestCase):
    """Check packed/separate projections, empty experts and every gradient."""

    def setUp(self) -> None:
        """Restore configuration and random state after every test."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(7219)

    def test_grouped_local_experts(self) -> None:
        """The installed local forward uses selected ops for both weight layouts."""
        for packed in (False, True):
            for empty in (False, True):
                for selection in ({}, {"grouped_matmul": "native", "grouped_swiglu": "native", "swiglu": "native"}):
                    with self.subTest(packed=packed, empty=empty, selection=selection):
                        self._check(packed, empty, selection)

    def _check(self, packed, empty, selection):
        """Compare local expert outputs and gradients with an independent reference."""
        experts = nn.Module()
        experts.local_expert_count = 3
        experts._ep_use_grouped_gemm = True
        gate = torch.randn(3, 5, 4) * 0.1
        up = torch.randn(3, 5, 4) * 0.1
        if packed:
            experts.gate_up_proj = nn.Parameter(torch.cat((gate, up), dim=1))
        else:
            experts.gate_proj = nn.Parameter(gate)
            experts.up_proj = nn.Parameter(up)
        experts.down_proj = nn.Parameter(torch.randn(3, 4, 5) * 0.1)
        indices = torch.tensor([2, 0, 2, 0])[:0 if empty else 4]
        inputs = torch.randn(indices.numel(), 4).requires_grad_()
        leaves = (inputs, *experts.parameters())
        reference = [value.detach().clone().requires_grad_() for value in leaves]
        weights = SimpleNamespace(**dict(zip(dict(experts.named_parameters()), reference[1:])))
        parts = []
        for expert in range(3):
            rows = torch.where(indices == expert)[0]
            if packed:
                gates, ups = (reference[0][rows] @ weights.gate_up_proj[expert].T).chunk(2, -1)
            else:
                gates = reference[0][rows] @ weights.gate_proj[expert].T
                ups = reference[0][rows] @ weights.up_proj[expert].T
            parts.append((rows, (F.silu(gates) * ups) @ weights.down_proj[expert].T))
        expected = reference[0] * 0
        for rows, values in parts:
            expected = expected.index_add(0, rows, values)
        ops.set_backends(selection)
        actual = _local_swiglu_expert_forward(experts, inputs, indices)
        upstream = torch.randn_like(actual)
        actual_gradients = torch.autograd.grad(actual, leaves, upstream)
        expected_gradients = torch.autograd.grad(expected, reference, upstream)
        assert_precision(actual, expected, dtype=torch.float32)
        for index, (value, target) in enumerate(zip(actual_gradients, expected_gradients)):
            assert_precision(value, target, dtype=torch.float32, backward=True, label=f"input_or_parameter/{index}")
            if index:
                for expert, (left, right) in enumerate(zip(value, target)):
                    assert_precision(left, right, dtype=torch.float32, backward=True, label=f"expert/{expert}")
        family = "grouped_matmul" if packed else "grouped_swiglu"
        self.assertIn((family, "standard", "native"), ops.used_backends())
