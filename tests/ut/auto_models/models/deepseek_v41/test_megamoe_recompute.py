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
"""Exercise the FX-visible MegaMoe autograd boundary with a CPU executor."""

import unittest

import torch
from torch import nn

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe_recompute import (
    megamoe_recompute_forward,
    register_executor,
)


class _Experts(nn.Module):
    """Differentiate all explicit tensor operands without native NPU dependencies."""

    def forward(self, hidden, ids, probabilities, *, expert_weights):
        """Evaluate a small routed expert expression."""
        up, down = expert_weights
        gate = torch.einsum("th,tkhi->tki", hidden, up[ids])
        projected = torch.einsum("tki,tkih->tkh", gate.sigmoid(), down[ids])
        return (projected * probabilities.unsqueeze(-1)).sum(dim=1)


class _Model(nn.Module):
    """Let GraphCompiler treat tokens, probability and weights as trainable inputs."""

    def __init__(self, parameters):
        super().__init__()
        self.experts = _Experts()
        self.executor_id = register_executor(self.experts)
        self.operands = nn.ParameterList(nn.Parameter(t.clone()) for t in parameters)

    def forward(self, ids):
        """Execute through the shared eager/graph entry."""
        hidden, probabilities, up, down = self.operands
        return megamoe_recompute_forward(hidden, ids, probabilities, up, down, self.executor_id)


def _train_fn(model, ids, upstream):
    output = model(ids)
    return (output * upstream).sum(), {"output": output.detach()}


class TestMegaMoeRecompute(unittest.TestCase):
    """The joint graph retains both opaque nodes and uses replay-time operands."""

    def test_recompute_matches_native_gradients_after_parameter_update(self):
        """Reuse one FX graph for different routes and changed expert weights."""
        random = torch.Generator().manual_seed(34)
        params = tuple(torch.randn(shape, generator=random) for shape in ((3, 4), (3, 2), (4, 4, 6), (4, 6, 4)))
        model = _Model(params)
        compiler = GraphCompiler(model, _train_fn, device=torch.device("cpu"),
                                 pass_config=PassConfig(fsdp_enabled=False))
        reference = _Experts()
        for ids in (torch.tensor([[0, 2], [2, 1], [1, 3]]), torch.tensor([[0, 1], [0, 1], [0, 1]])):
            eager_args = tuple(t.detach().clone().requires_grad_() for t in model.operands)
            hidden, probabilities, up, down = eager_args
            upstream = torch.randn(hidden.shape, generator=random)
            expected = reference(hidden, ids, probabilities, expert_weights=(up, down))
            eager_grads = torch.autograd.grad((expected * upstream).sum(), eager_args)
            _, result = compiler.forward_backward(ids=ids, upstream=upstream)
            torch.testing.assert_close(result["output"], expected)
            for parameter, gradient in zip(model.operands, eager_grads, strict=True):
                torch.testing.assert_close(parameter.grad, gradient)
                with torch.no_grad():
                    parameter.add_(parameter.grad, alpha=-0.01)
                parameter.grad = None

        targets = [str(node.target) for node in compiler.joint_graph.graph_module.graph.nodes]
        self.assertEqual(targets.count("hyper_parallel.megamoe_recompute_forward.default"), 1)
        self.assertEqual(targets.count("hyper_parallel.megamoe_recompute_backward.default"), 1)
