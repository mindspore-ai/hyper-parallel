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
"""Standalone family autograd with a CPU stand-in for the fused normalization kernel."""
import unittest
from unittest.mock import patch

import torch

from examples.torch.module_family.config import RMSNormConfig, SwiGLUMLPConfig, SharedExpertConfig
from hyper_parallel.components.modules.common.rms_norm import RMSNorm, OffsetRMSNorm
from hyper_parallel.components.modules.mlp import SwiGLUMLP
from hyper_parallel.components.modules.moe.shared_expert import SharedExpert
from tests.common.mark_utils import arg_mark


class TestModuleFamilyExecution(unittest.TestCase):
    """Exercise independently usable public components with CPU autograd."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_components_forward_and_backward(self):
        """Feature: Module family execution.
        Description: Direct construction executes and differentiates without a global operator runtime.
        Expectation: Native components forward and backward.
        """
        modules = (
            RMSNorm(config=RMSNormConfig(8), use_fused_ops=True),
            OffsetRMSNorm(config=RMSNormConfig(8), use_fused_ops=True),
            SwiGLUMLP(config=SwiGLUMLPConfig(8, 12)),
            SharedExpert(config=SharedExpertConfig(8, 12, swiglu_limit=0.3)),
            SharedExpert(config=SharedExpertConfig(8, 12, swiglu_limit=0.3, activation_dtype="input")),
        )
        def reference_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            """Emulate the fused kernel's output contract on CPU."""
            return torch.nn.functional.rms_norm(x.float(), weight.shape, weight.float(), eps).to(x.dtype)

        for module in modules:
            with self.subTest(module=type(module).__name__), patch(
                "hyper_parallel.components.modules.common.rms_norm._rms_norm", side_effect=reference_kernel,
            ):
                values = torch.randn(3, 8, requires_grad=True)
                module(values).square().mean().backward()
                self.assertTrue(torch.isfinite(values.grad).all())
                self.assertTrue(all(parameter.grad is not None for parameter in module.parameters()))
