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
"""Family execution contracts with a Torch stand-in for the optional NPU normalization kernel."""
import unittest
from unittest.mock import patch

import torch

from examples.torch.module_family.config import SwiGLUMLPConfig, SharedExpertConfig
from hyper_parallel.components.modules.common.rms_norm import RMSNorm, OffsetRMSNorm
from hyper_parallel.components.modules.mlp import SwiGLUMLP
from hyper_parallel.components.modules.moe.shared_expert import SharedExpert
from tests.common.mark_utils import arg_mark
from tests.common.rms_norm_reference import rms_norm_reference


class TestModuleFamilyExecution(unittest.TestCase):
    """Exercise independently usable public components with CPU autograd."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_native_components_forward_and_backward(self):
        """Feature: Module family execution.
        Description: Exercise direct construction and CPU autograd with a reference normalization kernel.
        Expectation: Normalization contracts and native MLP/shared components produce finite gradients.
        """
        modules = (
            RMSNorm(hidden_size=8, eps=1e-5),
            OffsetRMSNorm(hidden_size=8, eps=1e-5),
            SwiGLUMLP(config=SwiGLUMLPConfig(8, 12)),
            SharedExpert(config=SharedExpertConfig(8, 12, swiglu_limit=0.3)),
            SharedExpert(config=SharedExpertConfig(8, 12, swiglu_limit=0.3, activation_dtype="input")),
        )
        for module in modules:
            with self.subTest(module=type(module).__name__):
                values = torch.randn(3, 8, requires_grad=True)
                with patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                           side_effect=rms_norm_reference):
                    module(values).square().mean().backward()
                self.assertTrue(torch.isfinite(values.grad).all())
                self.assertTrue(all(parameter.grad is not None for parameter in module.parameters()))
