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
"""Inductor lowering of partitioned activation-offload graphs."""

import unittest

import torch

from hyper_parallel.auto_parallel.hyper_offload import OffloadBackend, OffloadConfig


class TestInductorReplay(unittest.TestCase):
    """Retain multi-input backward calling conventions across repeated executions."""

    def tearDown(self) -> None:
        """Keep Dynamo state independent of neighboring backend cases."""
        torch._dynamo.reset()

    def test_default_inductor_compiler(self) -> None:
        """Compile both partitioned graphs and reuse their boxed calls across steps."""
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0))
        compiled = torch.compile(lambda value: value.sin().cos().sum(), backend=backend, fullgraph=True)
        for _ in range(3):
            value = torch.randn(8, requires_grad=True)
            expected = -(value.sin().sin() * value.cos())
            compiled(value).backward()
            torch.testing.assert_close(value.grad, expected)
        self.assertEqual(len(backend.plans), 1)
        self.assertTrue(backend.plans[0].selected)
