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
"""Regression coverage for OpSelect calls under the device-free census."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.auto_parallel._npu_contracts import npu_contracts
from hyper_parallel.components.ops import ops, rms_norm


class TestOpSelectContracts(unittest.TestCase):
    """Census contracts must honor selections and leave runtime resolution intact."""

    def test_op_select_contracts_do_not_leak_into_runtime(self) -> None:
        """CPU fake calls use fused contracts without reusing or poisoning runtime caches."""
        previous = ops.get_backends()
        self.addCleanup(ops.set_backends, previous)
        ops.set_backends({"rms_norm": "auto"})
        rows = torch.randn(2, 8, dtype=torch.bfloat16)
        weight = torch.ones(8, dtype=torch.bfloat16)
        expected = rms_norm(rows, weight)
        used = ops.used_backends()
        with npu_contracts() as stand_in, patch.object(stand_in, "npu_rms_norm",
                                                       wraps=stand_in.npu_rms_norm) as kernel:
            self.assertEqual(rms_norm(rows, weight).shape, rows.shape)
            kernel.assert_called_once()
        self.assertEqual(ops.used_backends(), used)
        torch.testing.assert_close(rms_norm(rows, weight), expected, rtol=0, atol=0)
        ops.set_backends({"rms_norm": "native"})
        with npu_contracts() as stand_in, patch.object(stand_in, "npu_rms_norm",
                                                       side_effect=AssertionError("native requested")):
            torch.testing.assert_close(rms_norm(rows, weight), expected, rtol=0, atol=0)
