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

"""Native gdn forward and gradient precision contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops._linear_attention import gated_delta_net as gdn
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestGdnPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("gdn", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)


class TestGdnAvailability(unittest.TestCase):
    """Keep tensor checks independent of the cached dependency probe."""

    def setUp(self) -> None:
        clear = gdn._triton_gdn_dependencies_available.cache_clear
        clear()
        self.addCleanup(clear)

    def test_cached_dependencies_still_validate_inputs(self) -> None:
        """Reject invalid calls even after a successful environment check."""
        with patch.object(gdn, "importlib") as deps:
            deps.metadata.version.return_value = "3.6.0.post2"
            self.assertTrue(gdn.is_triton_gdn_available())
            self.assertTrue(gdn.is_triton_gdn_available())
            self.assertFalse(gdn.is_triton_gdn_available(chunk_size=32))
            self.assertFalse(gdn.is_triton_gdn_available(query=torch.empty(1)))
            deps.metadata.version.assert_called_once_with("triton-ascend")

    def test_unsupported_version(self) -> None:
        """Cache a failed version check without importing Triton."""
        with patch.object(gdn, "importlib") as deps:
            deps.metadata.version.return_value = "3.5.0"
            self.assertFalse(gdn.is_triton_gdn_available())
            self.assertFalse(gdn.is_triton_gdn_available())
            deps.metadata.version.assert_called_once_with("triton-ascend")
            deps.import_module.assert_not_called()
