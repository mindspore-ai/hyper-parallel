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

"""Learned compression precision and input contracts."""

import unittest

import torch

from hyper_parallel.components.ops import csa2_compressor
from tests.common.op_precision import check_case
from tests.common.mark_utils import arg_mark
from tests.common.op_precision_suite import precision_cases


class TestCSA2Compressor(unittest.TestCase):
    """Check projection/pooling independently of normalization and document transport."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
    def test_native_forward_and_gradients(self) -> None:
        """
        Feature: CSA2 Compressor precision.
        Description: Compare pooled values and every differentiable input against an independent formula.
        Expectation: All dtypes pass the shared precision check, including empty owners.
        """
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("csa2_compressor", dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_case(case)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
    def test_reject_partial_groups(self) -> None:
        """
        Feature: CSA2 Compressor input contract.
        Description: Pass a sequence ending with an incomplete compression group.
        Expectation: The operator raises ValueError instead of mixing document tails.
        """
        with self.assertRaisesRegex(ValueError, "complete groups"):
            csa2_compressor(torch.zeros(1, 3, 16), torch.zeros(8, 16), torch.zeros(8, 16), 2)
