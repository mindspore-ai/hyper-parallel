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
"""Regression tests for optional cuDNN support in Trainer seeding."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hyper_parallel.trainer.runtime import random as runtime_random


class TestFullDeterminism(unittest.TestCase):
    """Exercise backend-specific settings without initializing accelerators."""

    def test_npu_without_cudnn(self) -> None:
        """
        Feature: Trainer deterministic seeding on NPU.
        Description: Enable determinism with cuDNN missing or set to None.
        Expectation: NPU seeding and deterministic controls still run.
        """
        for backends in (SimpleNamespace(), SimpleNamespace(cudnn=None)):
            torch_mock = Mock(backends=backends)
            with self.subTest(backends=backends), patch.dict(os.environ), patch.multiple(
                runtime_random, torch=torch_mock, IS_NPU_AVAILABLE=True, random=Mock(), np=Mock()
            ):
                runtime_random.set_seed(77, full_determinism=True)
                torch_mock.use_deterministic_algorithms.assert_called_once_with(True, warn_only=True)
                torch_mock.npu.manual_seed.assert_called_once_with(77)
                torch_mock.npu.manual_seed_all.assert_called_once_with(77)
                self.assertEqual(os.environ["CLOSE_MATMUL_K_SHIFT"], "1")
                self.assertEqual(os.environ["NCCL_DETERMINISTIC"], "true")

    @patch.dict(os.environ)
    def test_cuda_with_cudnn(self) -> None:
        """
        Feature: Trainer deterministic seeding on CUDA.
        Description: Enable determinism with cuDNN present.
        Expectation: Preserve all three cuDNN flags and CUDA seed calls.
        """
        cudnn = SimpleNamespace(deterministic=False, benchmark=True, enabled=True)
        torch_mock = Mock(backends=SimpleNamespace(cudnn=cudnn))
        with patch.multiple(runtime_random, torch=torch_mock, IS_NPU_AVAILABLE=False, random=Mock(), np=Mock()):
            runtime_random.set_seed(77, full_determinism=True)
        self.assertTrue(cudnn.deterministic)
        self.assertFalse(cudnn.benchmark)
        self.assertFalse(cudnn.enabled)
        torch_mock.cuda.manual_seed.assert_called_once_with(77)
        torch_mock.cuda.manual_seed_all.assert_called_once_with(77)
        torch_mock.npu.manual_seed.assert_not_called()
        torch_mock.npu.manual_seed_all.assert_not_called()
