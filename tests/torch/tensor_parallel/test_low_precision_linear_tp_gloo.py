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
"""Pytest launcher for LowPrecisionLinear TP/SP/FSDP2 CPU Gloo integration tests."""

from pathlib import Path

from tests.common.mark_utils import arg_mark
from tests.common.parallel_case import TorchCase, parallel_run

_WORKER = str(Path(__file__).resolve().parent / "_test_low_precision_linear_tp_gloo.py")


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_low_precision_linear_tp_gloo() -> None:
    """
    Feature: LowPrecisionLinear TP/SP dual-mode parity and FSDP2+TP persistent quantized weights on CPU Gloo
    Description:
        1. test_tp2_sp_and_dual_mode_parity (2 ranks: TP=2, SP=False/True, production & validate)
        2. test_fsdp2_tp2_persistent_quantized_weights (4 ranks: dp_shard=2 x tp=2, SP=False/True)
    Expectation: Run success with exact output, gradient, and checkpoint resume parity.
    """
    parallel_run([
        TorchCase(_WORKER, "test_tp2_sp_and_dual_mode_parity", num_proc=2),
        TorchCase(_WORKER, "test_fsdp2_tp2_persistent_quantized_weights", num_proc=4),
    ])
