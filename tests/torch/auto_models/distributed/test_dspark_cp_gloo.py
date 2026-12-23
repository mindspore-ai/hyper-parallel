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
"""Launch the DSpark context parallel correctness test on CPU."""
from pathlib import Path

from tests.common.mark_utils import arg_mark
from tests.common.parallel_case import TorchCase, parallel_run


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_dspark_cp_gloo():
    """
    Feature: DSpark training with CP, SP and both together.
    Description: Compare distributed draft loss, supervision, and gradients with a single sequence.
    Expectation: Packed and unpacked inputs match the unsharded baseline.
    """
    worker = Path(__file__).with_name("_test_dspark_cp_gloo.py").resolve()
    for size in (2, 4):
        parallel_run([TorchCase(str(worker), "test_dspark_cp", num_proc=size)])
