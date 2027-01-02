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
"""Device-free launcher for the QAT Family A5 cases."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_qat_family() -> None:
    """
    Feature: QAT selection through Module Family.
    Description: Compare Family and direct strategy training for named W8/native W4/fake W4/HiF8 schemes.
    Expectation: Ten steps preserve outputs, gradients and updates exactly.
    """
    torchrun_case(str(Path(__file__).with_name("_test_qat_family.py")), "test_qat_family", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_family_meta_init_and_loaded_weights() -> None:
    """
    Feature: Unified ModuleFamily meta initialization, loaded weights, and checkpoint resume.
    Description: Exercise W8A8, W4A8, Fake-W4A8, and HiF8 under meta random init and loaded-weight flows.
    Expectation: Weights materialize/train cleanly, loaded weights stay intact, and checkpoint reload matches.
    """
    torchrun_case(
        str(Path(__file__).with_name("_test_qat_family.py")),
        "test_family_meta_init_and_loaded_weights",
        num_proc=1,
    )


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_scheme_fused_mxfp8() -> None:
    """
    Feature: Named MXFP8 scheme with optional fusion.
    Description: Compare routed training against the existing flag-selected fused implementation.
    Expectation: Ten steps match exactly and execute real fused kernels.
    """
    torchrun_case(str(Path(__file__).with_name("_test_qat_family.py")), "test_scheme_fused_mxfp8", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_deepseek_qat_family() -> None:
    """
    Feature: Non-fused V4.1 expert training through Module Family.
    Description: Native clipped SwiGLU and the existing W8/native W4/fake W4 strategies form the reference.
    Expectation: Ten steps match outputs, input/weight gradients and updates exactly, including clipping.
    """
    torchrun_case(str(Path(__file__).with_name("_test_deepseek_qat_family.py")), "test_deepseek_qat_family", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_deepseek_fused_mxfp8() -> None:
    """
    Feature: Clipped V4.1 MXFP8 fusion through Module Family.
    Description: Train native clipped experts with an empty expert and observe both CANN kernels.
    Expectation: Ten steps retain finite gradients, update weights, and save physical tensors for hooks.
    """
    torchrun_case(str(Path(__file__).with_name("_test_deepseek_qat_family.py")),
                  "test_deepseek_fused_mxfp8", num_proc=1)
