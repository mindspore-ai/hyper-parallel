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
"""Launch the CPU routing test without importing the framework on the parent."""
from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_lego_gloo():
    """
    Feature: LEGO Ragged feature exchange
    Description: Exchange unequal feature slices across two CPU ranks.
    Expectation: Backward returns the expected gradients including for empty slices.
    """
    worker = Path(__file__).with_name("_test_lego_gloo.py")
    torchrun_case(file_name=str(worker), case_name="test_routed_step", num_proc=2)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_omni_encoder_parallel() -> None:
    """
    Feature: LEGO with multimodal encoder parallelism
    Description: Run grouped vision and audio, including empty workers, with two Gloo ranks.
    Expectation: The logits and reduced gradients agree with ordinary execution.
    """
    worker = Path(__file__).with_name("_test_omni_parallel.py")
    torchrun_case(file_name=str(worker), case_name="test_parallel_omni", num_proc=2)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen4_moe_encoder_parallel():
    """Compare Qwen4-MoE image outputs and gradients under its optional Transformers environment."""
    package = find_spec("transformers")
    if package is None or not (Path(package.origin).parent / "models" / "qwen4_moe").is_dir():
        pytest.skip("Requires the Qwen4-MoE Transformers environment")
    worker = Path(__file__).with_name("_test_omni_parallel.py")
    torchrun_case(file_name=str(worker), case_name="test_parallel_qwen4_moe", num_proc=2)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_lego_empty_audio_replica() -> None:
    """Keep text-only replicas in step with replicas that split an audio clip."""
    worker = Path(__file__).with_name("_test_omni_parallel.py")
    torchrun_case(file_name=str(worker), case_name="test_audio_empty_replica", num_proc=4)
