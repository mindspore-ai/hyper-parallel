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
"""Thin launchers for packed KDA/GDN context parallelism."""
from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_linear_tnd_cpu():
    """Feature: TND CP.
    Description: Four-rank independent reference.
    Expectation: Isolated samples and gradients.
    """
    torchrun_case(str(Path(__file__).with_name("_test_linear_tnd.py")), "test_linear_tnd_gloo", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("workers", [4, 8])
def test_linear_tnd_npu(workers, monkeypatch):
    """Feature: Packed Triton KDA and GDN on four and eight ranks.
    Description: Replay two calls with different document boundaries, including documents split across ranks.
    Expectation: Outputs and gradients are finite, replay is exact and no gradient crosses a document reset.
    """
    monkeypatch.setenv("HCCL_DETERMINISTIC", "true")
    torchrun_case(str(Path(__file__).with_name("_test_linear_tnd.py")), "test_linear_tnd_npu", num_proc=workers)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_gdn_ascendc_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feature: Native GDN.
    Description: Dense/TND Ulysses and replay.
    Expectation: Exact core and reset parity.
    """
    if find_spec("fla_npu") is None:
        pytest.skip("Ascend C GDN requires the optional fla-npu package")
    monkeypatch.setenv("HCCL_DETERMINISTIC", "true")
    torchrun_case(str(Path(__file__).with_name("_test_gdn_ascendc.py")), "test_gdn_ascendc_ulysses", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_linear_attention_tp_sp_npu():
    """Feature: Linear-attention TP/SP.
    Description: TP2 CP2, GDN GVA and shared gates.
    Expectation: Correct gradients.
    """
    torchrun_case(str(Path(__file__).with_name("_test_linear_tnd.py")),
                  "test_linear_attention_tp_sp_npu", num_proc=4)
