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
"""Launchers for the Qwen4Exp vision encoder-parallel STs.

This file must not import ``torch`` / ``hyper_parallel``: it is collected on
machines without an accelerator. Card counts follow the task book:

    T3.1 CP=2 parity          2 cards
    T3.2 CP=2 mixed           2 cards
    T3.2-variant CP=3 padding 3 cards
    T3.3 empty bucket         4 cards
    T3.4 CP=2 grad parity     2 cards
    T3.5 CP=4 smoke           4 cards
    T4.3 FSDP units           2 cards

The 4-card cases need one node slice of at least 4 devices; with fewer free
devices the evidence script records ``BLOCKED`` and exits 123.
"""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_HERE = Path(__file__).resolve().parent
_WORKER = str(_HERE / "_test_qwen4_exp_encoder_parallel.py")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp2_transport():
    """Check global token restoration and cross-shard image fusion with the real transport."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp2_transport", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp2_packed_sharded():
    """Validate packed vision, sharded projection and local fusion on two cards."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp2_packed_sharded", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp2_parity():
    """T3.1: CP=2 same-size image parity."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp2_parity", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp2_mixed():
    """T3.2: CP=2 mixed-size image parity."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp2_mixed", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp3_padding():
    """T3.2-variant: CP=3 leaves rank 2 fully padded."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp3_padding", num_proc=3)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_empty_bucket():
    """T3.3: tp=2 empty Encoder-DP ranks keep connector gradients."""
    torchrun_case(_WORKER, "test_qwen4_exp_empty_bucket", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp2_grad_parity():
    """T3.4: CP=2 gradient parity against native backward."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp2_grad_parity", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_cp4_smoke():
    """T3.5: CP=4 smoke with mixed-size images."""
    torchrun_case(_WORKER, "test_qwen4_exp_cp4_smoke", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_qwen4_exp_fsdp_units():
    """T4.3: FSDP wrap units follow the adapter policy and run a step."""
    torchrun_case(_WORKER, "test_qwen4_exp_fsdp_units", num_proc=2)
