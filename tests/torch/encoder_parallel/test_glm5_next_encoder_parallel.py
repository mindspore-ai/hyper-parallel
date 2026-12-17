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
"""Launchers for the GLM-5.3-Flash vision encoder-parallel STs (NPU).

T3.1/T3.2/T3.4 run CP=2 on two cards; T3.3 runs CP=2/TP=2 and T3.5 runs
CP=4, each on four cards; T3.6 runs packed CP=2 on two cards.
"""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_HERE = Path(__file__).resolve().parent


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp2_parity():
    """Feature: CP=2 same-size image parity.

    Description: Two encoder ranks split two equal images; each image is owned
    by exactly one decoder rank.
    Expectation: Per-image features match the single-card baseline and both
    images are covered by the union of received records.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp2_parity", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp2_mixed():
    """Feature: CP=2 mixed-size image parity.

    Description: Image spans overlap only one decoder rank each.
    Expectation: The non-intersecting image never appears on rank 0 and both
    images keep their planned row counts.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp2_mixed", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp3_padding():
    """Feature: cp=3 padded shard.

    Description: One tiny image on three encoder ranks; the last rank holds
    zero valid rows.
    Expectation: Padding branch keeps a finite anchor, features match on the
    owner rank, and every visual parameter still gets a gradient.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp3_padding", num_proc=3)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_empty_bucket():
    """Feature: empty Bucket under TP=2.

    Description: One small image leaves Encoder-DP rank 1 with no work while
    its tp sibling never runs the connector.
    Expectation: Empty ranks keep a finite anchor, receive no records, and
    every visual parameter still gets a gradient.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_empty_bucket", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp2_grad_parity():
    """Feature: CP=2 gradient parity.

    Description: Backward through routed records on two ranks.
    Expectation: All-reduced parameter gradients match the per-rank native
    backward within the gradient thresholds.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp2_grad_parity", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_fsdp_units():
    """Feature: FSDP wrap units from the adapter policy.

    Description: Two ranks wrap the visual units and a stand-in decoder stack.
    Expectation: The unit list excludes the visual root, leads with vision in
    the execution order, and one forward/backward step yields all gradients.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_fsdp_units", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp2_packed():
    """Feature: CP=2 packed-attention parity.

    Description: Four equal images are packed and split, so each rank holds a
    different pair of images and slot ``k`` never names the same image twice.
    Expectation: Per-image features match the single-card baseline, proving the
    exchange gathers the whole shard instead of pairing segment slots.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp2_packed", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_cp4_smoke():
    """Feature: CP=4 encode smoke.

    Description: Four encoder ranks split two mixed-size images; spans keep
    every rank on the encode path.
    Expectation: Per-image features match the single-card baseline.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_cp4_smoke", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_glm5_next_multirow_sp():
    """Feature: Multi-row image injection with decoder CP2, TP2 and SP.

    Description: Route two images through Encoder-CP2 to the middle two ranks.
    Expectation: Both rows match native features and all ranks complete backward.
    """
    torchrun_case(str(_HERE / "_test_glm5_next_encoder_parallel.py"),
                  "test_glm5_next_multirow_sp", num_proc=4)
