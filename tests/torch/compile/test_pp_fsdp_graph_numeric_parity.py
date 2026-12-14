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
"""Numeric ``PP=2 x FSDP=2`` update parity against a ``PP=2`` DDP baseline.

Drives a 4-rank worker through graph-mode training for the DDP baseline
(``dp_shard_size=1`` -> per-stage replicate promotion) and FSDP (``dp_shard=2``)
on the same ``pp=2`` split. After the optimizer step the FSDP phase all-gathers
its per-stage shards and compares them against the DDP reference, so a
mis-staged gradient reduction, wrong per-stage group or wrong scaling shows up as
divergent parameters instead of silently passing the structural ST.

The DDP phase runs first in a shared directory so the FSDP phase can read the
trusted per-stage reference.
"""

from pathlib import Path
import os
import tempfile

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).with_name("_test_pp_fsdp_graph_numeric_parity.py"))
_MODES = ("ddp", "fsdp")


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_pp_fsdp_graph_numeric_parity() -> None:
    """Feature: graph PP+FSDP parameter update matches an equivalent PP+DDP run.

    Description:
        Train the toy pipeline example on 4 ranks with ``pp_size=2``. The ddp
        phase (``dp_shard_size=1``) publishes the per-stage full parameters after
        an optimizer step; the fsdp phase (``dp_shard_size=2``) gathers its shards
        and must match those parameters. Both runs use the same seed, data lanes
        and micro-batch schedule, so only the DP reduction strategy differs.
    Expectation: Worker exits with status 0 on every rank.
    """
    saved = {key: os.environ.get(key) for key in ("HP_PP_PARITY_MODE", "HP_PP_PARITY_DIR")}
    try:
        with tempfile.TemporaryDirectory(prefix="hp_parity_pp_fsdp_") as parity_dir:
            os.environ["HP_PP_PARITY_DIR"] = parity_dir
            for mode in _MODES:
                os.environ["HP_PP_PARITY_MODE"] = mode
                torchrun_case(
                    file_name=_WORKER,
                    case_name="test_capture_and_compare",
                    num_proc=4,
                )
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
