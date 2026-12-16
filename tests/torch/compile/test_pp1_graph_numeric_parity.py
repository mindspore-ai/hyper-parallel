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
"""Numeric gradient-sync validation for graph FSDP/DDP/HSDP at ``pp_size=1``.

Drives a 4-rank worker through graph-mode training for DDP promotion
(``dp_shard=1``), HSDP (``dp_shard=2``) and FSDP (``dp_shard=4``). The synthetic
data is per-index distinct, so each data-parallel replica computes a different
local gradient; a missing gradient reduction then shows up as divergent replicas.

* DDP: every rank must hold identical full parameters after training.
* HSDP: ranks with the same ``fsdp_shard`` coordinate must agree on the shard.
* FSDP: each rank owns a distinct shard, so the run all-gathers its shards to
  full parameters and compares against the DDP trajectory (which is itself
  validated by cross-rank equality). All phases are graph mode, so the check is
  backend independent.

Each mode runs in its own ``torchrun`` invocation (clean process-group lifetime).
"""

from pathlib import Path
import os
import tempfile

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).with_name("_test_pp1_graph_numeric_parity.py"))
# Order matters: FSDP compares against the DDP reference written by the DDP run,
# so DDP must run first in the shared directory.
_MODES = ("ddp", "hsdp", "fsdp")


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_pp1_graph_numeric_parity() -> None:
    """Feature: graph FSDP/DDP/HSDP sync gradients under distinct per-rank data.

    Description:
        Train the toy pipeline example on 4 ranks at ``pp_size=1`` for
        ``dp_shard_size`` in {1, 2, 4} (DDP promotion / HSDP / FSDP). Per-index
        distinct data makes missing gradient reduction observable. DDP asserts
        all ranks agree on full params and publishes the reference; HSDP asserts
        the replicate copies of a shard agree; FSDP reconstructs full params from
        its shards and matches the DDP reference.
    Expectation: Worker exits with status 0 on every rank.
    """
    saved = {key: os.environ.get(key) for key in ("HP_PARITY_MODE", "HP_PARITY_DIR")}
    try:
        with tempfile.TemporaryDirectory(prefix="hp_parity_pp1_") as parity_dir:
            os.environ["HP_PARITY_DIR"] = parity_dir
            for mode in _MODES:
                os.environ["HP_PARITY_MODE"] = mode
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
