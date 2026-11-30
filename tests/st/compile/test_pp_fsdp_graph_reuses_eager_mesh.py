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
"""Graph-mode ``PP + FSDP`` must reuse the eager ``MeshContext`` topology.

Launches a 4-rank worker with mesh ``(pp=2, fsdp=2)`` on the config-driven toy
pipeline example. It asserts the graph compiler registers the *same* cross-stage
``pp`` and per-stage ``fsdp`` process groups as the eager ``MeshContext`` and
shards parameters over that shard group, then trains a few steps. This is the
structural half of "graph PP+FSDP aligns with eager"; full numerical trajectory
parity needs an eager-PP-capable model (only DeepSeek-V4.1 has an eager Trainer
pipeline adapter) and is covered by the model-training STs. The synthetic data is
per-index distinct so DP replicas compute different gradients (a missing DP
reduction is not masked by identical samples); the numerical check is loss
decrease. ``test_pp1_graph_numeric_parity`` covers DDP/HSDP gradient sync
numerically at ``pp_size=1``.
"""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_pp_fsdp_graph_reuses_eager_mesh() -> None:
    """Feature: graph PP+FSDP reuses the eager per-stage mesh and shard plan.

    Description:
        Run the toy pipeline example on 4 ranks with ``pp=2, fsdp=2``. At train
        end (process groups still live) compare the compiler's registered ``pp``
        and ``fsdp`` group ranks against ``MeshContext.pp_mesh`` and
        ``fsdp_non_moe_mesh['fsdp_shard']``, require physically sharded graph
        parameters, and check the loss trajectory is finite.
    Expectation: Worker exits with status 0 on every rank.
    """
    worker = str(Path(__file__).with_name("_test_pp_fsdp_graph_reuses_eager_mesh.py"))
    torchrun_case(
        file_name=worker,
        case_name="test_pp_fsdp_graph_reuses_eager_mesh",
        num_proc=4,
    )
