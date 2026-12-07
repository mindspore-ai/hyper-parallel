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
"""Regression test for sharded Muon checkpoint momentum replicas."""
from collections import defaultdict
from unittest.mock import patch

import pytest
import torch

from hyper_parallel import DTensor, DeviceMesh, Replicate, Shard, SkipDTensorDispatch
from hyper_parallel.core.distributed_checkpoint.standard_planner import StandardSavePlanner
from hyper_parallel.core.distributed_checkpoint.utils import plan_ownership_masks
from hyper_parallel.core.optimizer.muon import Muon
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("local_gradient", [False, True])
def test_bfloat16_momentum_replica_matches_owner_checkpoint_metadata(local_gradient):
    """Feature: HSDP Muon checkpoint state replication.
    Description: Build DCP plans using distributed and local gradients for one BF16 shard.
    Expectation: Both use BF16 and DCP deduplicates their shared metadata index.
    """
    mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=("replicate", "shard"), _init_backend=False)
    plans = []
    for rank in (0, 2):
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=rank):
            param = torch.nn.Parameter(DTensor.from_local(
                torch.ones((2, 2), dtype=torch.bfloat16), mesh,
                (Replicate(), Shard(0)), shape=(4, 2), stride=(2, 1),
            ))
            optimizer = Muon.__new__(Muon)
            optimizer.state = defaultdict(dict)
            optimizer._param_to_broadcast_info = {param: ((0,), (None,))}  # pylint: disable=protected-access
            optimizer.momentum_update_fn = None
            optimizer._update_muon_momentum_mode = "legacy"  # pylint: disable=protected-access
            if rank == 0:
                no_skip = None if local_gradient else {torch.zeros_like}
                with SkipDTensorDispatch(no_skip=no_skip):
                    param.grad = torch.zeros_like(param)
                    optimizer._update_muon_momentum(  # pylint: disable=protected-access
                        {"momentum": 0.95, "nesterov": True}, [param],
                    )
            tensors = optimizer._collect_broadcast_tensors(  # pylint: disable=protected-access
                "state", ["momentum_buffer"],
            )
            assert list(tensors) == [((0,), torch.bfloat16, (None,))]
            planner = StandardSavePlanner()
            planner.configure_planner(
                {"optimizer.state.gate.weight.momentum_buffer": optimizer.state[param]["momentum_buffer"]},
                rank=rank,
            )
            plans.append(planner.build_local_plan())

    assert plan_ownership_masks(plans) == [bytearray((1,)), bytearray((0,))]
