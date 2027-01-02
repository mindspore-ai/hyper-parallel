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

"""Distributed amax comparisons against native PyTorch."""
import torch

from hyper_parallel.core.dtensor.placement_types import Shard
from tests.shard_ops.framework import CompareSpec, InputSpec, OpShardCase, register


def _amax(x, dim, keepdim):
    return torch.amax(x, dim=dim, keepdim=keepdim)


register(OpShardCase(
    name="amax_ops_row_local",
    fn=_amax,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(0),)],
    kwargs={"dim": 1, "keepdim": False},
    compare=CompareSpec.equal(),
    tags=("cpu_level0", "npu_level0"),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))

register(OpShardCase(
    name="amax_ops_row_gather",
    fn=_amax,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(0),)],
    kwargs={"dim": 0, "keepdim": True},
    compare=CompareSpec.equal(),
    tags=("cpu_level0", "npu_level0"),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))

register(OpShardCase(
    name="amax_ops_column_gather",
    fn=_amax,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(1),)],
    kwargs={"dim": -1, "keepdim": False},
    compare=CompareSpec.equal(),
    tags=("cpu_level0", "npu_level0"),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))

register(OpShardCase(
    name="amax_ops_multi_axis",
    fn=_amax,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(1),)],
    kwargs={"dim": (1, 0), "keepdim": True},
    compare=CompareSpec.equal(),
    tags=("cpu_level0", "npu_level0"),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))
