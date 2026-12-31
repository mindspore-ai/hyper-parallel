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
"""Distributed unflatten cases with a full-tensor reference."""
import torch

from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from tests.shard_ops.framework import CompareSpec, InputSpec, OpShardCase, register


def _method(x):
    return x.unflatten(1, (2, 2))


def _sharded_axis(x):
    return torch.unflatten(input=x, dim=0, sizes=[-1, 2])


def _leading_one(x):
    return x.unflatten(dim=0, sizes=(1, 2, 2))


def _shift_shard(x):
    return torch.unflatten(x, -2, (2, -1))


def _replicate(x):
    return x.unflatten(-1, (-1, 2))


def _empty(x):
    return x.unflatten(1, (-1, 2))


def _hybrid(x):
    return torch.unflatten(x, -1, (-1, 2))

register(OpShardCase(
    name="unflatten_ops_method",
    fn=_method,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_sharded_axis",
    fn=_sharded_axis,
    inputs=[InputSpec(shape=(8, 4), init="arange")],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_leading_one",
    fn=_leading_one,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_shift_shard",
    fn=_shift_shard,
    inputs=[InputSpec(shape=(4, 4), init="arange")],
    placements=[(Shard(1),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_replicate",
    fn=_replicate,
    inputs=[InputSpec(shape=(4, 8), init="arange")],
    placements=[(Replicate(),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_empty",
    fn=_empty,
    inputs=[InputSpec(shape=(4, 0), init="arange")],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="unflatten_ops_hybrid",
    fn=_hybrid,
    inputs=[InputSpec(shape=(4, 8), init="arange")],
    placements=[(Shard(0), Shard(1))],
    compare=CompareSpec.equal(),
    mesh_shape=(2, 2),
    mesh_dim_names=("dp", "tp"),
    tags=("cpu_level0", "npu_level0"),
))
