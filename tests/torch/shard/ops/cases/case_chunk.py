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

"""Check every chunk against a dense reference, including its distribution."""
import torch

from hyper_parallel import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from tests.shard_ops.framework import CompareSpec, InputSpec, OpShardCase, register


def _check_chunks(x, outputs, placements, shapes):
    assert isinstance(outputs, tuple) and len(outputs) == len(shapes)
    if isinstance(x, DTensor):
        for part, shape in zip(outputs, shapes):
            assert isinstance(part, DTensor)
            assert tuple(part.shape) == shape
            assert tuple(part.placements) == placements
    return outputs


def _chunk_last(x):
    return _check_chunks(x, x.chunk(2, dim=-1), (Shard(0),), ((4, 2), (4, 2)))


def _chunk_uneven(x):
    return _check_chunks(x, torch.chunk(x, chunks=2, dim=1), (Shard(0),), ((4, 3), (4, 2)))


def _chunk_fewer(x):
    return _check_chunks(x, x.chunk(3, dim=1), (Shard(0),), ((4, 2), (4, 2)))


def _chunk_sharded(x):
    return _check_chunks(x, x.chunk(4), (Replicate(),), ((2, 4),) * 3)


def _chunk_uneven_rows(x):
    if not isinstance(x, DTensor):
        return x.chunk(2, dim=-1)
    mesh = x.device_mesh
    local = x.to_local().chunk(2, dim=0)[mesh.get_local_rank(0)]
    placements = (Shard(0, uneven_shard=True),)
    # Both ranks must report five rows even though they own three and two respectively.
    tensor = DTensor.from_local(local, mesh, placements, shape=x.shape)
    return _check_chunks(tensor, tensor.chunk(2, dim=-1), placements, ((5, 3), (5, 2)))


def _chunk_negative_shard(x):
    if isinstance(x, DTensor):
        x = DTensor.from_local(x.to_local(), x.device_mesh, (Shard(-1),), shape=x.shape, stride=(6, 1))
    return _check_chunks(x, x.chunk(2, dim=-1), (Replicate(),), ((4, 3), (4, 3)))


def _chunk_mixed(x):
    """Check column chunks and TP gradients while preserving uneven row shards."""
    if not isinstance(x, DTensor):
        return x.chunk(2, dim=1)
    mesh = x.device_mesh
    dp, tp = mesh.get_local_rank(0), mesh.get_local_rank(1)
    rows = x.to_local().chunk(2, dim=0)[dp]
    local = rows.chunk(2, dim=1)[tp].contiguous().requires_grad_()
    uneven = Shard(0, uneven_shard=True)
    tensor = DTensor.from_local(local, mesh, (uneven, Shard(1)), shape=x.shape)
    placements = (uneven, Replicate())
    outputs = _check_chunks(tensor, tensor.chunk(2, dim=1), placements, ((5, 4), (5, 4)))
    # Sum the two TP replicas' gradients, without mixing different DP rows.
    loss = sum((i + 1) * part.to_local().sum() for i, part in enumerate(outputs))
    loss.mul(mesh.rank + 1).backward()
    expected = (tp + 1) * (4 * dp + 3)
    torch.testing.assert_close(local.grad, torch.full_like(local, expected), rtol=0, atol=0)
    return tuple(DTensor.from_local(part.to_local().detach(), mesh, placements, shape=part.shape)
                 for part in outputs)


register(OpShardCase(
    name="chunk_ops_mixed",
    fn=_chunk_mixed,
    inputs=[InputSpec(shape=(5, 8), init="randn", seed=48)],
    placements=[(Replicate(), Replicate())],
    compare=CompareSpec.equal(),
    mesh_shape=(2, 2),
    mesh_dim_names=("dp", "tp"),
    tags=("cpu_level0", "npu_level0"),
))


register(OpShardCase(
    name="chunk_ops_uneven_rows",
    fn=_chunk_uneven_rows,
    inputs=[InputSpec(shape=(5, 5), init="randn", seed=46)],
    placements=[(Replicate(),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="chunk_ops_negative_shard",
    fn=_chunk_negative_shard,
    inputs=[InputSpec(shape=(4, 6), init="randn", seed=47)],
    placements=[(Shard(1),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))


register(OpShardCase(
    name="chunk_ops_last_dim",
    fn=_chunk_last,
    inputs=[InputSpec(shape=(4, 4), init="randn", seed=42)],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="chunk_ops_uneven",
    fn=_chunk_uneven,
    inputs=[InputSpec(shape=(4, 5), init="randn", seed=43)],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="chunk_ops_fewer_outputs",
    fn=_chunk_fewer,
    inputs=[InputSpec(shape=(4, 4), init="randn", seed=44)],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))

register(OpShardCase(
    name="chunk_ops_sharded_axis",
    fn=_chunk_sharded,
    inputs=[InputSpec(shape=(6, 4), init="randn", seed=45)],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
    tags=("cpu_level0", "npu_level0"),
))
