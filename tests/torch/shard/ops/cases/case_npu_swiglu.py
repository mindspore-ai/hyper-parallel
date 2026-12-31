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
"""Compare NPU SwiGLU with its dense result when the packed axis is local."""
import torch

from hyper_parallel.components.ops.impl.swiglu import _load_npu
from hyper_parallel.core.dtensor.placement_types import Shard
from tests.shard_ops.framework import CompareSpec, InputSpec, OpShardCase, register


def _npu_swiglu(value, dim):
    """Load the optional Ascend extension only for NPU runs."""
    import torch_npu  # pylint: disable=C0415
    return torch_npu.npu_swiglu(value, dim=dim)


def _rounded_swiglu(value, use_bf16=False):
    """Use the model adapter and its intermediate SiLU rounding on both paths."""
    # InputSpec uses NumPy, which has no native bfloat16 dtype.
    if use_bf16:
        value = value.to(torch.bfloat16)
    return _load_npu()(value)


register(OpShardCase(
    name="npu_swiglu_ops_rounded_fp16",
    fn=_rounded_swiglu,
    inputs=[InputSpec(shape=(4, 32), init="randn", seed=44, dtype="float16")],
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    tags=("npu_level0",),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))

register(OpShardCase(
    name="npu_swiglu_ops_rounded_bf16",
    fn=_rounded_swiglu,
    inputs=[InputSpec(shape=(4, 32), init="randn", seed=45, dtype="float32")],
    kwargs={"use_bf16": True},
    placements=[(Shard(0),)],
    compare=CompareSpec.equal(),
    tags=("npu_level0",),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))


register(OpShardCase(
    name="npu_swiglu_ops_dp",
    fn=_npu_swiglu,
    inputs=[InputSpec(shape=(4, 4), init="randn", seed=42)],
    placements=[(Shard(0),)],
    kwargs={"dim": -1},
    compare=CompareSpec.allclose(rtol=2e-5, atol=2e-5),
    tags=("npu_level0",),
    mesh_shape=(2,),
    mesh_dim_names=("dp",),
))

register(OpShardCase(
    name="npu_swiglu_ops_sequence",
    fn=_npu_swiglu,
    inputs=[InputSpec(shape=(2, 4, 16), init="randn", seed=43, dtype="float16")],
    placements=[(Shard(1),)],
    kwargs={"dim": 2},
    compare=CompareSpec.allclose(rtol=1e-3, atol=1e-3),
    tags=("npu_level0",),
    mesh_shape=(2,),
    mesh_dim_names=("sp",),
))
