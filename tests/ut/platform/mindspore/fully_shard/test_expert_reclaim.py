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
"""Exercise expert parameter storage and saved views on a MindSpore CPU backend."""
# pylint: disable=protected-access
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.hsdp_utils import FullyShardParamMode, ParamModuleInfo, ShardedState
from hyper_parallel.core.fully_shard.utils import FSDPMeshInfo
from hyper_parallel.platform import get_platform
from hyper_parallel.platform.mindspore.fully_shard._version_utils import copy_without_bumping_version
from hyper_parallel.platform.mindspore.fully_shard.param import MindSporeHSDPParamV2, _NoOpAllGatherHandle
from hyper_parallel.platform.mindspore.fully_shard.param_group import AllGatherMetadata, AllGatherResult, HSDPParamGroup


@pytest.fixture(autouse=True)
def _cpu_dtensor(monkeypatch):
    """Avoid DTensorBase's automatic Ascend placement, retaining real tensors and views."""
    original_to = ms.Tensor.to

    def keep_on_cpu(tensor, device, *args, **kwargs):
        if isinstance(device, str) and device == "Ascend":
            return tensor
        return original_to(tensor, device, *args, **kwargs)

    monkeypatch.setattr(ms.Tensor, "to", keep_on_cpu)
    monkeypatch.setenv("HP_EXPERT_RECLAIM", "1")


def _make_expert(shape=(3, 8, 5), world=2, dim=1, name="mlp.experts.weight1", dtype=ms.float32):
    """Skip distributed group construction and provide one member of an EP mesh."""
    with patch.object(get_platform(), "get_rank", return_value=0):
        mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("ep",), _init_backend=False)
    mesh_info = object.__new__(FSDPMeshInfo)
    mesh_info.shard_mesh_size = world
    module = ParamModuleInfo(ms.nn.Cell(), name.split(".")[-1])
    with patch.object(MindSporeHSDPParamV2, "_init_sharded_param"), \
            patch.object(MindSporeHSDPParamV2, "_init_group_infos"):
        param = MindSporeHSDPParamV2(
            ms.Parameter(ms.Tensor([0.])), module, mesh_info, param_mode=FullyShardParamMode.DTENSOR_UNIFIED
        )
    param.is_sharded = world > 1
    param.hsdp_placement = Shard(dim)
    param._orig_param_is_dtensor = True
    param._orig_size = shape
    param._orig_dtensor_mesh = mesh
    param._orig_dtensor_placements = (Shard(0),)
    shard_shape = list(shape)
    shard_shape[dim] //= world
    shard = ms.Tensor(np.zeros(shard_shape, np.float32), dtype)
    param.sharded_param = SimpleNamespace(name=name, requires_grad=True, _local_tensor=shard)
    param.sharded_state = ShardedState.SHARDED
    param.all_gather_outputs = [ms.mint.empty((int(np.prod(shape)),), dtype=dtype)]
    return param


def _gather(param, values, fused=False):
    """Populate the rank-major gather only when its handle is waited."""
    dim = param.hsdp_placement.dim
    blocks = np.split(values, param.shard_world_size, axis=dim)
    output = param.all_gather_outputs[0]
    packed = ms.Tensor(np.concatenate(blocks, axis=0).reshape(-1), output.dtype)
    if fused:
        group = object.__new__(HSDPParamGroup)
        group.hsdp_params = [param]
        group.shard_world_size = param.shard_world_size
        group.ag_output = ms.mint.empty(packed.shape, dtype=packed.dtype)
        count = values.size // group.shard_world_size
        metadata = AllGatherMetadata([[packed.dtype]], [[count]], packed.dtype, [count], count)
        handle = _NoOpAllGatherHandle(lambda: copy_without_bumping_version(group.ag_output, packed))
        group._result = AllGatherResult(group.ag_output, metadata, handle)
        group.wait_for_unshard()
        assert group.ag_output.untyped_storage().size() == 0
    else:
        param.alloc_all_gather_outputs()
        param.prefetch_handle = _NoOpAllGatherHandle(lambda: copy_without_bumping_version(output, packed))
        param.wait_for_unshard()
        assert param.prefetch_handle is None


@pytest.mark.parametrize("shape,world,dtype,fused", [
    ((3, 8, 5), 2, ms.float32, False),
    ((5, 12, 3), 4, ms.bfloat16, True),
    ((1, 16, 4), 8, ms.bfloat16, False),
])
def test_refill_saved_expert_views(shape, world, dtype, fused) -> None:
    """Reconstruction preserves Parameter identity, prior views, versions and local shards."""
    param = _make_expert(shape, world, dtype=dtype)
    expected = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    _gather(param, expected, fused)
    wrapper = param.unsharded_param
    saved = wrapper.to_local().view(-1)
    version = saved._version
    for update in range(1, 4):
        param.to_sharded()
        assert param._module_info.module._params["weight1"] is param.sharded_param
        assert wrapper.untyped_storage().size() == 0
        assert saved.untyped_storage().size() == 0
        assert param.all_gather_outputs[0].untyped_storage().size() == 0
        param.free_unsharded_param()  # Idempotent cleanup.
        _gather(param, expected + update, fused)
        assert param._module_info.module._params["weight1"] is wrapper
        assert param.unsharded_param is wrapper
        assert saved._version == version
        assert saved.untyped_storage().data_ptr() == wrapper.untyped_storage().data_ptr()
        np.testing.assert_array_equal(saved.float().asnumpy(), (expected + update).reshape(-1))
        np.testing.assert_array_equal(param._sharded_local_tensor.float().asnumpy(), 0)


def test_saved_weight_survives_backward_unshard() -> None:
    """The input gradient uses the saved expert view after forward reshard and refill."""
    param = _make_expert(name="experts.weight2")
    values = np.arange(120, dtype=np.float32).reshape(3, 8, 5)
    _gather(param, values)

    def loss(inputs, weight):
        result = (inputs * weight.view(3, 40)).sum()
        param.to_sharded()
        _gather(param, values)
        return result

    inputs = np.arange(120, dtype=np.float32).reshape(3, 40) * 0.4
    dx, dw = ms.grad(loss, (0, 1))(ms.Tensor(inputs), param.unsharded_param.to_local())
    np.testing.assert_array_equal(dx.asnumpy(), values.reshape(3, 40))
    np.testing.assert_array_equal(dw.asnumpy(), inputs.reshape(3, 8, 5))


@pytest.mark.parametrize("case", ["default", "disabled", "shared", "offload", "dense", "lora", "dim0", "single"])
def test_preserve_existing_storage_policy(monkeypatch, case) -> None:
    """Only non-shared dim-1 grouped experts participate when explicitly enabled."""
    if case == "default":
        monkeypatch.delenv("HP_EXPERT_RECLAIM")
    if case == "disabled":
        monkeypatch.setenv("HP_EXPERT_RECLAIM", "0")
    name = {"dense": "mlp.weight1", "lora": "experts.weight1_lora_a"}.get(case, "experts.weight2")
    param = _make_expert((4, 8, 5), world=1 if case == "single" else 2, dim=0 if case == "dim0" else 1, name=name)
    if case == "shared":
        param._module_info.shared_modules.append(ms.nn.Cell())
        param._module_info.shared_param_names.append("tied")
    param.offload_to_cpu = case == "offload"
    _gather(param, np.arange(160, dtype=np.float32).reshape(4, 8, 5))
    assert param._expert_buffer is None
    param.to_sharded()
    expected_bytes = 0 if case in ("dim0", "single") else 160 * 4
    assert param.unsharded_param.to_local().untyped_storage().size() == expected_bytes


def test_cross_stream_release() -> None:
    """The allocating stream waits on a different consumer before recycling the buffer."""
    param = _make_expert()
    _gather(param, np.zeros(param._orig_size, np.float32))
    owner, consumer = MagicMock(), MagicMock()
    param._expert_buffer.owner_stream = owner
    with patch.object(param._expert_buffer, "_current_stream", return_value=consumer):
        param.to_sharded()
    owner.wait_stream.assert_called_once_with(consumer)
    assert param._expert_buffer.storage.size() == 0


def test_reject_unexpected_gather_dtype() -> None:
    """A different collective dtype cannot be written to a saved expert view."""
    param = _make_expert()
    _gather(param, np.zeros(param._orig_size, np.float32))
    param.to_sharded()
    param.all_gather_outputs = [ms.mint.empty((120,), dtype=ms.bfloat16)]
    with pytest.raises(RuntimeError, match="layout changed"):
        param.init_unsharded_param()
    assert param._expert_buffer.storage.size() == 0


def test_skip_collective_storage_alias() -> None:
    """An unpack result sharing the collective output must never have two owners."""
    param = _make_expert()
    gathered = param.all_gather_outputs[0]
    param._unsharded_param = SimpleNamespace(to_local=lambda: gathered.view(param._orig_size))
    param._track_expert_unpack()
    assert param._expert_buffer is None
    assert gathered.untyped_storage().size() == 120 * 4
