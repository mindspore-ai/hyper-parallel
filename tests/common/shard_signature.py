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
"""Numerical signature checks through real DTensor dispatch on a mocked CPU mesh."""
from typing import Callable
from unittest.mock import patch

import torch

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh, _DEVICE_MESH_MAP
from hyper_parallel.core.dtensor.dtensor import DTensor, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.core.shard._op_dispatch import LayoutCacheManager
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS


def _local_outputs(output):
    if isinstance(output, (tuple, list)):
        return tuple(_local_outputs(value) for value in output)
    if not isinstance(output, DTensor):
        raise AssertionError(f"Expected a DTensor output, got {type(output)}")
    return output.to_local()


def check_torch_signature(call: Callable, *inputs: torch.Tensor) -> None:
    """Compare a public Torch call with its DTensor equivalent, including cache hits.

    Args:
        call: Function receiving tensors and invoking the API under test.
        *inputs: CPU reference tensors; all are replicated onto a mocked mesh.
    """
    cache = LayoutCacheManager.get_instance()
    EXISTING_COMM_GROUPS.clear()
    _DEVICE_MESH_MAP.clear()
    _LAYOUT_CACHE.clear()
    cache.clear_cache()
    try:
        expected = call(*inputs)
        if isinstance(expected, (tuple, list)):
            expected = tuple(expected)
        with patch("hyper_parallel.core.dtensor.device_mesh.dist") as mock_dist, \
                patch("hyper_parallel.core.dtensor.device_mesh._utils"):
            mock_dist.get_rank.return_value = 0
            mock_dist.get_world_size.return_value = 2
            mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), init_backend=False)
            distributed = [DTensor.from_local(value.clone(), mesh, (Replicate(),)) for value in inputs]
            for _ in range(2):
                actual = _local_outputs(call(*distributed))
                torch.testing.assert_close(actual, expected)
    finally:
        cache.clear_cache()
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()
