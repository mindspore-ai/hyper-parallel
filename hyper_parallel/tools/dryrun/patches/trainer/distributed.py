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
"""Training-flow distributed and FSDP patches for FakeTensor dry-run."""

from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import unset_fake_temporarily

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.fully_shard import api as fully_shard_api
from hyper_parallel.tools.dryrun.simulation import is_device_runtime_simulated


def install_distributed_patches() -> None:
    """Short-circuit Python-object collectives while device simulation is active."""
    if getattr(dist, "_dryrun_object_collectives_patched", False):
        return
    original_all_gather_object = dist.all_gather_object
    original_broadcast_object_list = dist.broadcast_object_list

    def simulated_all_gather_object(
            object_list: list[Any],
            obj: Any,
            group: Any = None,
    ) -> None:
        """Populate every slot with ``obj`` instead of serializing via ``.numpy()``."""
        if is_device_runtime_simulated():
            del group
            for index, _ in enumerate(object_list):
                object_list[index] = obj
            return
        original_all_gather_object(object_list, obj, group=group)

    def simulated_broadcast_object_list(
            object_list: list[Any],
            *args: Any,
            **kwargs: Any,
    ) -> None:
        """Keep ``object_list`` unchanged without serializing via FakeTensors."""
        if is_device_runtime_simulated():
            return
        original_broadcast_object_list(object_list, *args, **kwargs)

    dist.all_gather_object = simulated_all_gather_object
    dist.broadcast_object_list = simulated_broadcast_object_list
    dist._dryrun_object_collectives_patched = True


@contextmanager
def fsdp_device_context(simulation_device: torch.device) -> Iterator[None]:
    """Temporarily resolve FSDP mesh device lookup and host mesh concatenation.

    Args:
        simulation_device: Logical device where FakeTensor FSDP storage resides.
    """
    original_device_resolver = fully_shard_api._get_device_from_mesh
    original_concatenate = DeviceMesh.concatenate

    def _resolve_device(mesh: Any) -> torch.device:
        del mesh
        return simulation_device

    def _concatenate_meshes(meshes: Any) -> DeviceMesh:
        # Mesh rank maps are host metadata and must never become FakeTensors.
        with unset_fake_temporarily():
            return original_concatenate(meshes)

    fully_shard_api._get_device_from_mesh = _resolve_device
    DeviceMesh.concatenate = staticmethod(_concatenate_meshes)
    try:
        yield
    finally:
        fully_shard_api._get_device_from_mesh = original_device_resolver
        DeviceMesh.concatenate = staticmethod(original_concatenate)


__all__ = [
    "fsdp_device_context",
    "install_distributed_patches",
]
