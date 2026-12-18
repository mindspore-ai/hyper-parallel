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
"""Runtime resource, device, and virtual process-group management for dry-run."""

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.models.build_options import get_device_type
from hyper_parallel.tools.dryrun.simulation import (
    is_device_runtime_simulated,
    release_simulated_stream_holds,
    simulate_device_runtime,
    simulated_accelerator,
)
from hyper_parallel.trainer.runtime.distributed import (
    destroy_process_group as destroy_distributed_runtime,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DryRunRuntime:
    """Distributed worker identity supplied by ``torchrun`` for one dry-run rank."""

    rank: int
    world_size: int
    local_rank: int

    @classmethod
    def from_torchrun_env(cls) -> "DryRunRuntime":
        """Build and validate the current worker identity from ``torchrun`` env vars.

        Returns:
            Validated :class:`DryRunRuntime` identity.

        Raises:
            RuntimeError: If the process was not launched by ``torchrun``.
            ValueError: If a launcher variable is outside its valid range.
        """
        required_names = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
        missing_names = [name for name in required_names if name not in os.environ]
        if missing_names:
            raise RuntimeError(
                "Multi-rank HyperDryRun must be launched with torchrun; "
                f"missing environment variables: {missing_names}"
            )
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if world_size < 1:
            raise ValueError(f"WORLD_SIZE must be >= 1, got {world_size}")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
        if local_rank < 0:
            raise ValueError(f"LOCAL_RANK must be >= 0, got {local_rank}")
        return cls(rank=rank, world_size=world_size, local_rank=local_rank)

    @classmethod
    def from_explicit(cls, rank: int, world_size: int, local_rank: int) -> "DryRunRuntime":
        """Build a worker identity from explicit launcher values (issue #1843).

        Injects ``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` into ``os.environ`` so
        downstream code reading the environment behaves exactly as under
        ``torchrun``, then validates and returns the identity.

        Args:
            rank: Global rank of this worker.
            world_size: Virtual cluster size.
            local_rank: Rank-local device index.

        Returns:
            Validated :class:`DryRunRuntime` identity with env vars injected.

        Raises:
            ValueError: If any launcher value is outside its valid range.
        """
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            raise ValueError(f"WORLD_SIZE must be >= 1, got {world_size}")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 or rank >= world_size:
            raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
        if isinstance(local_rank, bool) or not isinstance(local_rank, int) or local_rank < 0:
            raise ValueError(f"LOCAL_RANK must be >= 0, got {local_rank}")
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)
        return cls(rank=rank, world_size=world_size, local_rank=local_rank)

    def torch_device(self, simulation_device: str) -> torch.device:
        """Return the rank-local logical device used by FakeTensor execution.

        Args:
            simulation_device: Logical device type (``"cpu"``, ``"cuda"``, or ``"npu"``).

        Returns:
            ``torch.device`` corresponding to this rank on ``simulation_device``.
        """
        if simulation_device == "cpu":
            return torch.device("cpu")
        return torch.device(simulation_device, self.local_rank)


def resolve_target_device(configured_device: Optional[str]) -> str:
    """Resolve the target accelerator type without binding a real device.

    ``dry_run.target_device`` declares the accelerator the plan targets; host
    detection is only a fallback so capacity planning can run on hosts without
    that accelerator.

    Args:
        configured_device: Device configured in ``DryRunConfig.target_device``.

    Returns:
        ``"cuda"`` or ``"npu"``.
    """
    target_device = configured_device
    if target_device not in ("cuda", "npu"):
        target_device = get_device_type()
    if target_device not in ("cuda", "npu"):
        raise RuntimeError(
            "HyperModels Dry-run requires dry_run.target_device or an "
            f"available CUDA or NPU runtime; detected {target_device!r}"
        )
    return target_device


def neutralize_device_capability_probes(target_device: str) -> None:
    """Answer global accelerator capability queries without initializing hardware.

    ``torch.utils.checkpoint`` recompute preserves per-backend autocast state,
    and ``torch_npu.npu.is_bf16_supported`` unconditionally lazy-initializes the
    NPU runtime, which aborts when zero devices are visible.

    Args:
        target_device: Simulated target accelerator type.
    """
    if target_device != "npu" or not hasattr(torch, "npu"):
        return
    torch.npu.is_bf16_supported = (  # type: ignore[attr-defined]
        lambda including_emulation=False: True
    )


def select_simulation_device(target_device: str) -> str:
    """Select a registered FakeTensor device without probing real hardware.

    Args:
        target_device: Desired accelerator type (``"cuda"`` or ``"npu"``).

    Returns:
        ``target_device`` when its backend is registered with visible devices,
        otherwise ``"cpu"`` for CPU FakeTensor fallback simulation.
    """
    backend_registered = (
        torch.version.cuda is not None
        if target_device == "cuda"
        else hasattr(torch, "npu")
    )
    if not backend_registered:
        logger.info(
            "PyTorch has no %s device guard; using CPU FakeTensor simulation",
            target_device,
        )
        return "cpu"
    try:
        # A backend with zero visible devices aborts inside its lazy device
        # binding on the first device-typed op; fall back to CPU simulation.
        device_module = getattr(torch, target_device)
        if int(device_module.device_count()) < 1:
            logger.info(
                "No visible %s device; using CPU FakeTensor simulation",
                target_device,
            )
            neutralize_device_capability_probes(target_device)
            return "cpu"
        target = torch.device(target_device)
        with FakeTensorMode():
            torch.empty((), device=target)
        return target_device
    except (AttributeError, RuntimeError):
        logger.info(
            "FakeTensor device %s is not registered; using CPU simulation",
            target_device,
        )
    return "cpu"


def init_fake_process_group(runtime: DryRunRuntime) -> None:
    """Initialize PyTorch's ``Backend.FAKE`` process group for ``runtime``.

    Args:
        runtime: Worker identity providing ``rank`` and ``world_size``.
    """
    if dist.is_initialized():
        raise RuntimeError("Dry-run must start before any process group is initialized")
    # Import registers the version-matched fake backend factory on demand.
    # pylint: disable-next=import-outside-toplevel,unused-import
    from torch.testing._internal.distributed import fake_pg

    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        world_size=runtime.world_size,
        rank=runtime.rank,
    )


@contextmanager
def fake_process_group(runtime: DryRunRuntime) -> Iterator[None]:
    """Manage a ``Backend.FAKE`` process group across one dry-run execution.

    Args:
        runtime: Worker identity providing ``rank`` and ``world_size``.
    """
    init_fake_process_group(runtime)
    try:
        yield
    finally:
        destroy_distributed_runtime()


@contextmanager
def simulation_runtime_context(simulation_device: str) -> Iterator[None]:
    """Activate device-runtime simulation and disable FakeTensor dispatch cache.

    Disabling ``torch._dynamo.config.fake_tensor_cache_enabled`` prevents cache
    keys from retaining released storages and distorting logical lifetimes.

    Args:
        simulation_device: Logical device type selected for simulation.
    """
    was_simulated = is_device_runtime_simulated()
    previous_accelerator = simulated_accelerator()
    previous_cache_enabled = torch._dynamo.config.fake_tensor_cache_enabled  # pylint: disable=protected-access
    simulate_device_runtime(
        True,
        accelerator=None if simulation_device == "cpu" else simulation_device,
    )
    torch._dynamo.config.fake_tensor_cache_enabled = False  # pylint: disable=protected-access
    try:
        yield
    finally:
        release_simulated_stream_holds()
        torch._dynamo.config.fake_tensor_cache_enabled = previous_cache_enabled  # pylint: disable=protected-access
        simulate_device_runtime(was_simulated, accelerator=previous_accelerator)


__all__ = [
    "DryRunRuntime",
    "fake_process_group",
    "init_fake_process_group",
    "neutralize_device_capability_probes",
    "resolve_target_device",
    "select_simulation_device",
    "simulation_runtime_context",
]
