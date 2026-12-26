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
"""Binding of torch's ``fake`` distributed backend to an accelerator.

A dry run keeps compute real and replaces collectives with local no-ops through
torch's ``fake`` backend. ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` are read
exactly as a real run reads them; a dry run writes all three from its
configuration before the trainer starts, which is what lets one process stand
for a larger world. Two properties of the PyTorch fake backend need handling on
an accelerator that torch does not list:

1. ``rank`` and ``world_size`` must be passed explicitly. The fake backend
   skips env rendezvous, so ``dist.init_process_group(backend="fake")`` without
   them yields a PG that reports the torch argument defaults
   (rank=-1, world_size=-1) while ``dist.is_initialized()`` still returns True,
   which surfaces downstream as "world_size must be a positive integer, got -1".
   The caller passes the launcher's ``RANK`` and ``WORLD_SIZE``.

2. A process group resolves its backend per collective from the device type of
   the input tensors. The device set a PG binds is read from
   ``Backend.backend_capability["fake"]`` every time a PG is created, and torch
   registers ``cpu/cuda/hpu`` (plus ``xpu`` from 2.10) - never ``npu``. A fake PG
   therefore fails on the first NPU collective with "No backend type associated
   with device type npu" unless ``npu`` is added to that capability list BEFORE
   ``init_process_group``. ``new_group`` calls without an explicit backend
   re-read the same list, so one append covers the default group and every
   subgroup.

``Backend.default_device_backend_map`` (device -> default backend NAME, used
only when ``init_process_group`` is called without a backend) is deliberately
left untouched: overwriting its ``npu`` entry is what broke real HCCL runs in
pytorch/pytorch#159945.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

__all__ = [
    "ensure_fake_backend_supports_device",
    "verify_fake_backend_bound",
]

# Modules that register the "fake" backend, one per torch layout. Released
# torch (<= 2.11) registers it on import of the testing module; newer torch
# registers it through torch.distributed._backends.fake.
_FAKE_BACKEND_MODULES = (
    "torch.testing._internal.distributed.fake_pg",
    "torch.distributed._backends.fake",
)

_NO_BACKEND_MESSAGE = "No backend type associated with device type"


def _fake_capability(dist) -> list[str] | None:
    """Return the mutable device list of the ``fake`` backend, if registered."""
    capability = getattr(dist.Backend, "backend_capability", None)
    if not isinstance(capability, dict):
        return None
    for name, devices in capability.items():
        if str(name).lower() == "fake" and isinstance(devices, list):
            return devices
    return None


def _import_fake_backend_module(dist) -> str | None:
    """Import whichever module registers ``fake`` in this torch build."""
    for module_name in _FAKE_BACKEND_MODULES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            # Not this layout: try the next one.
            continue
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A present layout that failed for another reason (e.g. an
            # incompatible torch build) is logged before trying the next one.
            logger.warning(
                "Could not import fake-backend layout %s (%s: %s); trying the next one.",
                module_name, type(exc).__name__, exc,
            )
            continue
        if _fake_capability(dist) is not None:
            return module_name
    return None


def ensure_fake_backend_supports_device(device_type: str) -> bool:
    """Bind the fake backend to ``device_type`` (e.g. ``npu``) in this process.

    Appends ``device_type`` to ``Backend.backend_capability["fake"]`` in place.
    Must run before ``dist.init_process_group(backend="fake", ...)``: that call
    (and every ``new_group`` without an explicit backend) snapshots the list to
    decide which device types the PG binds. Idempotent, and scoped to fake
    runs: real HCCL runs never call it, and the global default-backend map is
    never modified.

    Returns:
        True when the device type is in the fake capability list afterwards.
    """
    try:
        # torch is optional here: this module must import on a host without it.
        import torch.distributed as dist  # pylint: disable=C0415
    except ImportError:
        logger.warning(
            "torch is not installed; skipping the fake-backend device binding "
            "for '%s'.",
            device_type,
        )
        return False

    if _fake_capability(dist) is None and _import_fake_backend_module(dist) is None:
        logger.warning(
            "This torch build does not register a 'fake' distributed backend; "
            "cannot bind device type '%s' to it.",
            device_type,
        )
        return False

    # Always check the live list: another module may have reset or replaced
    # Backend.backend_capability since an earlier call.
    devices = _fake_capability(dist)
    if device_type in devices:
        return True
    devices.append(device_type)
    logger.info(
        "Fake backend bound to device type '%s' (fake capability: %s).",
        device_type,
        devices,
    )
    return True


def verify_fake_backend_bound(device_type: str) -> bool:
    """Check that the default PG really has a backend for ``device_type``.

    Call right after ``init_process_group(backend="fake", ...)``. Turns the
    failure that would otherwise surface at the first collective on that device
    ("No backend type associated with device type ...") into an init-time error
    that names the cause and the fix.

    Returns:
        True when the backend resolves. False when this torch build does not
        expose the probe (the run is left to fail or succeed on its own).

    Raises:
        RuntimeError: The default PG has no backend bound to ``device_type``.
    """
    # Deferred like the probe above: the caller has already loaded torch.
    import torch  # pylint: disable=C0415
    import torch.distributed as dist  # pylint: disable=C0415

    default_group = dist.distributed_c10d._get_default_group()
    try:
        backend = default_group._get_backend(torch.device(device_type))
    except RuntimeError as exc:
        if _NO_BACKEND_MESSAGE in str(exc):
            raise RuntimeError(
                f"The fake process group has no backend bound to device type "
                f"'{device_type}' (torch {torch.__version__}, fake capability "
                f"{_fake_capability(dist)}). "
                "ensure_fake_backend_supports_device() must run before "
                "init_process_group(backend='fake', ...)."
            ) from exc
        logger.warning(
            "Could not verify the fake backend binding for '%s': %s",
            device_type,
            exc,
        )
        return False
    except AttributeError:
        logger.warning(
            "This torch build does not expose ProcessGroup._get_backend; "
            "skipping the fake backend binding check for '%s'.",
            device_type,
        )
        return False

    logger.info(
        "Fake process group: device type '%s' resolves to %s.",
        device_type,
        type(backend).__name__,
    )
    return True
