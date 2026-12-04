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
"""Pure physical control plane for byte-level residency.

This module provides the data-plane (:class:`PhysicalBuffer`) and
the control-plane (:class:`ResidencyManager`) for raw byte buffers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from typing import Any, Callable

import torch

from hyper_parallel.auto_parallel.hyper_offload.runtime.pinned_memory import PinnedMemoryPool

logger = logging.getLogger(__name__)


def _locked(method: Callable[..., Any]) -> Callable[..., Any]:
    """Serialize a physical transition while leaving kernels asynchronous."""
    @wraps(method)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the transition under the manager lock."""
        with self.residency_lock:
            return method(self, *args, **kwargs)
    return run


@dataclass
class PhysicalBuffer:
    """Pure physical memory block tracking host/device byte buffers.

    This dataclass is intentionally minimal — it carries **no** knowledge
    of logical tensors or ShadowTensor objects.  Every field is
    ``None`` when the corresponding resource is not held.

    The **control plane** (:class:`ResidencyManager`) orchestrates
    allocations and copies.
    """

    device: torch.device | None = None
    """Target accelerator device (set on first registration)."""

    host_buffer: torch.Tensor | None = None
    """1-D uint8 pinned CPU buffer, or ``None`` when not resident on host."""

    host_event: torch.Event | None = None
    """:class:`torch.Event` recorded after the latest D2H copy completes."""

    device_buffer: torch.Tensor | None = None
    """1-D uint8 device buffer, or ``None`` when not resident on device."""

    device_event: torch.Event | None = None
    """:class:`torch.Event` recorded after the latest H2D copy completes."""

    producer_event: torch.Event | None = None
    use_events: dict = field(default_factory=dict, repr=False)
    residency_lock: Any = field(default_factory=RLock, repr=False, compare=False)
    on_resident_delta: Any = field(default=None, repr=False, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        """Account for buffer changes, including demand restores through saved aliases."""
        if name != "device_buffer":
            object.__setattr__(self, name, value)
            return
        previous = self.__dict__.get("device_buffer")
        callback = self.__dict__.get("on_resident_delta")
        object.__setattr__(self, name, value)
        if callback is not None:
            callback((0 if value is None else value.numel()) - (0 if previous is None else previous.numel()))

    # ------------------------------------------------------------------
    # Device-storage access (called by ShadowTensor)
    # ------------------------------------------------------------------

    @_locked
    def device_storage(self) -> torch.UntypedStorage:
        """Return the device storage, waiting for any in-flight H2D event.

        If the device buffer is not resident but host data is available,
        this will synchronously demand-page the data back to the device.

        Returns:
            The underlying :class:`torch.UntypedStorage` of ``device_buffer``.

        """
        if self.device_buffer is None:
            if self.host_buffer is not None and self.device is not None:
                # Synchronous demand-paging fallback.
                # Wait for any in-flight D2H copy to complete before reading
                # from host_buffer (race-condition avoidance).
                if self.host_event is not None:
                    self.host_event.synchronize()
                    self.host_event = None

                size_bytes = self.host_buffer.numel()
                dev_bytes = torch.empty(size_bytes, dtype=torch.uint8, device=self.device)
                dev_bytes.copy_(self.host_buffer, non_blocking=False)
                self.device_buffer = dev_bytes
            else:
                raise RuntimeError(
                    "No device buffer available and cannot demand-page. "
                    "Ensure host data is available if device data is evicted."
                )
        if self.device_event is not None:
            current_stream = torch.accelerator.current_stream()
            self.device_event.wait(current_stream)
            self.device_buffer.record_stream(current_stream)
            # Keep the event: every consumer stream must establish its own
            # dependency, even after a different worker has already waited.
        if self.producer_event is not None:
            self.producer_event.wait(torch.accelerator.current_stream())
        if self.device_buffer.device.type != "cpu":
            self.device_buffer.record_stream(torch.accelerator.current_stream())
        return self.device_buffer.untyped_storage()


class ResidencyManager:
    """Pure physical controller for byte-level tensor residency.

    Owns
    ----
    * Physical residency table (``storage_id → PhysicalBuffer``).
    * High-level state transitions (``copy_d2h``, ``copy_h2d``).

    All public methods accept ``storage_id: int``.
    """

    def __init__(
        self,
        max_host_bytes: int,
    ) -> None:
        """Initialize deferred copy streams and the bounded pinned-memory pool."""
        self.residency_lock = RLock()
        self._copy_stream = None
        self._host_pool = PinnedMemoryPool(max_host_bytes)
        self._residency: dict[int, PhysicalBuffer] = {}
        self._resident_bytes = 0

    @_locked
    def _get_copy_stream(self) -> torch.Stream:
        """Return the internal copy stream, creating it lazily on first access.

        Delaying stream creation avoids requiring an accelerator device context
        at construction time (e.g. when running on CPU-only hosts or before
        NPU/CUDA is initialised).
        """
        if self._copy_stream is None:
            self._copy_stream = torch.Stream()
        return self._copy_stream

    # ------------------------------------------------------------------
    # Device-side memory query
    # ------------------------------------------------------------------

    @property
    @_locked
    def resident_bytes(self) -> int:
        """Total bytes currently resident on the device side across all storage IDs."""
        return self._resident_bytes

    def _update_resident_bytes(self, delta: int) -> None:
        with self.residency_lock:
            self._resident_bytes += delta

    @_locked
    def device_resident_size(self, sid: int) -> int | None:
        """Return the device buffer size in bytes, or ``None`` if not device-resident."""
        buffer = self._residency.get(sid)
        if buffer is None or buffer.device_buffer is None:
            return None
        return buffer.device_buffer.numel()

    @_locked
    def device_storage(self, sid: int) -> torch.UntypedStorage:
        """Return device storage, preserving transfer waits and demand paging.

        Args:
            sid: Registered storage identifier.

        Returns:
            The device storage after resolving pending transfers.

        Raises:
            KeyError: If the storage identifier is not registered.
        """
        return self._residency[sid].device_storage()

    @_locked
    def device_storage_id(self, sid: int) -> int:
        """Return the current native identity of a registered device storage.

        Args:
            sid: Registered storage identifier.

        Returns:
            The storage identity after resolving pending transfers.

        Raises:
            KeyError: If the storage identifier is not registered.
        """
        return self.device_storage(sid)._cdata  # pylint: disable=protected-access

    # ------------------------------------------------------------------
    # Stream synchronisation
    # ------------------------------------------------------------------

    @_locked
    def wait_for_transfers(self) -> None:
        """Make the current accelerator stream wait for pending async transfers on the copy stream."""
        torch.accelerator.current_stream().wait_stream(self._get_copy_stream())

    @_locked
    def sync_all_transfers(self) -> None:
        """Synchronise streams."""
        self._get_copy_stream().synchronize()

    # ------------------------------------------------------------------
    # Registration: bind a storage ID to a tensor's device storage
    # ------------------------------------------------------------------

    @_locked
    def bind(self, sid: int, tensor: torch.Tensor) -> PhysicalBuffer:
        """Point the physical buffer for *sid* at *tensor*'s device storage.

        Returns the :class:`PhysicalBuffer` so that the caller can pass
        it to a new :class:`~offload.execution.tensor.ShadowTensor`.
        """
        if sid not in self._residency:
            self._residency[sid] = PhysicalBuffer(
                residency_lock=self.residency_lock, on_resident_delta=self._update_resident_bytes,
            )
        buffer = self._residency[sid]
        buffer.device = tensor.device

        storage = tensor.untyped_storage()
        current = buffer.device_buffer
        if current is not None and (
            current.untyped_storage()._cdata == storage._cdata  # pylint: disable=protected-access
            and current.numel() == storage.nbytes()
        ):
            # Reuse the full-storage byte view for aliases without changing
            # transfer fences. Storage growth requires a newly sized view.
            return buffer
        dev_view = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        dev_view.set_(storage, 0, (storage.size(),), (1,))
        buffer.device_buffer = dev_view
        if tensor.device.type != "cpu":
            buffer.producer_event = torch.Event()
            buffer.producer_event.record(torch.accelerator.current_stream())
        return buffer

    @_locked
    def ensure_registered(self, sid: int, buffer: PhysicalBuffer) -> PhysicalBuffer:
        """Reattach a live shadow's physical buffer after a runtime reset.

        Graph replay can retain a ``ShadowTensor`` across worker-local dispatch
        boundaries. If its residency entry was cleared while the wrapper stayed
        live, preserve the wrapper's physical storage and restore manager
        accounting before scheduling transfers.
        """
        current = self._residency.get(sid)
        if current is not None:
            return current
        if buffer.device_buffer is None and buffer.host_buffer is None:
            raise RuntimeError(
                f"cannot re-register sid={sid}: shadow has no device or host buffer"
            )
        buffer.on_resident_delta = self._update_resident_bytes
        self._residency[sid] = buffer
        if buffer.device_buffer is not None:
            self._resident_bytes += buffer.device_buffer.numel()
        logger.warning("Re-registered live shadow storage sid=%d after residency entry was cleared", sid)
        return buffer

    @_locked
    def record_access(self, storage_ids: set[int]) -> None:
        """Fence kernel uses from every worker stream before a later eviction."""
        for sid in storage_ids:
            buffer = self._residency.get(sid)
            if buffer is None or buffer.device_buffer is None or buffer.device_buffer.device.type == "cpu":
                continue
            stream = torch.accelerator.current_stream()
            event = torch.Event()
            event.record(stream)
            buffer.use_events[stream.stream_id] = event

    # ------------------------------------------------------------------
    # State transition: copy D2H
    # ------------------------------------------------------------------

    @_locked
    def copy_d2h(self, sid: int) -> None:
        """Copy the physical storage for *sid* from device to host.

        1. Look up the physical buffer for ``sid``.
        2. If ``host_buffer`` is already present → no-op.
        3. Launch an async D2H copy.
        4. Keep the device buffer resident until ``release_device``.
        """
        buffer = self._residency.get(sid)
        if buffer is None:
            raise RuntimeError(
                f"copy_d2h sid={sid}: no physical buffer registered"
            )
        if buffer.host_buffer is not None:
            logger.debug("copy_d2h sid=%d: already on host, skip", sid)
            return
        if buffer.device_buffer is None:
            raise RuntimeError(
                f"copy_d2h sid={sid}: no device data to copy"
            )

        dev_src = buffer.device_buffer
        size_bytes = dev_src.numel()
        logger.debug(
            "copy_d2h sid=%d: copying %d bytes (%.2f MiB) D2H",
            sid,
            size_bytes,
            size_bytes / 1024**2,
        )

        # 1. Allocate pinned host buffer.
        host_buf = self._host_pool.acquire(size_bytes)

        # 2. Prevent the caching allocator from recycling the source
        #    memory while the copy stream reads it.
        copy_stream = self._get_copy_stream()
        if dev_src.device == copy_stream.device:
            dev_src.record_stream(copy_stream)

        # 3. Launch asynchronous D2H copy.
        event = None
        if dev_src.device != copy_stream.device:
            host_buf.copy_(dev_src, non_blocking=False)
        else:
            producer_stream = torch.accelerator.current_stream()
            event = torch.Event()
            with copy_stream:
                copy_stream.wait_stream(producer_stream)
                if buffer.producer_event is not None:
                    buffer.producer_event.wait(copy_stream)
                for use_event in buffer.use_events.values():
                    use_event.wait(copy_stream)
                host_buf.copy_(dev_src, non_blocking=True)
                event.record(copy_stream)

        # 4. Update physical buffer.
        buffer.host_buffer = host_buf
        buffer.host_event = event

        logger.debug("copy_d2h sid=%d: done", sid)

    # ------------------------------------------------------------------
    # State transition: copy H2D
    # ------------------------------------------------------------------

    @_locked
    def copy_h2d(self, sid: int) -> None:
        """Asynchronously copy (H2D) the physical storage for *sid* to device.

        Allocates fresh device memory, launches an async H2D copy on the
        copy stream, and updates the physical buffer with the
        new ``device_buffer`` and ``device_event``.  Returns immediately
        without waiting for the copy to complete.
        """
        buffer = self._residency.get(sid)
        if buffer is None:
            raise RuntimeError(
                f"copy_h2d sid={sid}: no physical buffer registered"
            )

        if buffer.device_buffer is not None:
            logger.debug("copy_h2d sid=%d: already on device, skip", sid)
            return

        if buffer.host_buffer is None:
            raise RuntimeError(
                f"copy_h2d sid={sid}: no host data to copy"
            )

        if buffer.device is None:
            raise RuntimeError(
                f"copy_h2d sid={sid}: target device unknown"
            )

        size_bytes = buffer.host_buffer.numel()
        logger.debug(
            "copy_h2d sid=%d: copying %d bytes (%.2f MiB) H2D to %s",
            sid,
            size_bytes,
            size_bytes / 1024**2,
            buffer.device,
        )

        copy_stream = self._get_copy_stream()
        event = None
        # Reuse blocks on the consumer stream. A separate allocator segment
        # for all restored activations competes with the model's workspaces.
        dev_bytes = torch.empty(size_bytes, dtype=torch.uint8, device=buffer.device)
        if buffer.device != copy_stream.device:
            dev_bytes.copy_(buffer.host_buffer, non_blocking=False)
        else:
            event = torch.Event()
            # The block may have pending users from its previous allocation.
            # Order the copy after them, then let subsequent compute overlap.
            copy_stream.wait_stream(torch.accelerator.current_stream())
            with copy_stream:
                if buffer.host_event is not None:
                    buffer.host_event.wait(copy_stream)
                dev_bytes.copy_(buffer.host_buffer, non_blocking=True)
                event.record(copy_stream)

        # 3. Update physical buffer.
        if dev_bytes.device == copy_stream.device:
            dev_bytes.record_stream(copy_stream)
        buffer.device_buffer = dev_bytes
        buffer.device_event = event
        buffer.producer_event = None
        buffer.use_events.clear()

    @_locked
    def try_prefetch(self, sid: int) -> bool:
        """Issue an available planned restore; defer a not-yet-produced snapshot."""
        buffer = self._residency.get(sid)
        if buffer is None or buffer.host_buffer is None:
            return False
        self.copy_h2d(sid)
        return True

    # ------------------------------------------------------------------
    # Release helpers
    # ------------------------------------------------------------------

    @_locked
    def try_release_device(self, sid: int) -> bool:
        """Retire an idle D2H source only if its copy has already completed.

        This optional action never inserts a stream wait or synchronizes the
        host. The planner must also schedule a mandatory release before its
        memory deadline and before any H2D restore or source mutation.

        Returns:
            Whether the source is absent or was safely retired.
        """
        buffer = self._residency.get(sid)
        if buffer is None or buffer.device_buffer is None:
            return True
        if buffer.host_buffer is None or buffer.device_event is not None:
            return False
        if buffer.host_event is not None and not buffer.host_event.query():
            return False
        buffer.device_buffer = None
        return True

    @_locked
    def release_device(self, sid: int) -> None:
        """Release device-resident bytes for a storage ID.

        Frees the device buffer. If an H2D prefetch is still in flight,
        waits for it before dropping the destination buffer reference.
        At a delayed D2H release, order compute after the source copy before
        freeing its storage. The wait is enqueued only at the release point,
        so intervening forward computation can overlap the transfer.
        """
        buffer = self._residency.get(sid)
        if buffer is None or buffer.device_buffer is None:
            return

        if buffer.host_event is not None:
            buffer.host_event.wait(torch.accelerator.current_stream())

        if buffer.device_event is not None:
            buffer.device_event.synchronize()
            buffer.device_event = None

        buffer.device_buffer = None
        buffer.producer_event = None
        if buffer.host_buffer is None:
            del self._residency[sid]

    @_locked
    def release_host(self, sid: int) -> None:
        """Release host-resident bytes for a storage ID.

        Waits for any in-flight H2D copy that may be reading from the
        host buffer before returning it to the pool.
        """
        buffer = self._residency.get(sid)
        if buffer is None or buffer.host_buffer is None:
            return

        # Ensure any in-flight H2D copy that reads this host buffer
        # has completed before we return it to the pool.
        event_to_wait = buffer.device_event if buffer.device_event is not None else buffer.host_event
        self._host_pool.release(buffer.host_buffer, event=event_to_wait)
        buffer.host_buffer = None
        buffer.host_event = None
        if buffer.device_buffer is None:
            del self._residency[sid]

    # ------------------------------------------------------------------
    # Runtime clear
    # ------------------------------------------------------------------

    @_locked
    def clear_runtime(self) -> None:
        """Release all physical resources and reset tracking."""
        for buffer in self._residency.values():
            if buffer.host_buffer is not None:
                event_to_wait = (
                    buffer.device_event
                    if buffer.device_event is not None
                    else buffer.host_event
                )
                self._host_pool.release(buffer.host_buffer, event=event_to_wait)
        for buffer in self._residency.values():
            buffer.on_resident_delta = None
        self._residency.clear()
        self._resident_bytes = 0
