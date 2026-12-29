# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Tensor staging and persist for asynchronous distributed checkpoint save.

Staging materializes a host-side snapshot of ``state_dict`` so ``async_save`` can
run persistence (plan + I/O) on a copy while training continues on the original tensors.
"""

import os
import copy
import dataclasses
import queue
import threading
import traceback
import multiprocessing as mp
from pathlib import Path
from multiprocessing.connection import wait
from enum import Enum, auto
from argparse import Namespace
from collections.abc import Callable
from typing import Any, Optional, Union
from concurrent.futures import Future

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.distributed_checkpoint.metadata import (
    Metadata,
    CHUNK_INFO,
)
from hyper_parallel.core.distributed_checkpoint.planner import (
    SavePlanner,
)
from hyper_parallel.core.distributed_checkpoint.storage import (
    StorageWriter,
)
from hyper_parallel.core.distributed_checkpoint.standard_planner import (
    StandardSavePlanner,
)
from hyper_parallel.core.distributed_checkpoint.utils import (
    dcp_timer_decorator,
    traverse_state_dict,
    logger,
)

# The join wait sits in the *training* process for as long as the child persists,
# so it blocks on the queue with a timeout rather than spinning.
_PERSIST_RESULT_POLL_SECONDS = 0.1


class DataCopier:
    """Type dispatched copy of ``state_dict`` values into host memory.

    Copy handlers are registered per type through :meth:`register`; :meth:`copy` resolves the
    handler of an object by exact type first and by ``isinstance`` afterwards, falling back to
    a generic recursive deep copy for objects no handler was registered for.
    """

    _registry = {}

    @classmethod
    def register(cls, *types: type) -> Callable:
        """Register the decorated function as the copy handler of every type given.

        Args:
            *types (type): Types the handler is responsible for.

        Returns:
            Callable: Decorator recording the handler and returning it unchanged.
        """
        def decorator(func: Callable) -> Callable:
            """Record ``func`` against every registered type and hand it back."""
            for t in types:
                cls._registry[t] = func
            return func

        return decorator

    @classmethod
    def dispatch(cls, obj: Any) -> Optional[Callable]:
        """
        Resolve the copy handler of ``obj``: its exact type first, its most derived
        registered base class afterwards.

        Registration order must not decide the handler. ``DTensor`` is registered after
        ``torch.Tensor`` and is a subclass of it, so scanning in registration order would
        hand a ``DTensor`` subclass to the plain tensor handler, staging it as a bare local
        tensor with its mesh and placements dropped.

        Args:
            obj (Any): Object to find a copy handler for.

        Returns:
            Optional[Callable]: The handler, or None when no registered type matches.
        """
        if type(obj) in cls._registry:
            return cls._registry[type(obj)]

        best_type = None
        for r_type in cls._registry:
            if not isinstance(obj, r_type):
                continue
            # Unrelated matches (neither one a subclass of the other) keep the first found.
            if best_type is None or issubclass(r_type, best_type):
                best_type = r_type
        return cls._registry[best_type] if best_type is not None else None

    @classmethod
    def copy(cls, obj: Any) -> Any:
        """
        Copy ``obj`` with its registered handler, or with a generic deep copy as fallback.

        Args:
            obj (Any): Object to copy, of any type held by a state dict.

        Returns:
            Any: Copy of ``obj``, with tensor leaves residing in host memory.
        """
        copy_func = cls.dispatch(obj)
        if copy_func:
            return copy_func(obj)
        logger.warning(
            "The user define object %s not implement copy method and register "
            "to DataCopier. So, the general copy method will be used, which may cause "
            "unexpected copy behavior and incorrect data storage. Please verify this on your own.",
            type(obj))
        return cls._copy_others(obj)

    @staticmethod
    def _copy_others(obj):
        """Stage non-callable attributes of an object without a registered copier."""
        obj_c = copy.deepcopy(obj)
        for name, value in obj_c.__dict__.items():
            if callable(value):
                continue
            setattr(obj_c, name, DataCopier.copy(value))
        return obj_c


def _copy_tensor_to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Return a host-memory copy of a tensor, detached from autograd."""
    t = tensor.detach().to("cpu", copy=True)
    if hasattr(tensor, CHUNK_INFO):
        setattr(t, CHUNK_INFO, getattr(tensor, CHUNK_INFO))
    return t


@DataCopier.register(int, float, complex, bool, str, type(None), Enum, torch.dtype)
def _copy_const(obj):
    """Reuse immutable checkpoint values."""
    return obj


@DataCopier.register(bytes, bytearray)
def _copy_bytes(obj):
    """Freeze mutable byte buffers before asynchronous persistence."""
    return bytes(obj)


@DataCopier.register(np.ndarray)
def _copy_ndarray(obj):
    """Snapshot a NumPy array independently of its original storage."""
    return obj.copy()


@DataCopier.register(torch.Tensor)
def _copy_tensor(obj):
    """Stage a tensor on the host with its checkpoint chunk metadata."""
    result = _copy_tensor_to_cpu(obj)
    return result


@DataCopier.register(DTensor)
def _copy_dtensor(obj):
    """Stage a DTensor by copying its local shard to host memory, keeping mesh and placements."""
    staged_local = _copy_tensor_to_cpu(obj.to_local())
    # ``shape`` is required for _RaggedShard: an unevenly-sharded DTensor cannot
    # recover its logical global shape from the local shard alone.
    result = DTensor.from_local(
        staged_local,
        obj.device_mesh,
        obj.placements,
        shape=tuple(obj.shape),
    )
    return result


@DataCopier.register(Namespace)
def _copy_namespace(obj):
    """Build a namespace from staged attributes."""
    c = DataCopier.copy(vars(obj))
    return Namespace(**c)


@DataCopier.register(list)
def _copy_list(obj):
    """Stage list elements in their original order."""
    result = [DataCopier.copy(item) for item in obj]
    return result


@DataCopier.register(tuple)
def _copy_tuple(obj):
    """Stage tuple elements while preserving the tuple container."""
    result = tuple(DataCopier.copy(item) for item in obj)
    return result


@DataCopier.register(dict)
def _copy_dict(obj):
    """Stage both keys and values of a checkpoint mapping."""
    result = {}
    for k, v in obj.items():
        result[DataCopier.copy(k)] = DataCopier.copy(v)
    return result


class AsyncPersistStatus(Enum):
    """Queue payload status from :func:`_async_persist_worker` to the parent join thread."""

    SUCCESS = auto()
    FAILURE = auto()


@dataclasses.dataclass
class AsyncSaveResponse:
    """Result of :func:`async_save`.

    Host staging runs synchronously before :func:`async_save` returns; only checkpoint
    **persistence** is asynchronous. ``persist_completion`` completes when the child
    process finishes :func:`_save_impl` (plan, collectives, disk I/O) and supplies
    :class:`Metadata`.
    """

    persist_completion: Future[Metadata]
    process: Any = dataclasses.field(default=None, repr=False)
    join_thread: Any = dataclasses.field(default=None, repr=False)
    result_queue: Any = dataclasses.field(default=None, repr=False)
    _finalize_lock: Any = dataclasses.field(default_factory=threading.Lock, repr=False)

    def finalize(self, result: Any, async_callback: Callable, exitcode: int) -> None:
        """Publish one persistence result under the same lock used by abort."""
        with self._finalize_lock:
            if self.persist_completion.done():
                return

            if result is None:
                self.persist_completion.set_exception(
                    RuntimeError(
                        f"async_persist process exited with code {exitcode} and no result on queue"
                    )
                )
                return

            status, payload = result
            if status == AsyncPersistStatus.SUCCESS:
                try:
                    # Future waiters can immediately start the next save, so publish
                    # and restore its reusable plans before signalling completion.
                    async_callback()
                    StandardSavePlanner.cached_save_result.update(payload[1])
                except Exception as exc:  # pylint: disable=broad-except
                    self.persist_completion.set_exception(exc)
                else:
                    self.persist_completion.set_result(payload[0])
            elif status == AsyncPersistStatus.FAILURE:
                # The child sends a formatted traceback rather than an exception
                # object; preserve that text in the error observed by Future waiters.
                self.persist_completion.set_exception(RuntimeError(payload))
            else:
                self.persist_completion.set_exception(
                    RuntimeError(f"async_persist queue returned unexpected status: {status!r}")
                )

    def abort(self, timeout: float = 5.0) -> None:
        """Discard unfinished persistence and reap its resources before recovery.

        Args:
            timeout: Maximum seconds for each termination or join attempt.

        Raises:
            RuntimeError: A process or result thread could not be stopped.
        """
        # Cancellation and publication share a lock: after this returns, no late
        # callback can publish latest or repopulate the plan cache during rollback.
        if not self._finalize_lock.acquire(timeout=timeout):
            raise RuntimeError("async checkpoint publication did not finish before recovery")
        try:
            self.persist_completion.cancel()
        finally:
            self._finalize_lock.release()
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout)
            if self.process.is_alive():
                raise RuntimeError("async checkpoint process did not stop")
        if self.join_thread is not None and self.join_thread.is_alive():
            self.join_thread.join(timeout)
            if self.join_thread.is_alive():
                raise RuntimeError("async checkpoint result thread did not stop")
        if self.result_queue is not None:
            self.result_queue.close()

    def get_result(self, timeout: int = None) -> Optional[Metadata]:
        """Wait for the save to be persisted and return its metadata.

        Args:
            timeout (int): Seconds to wait. Default ``None``, which waits indefinitely.

        Returns:
            Optional[Metadata]: Metadata of the persisted checkpoint.
        """
        return self.persist_completion.result(timeout=timeout)


@dcp_timer_decorator
def build_staged_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Build a deep structural copy of ``state_dict`` with tensor / DTensor data
    copied to host memory so the original can be mutated while checkpoint I/O runs.

    Uses the same flattening rules as :class:`StandardSavePlanner`.

    Args:
        state_dict (dict[str, Any]): Nested or flat training state dict.

    Returns:
        dict[str, Any]: New dict with identical nesting and keys; tensor leaves are staging copies.
    """
    return DataCopier.copy(state_dict)


class PersistState(dict):
    """Carry rank and tensor attributes through the spawn multiprocessing reducer.

    Torch shares tensor storage but drops Python attributes on unpickling.
    Include a side table in the same pickle so its tensor references resolve
    to the already shared staged tensors. Fork does not need the side table.
    """

    def __init__(self, state: dict, topology: tuple[int, int], chunks: tuple = ()) -> None:
        """Restore the process topology and chunk metadata on the staged tensors."""
        super().__init__(state)
        self.topology = topology
        for tensor, info in chunks:
            setattr(tensor, CHUNK_INFO, info)

    def __reduce__(self) -> tuple:
        """Include chunk metadata in the state transferred to the persist process."""
        chunks = []

        def collect(path: tuple, value: Any) -> None:
            del path
            if isinstance(value, torch.Tensor) and hasattr(value, CHUNK_INFO):
                chunks.append((value, getattr(value, CHUNK_INFO)))

        traverse_state_dict(self, collect)
        return type(self), (dict(self), self.topology, tuple(chunks))


def _start_parent_monitor() -> None:
    """Exit an orphaned persist child when its training worker dies."""
    parent = mp.parent_process()
    if parent is None:
        return

    def _watch() -> None:
        wait([parent.sentinel])
        # The worker may have been SIGKILLed, so Python finalizers cannot be
        # relied on to stop a child blocked on another rank's checkpoint files.
        os._exit(1)

    threading.Thread(target=_watch, name="AsyncCheckpointParentMonitor", daemon=True).start()


def cleanup_and_reinit_process_group(
    master_addr: str,
    master_port: int,
    rank: int,
    world_size: int,
) -> None:
    """
    Cleanup hccl process group and reinitialize gloo process group.

    Args:
        master_addr (str): Address of the rendezvous the new group meets at.
        master_port (int): Port of that rendezvous.
        rank (int): Rank of this process in the new group.
        world_size (int): Number of processes in the new group.
    """
    # Resetting the private c10d state is the only way to drop the process group inherited
    # from the parent process, so the accesses below are deliberate.
    # pylint: disable=protected-access

    # Step 1: clear C++ ProcessGroupRegistry (avoids "already registered" error).
    if hasattr(c10d, "_unregister_all_process_groups"):
        try:
            c10d._unregister_all_process_groups()
        except Exception:  # pylint: disable=broad-except
            pass

    # Step 2: reset Python-layer _world to an uninitialised state.
    if hasattr(c10d, "_World"):
        try:
            c10d._world = c10d._World()
        except Exception:  # pylint: disable=broad-except
            pass
    # Also reset the module-level init-method string (present in all versions).
    if hasattr(c10d, "_default_pg_init_method"):
        c10d._default_pg_init_method = None
    for attr in ("_default_pg", "_pg_map", "_pg_names", "_pg_group_ranks",
                 "_pg_backend_config", "_group_count", "_tags_to_pg",
                 "_pg_to_tag"):
        if not hasattr(c10d, attr):
            continue
        old_val = getattr(c10d, attr)
        if isinstance(old_val, dict):
            setattr(c10d, attr, {})
        elif isinstance(old_val, int):
            setattr(c10d, attr, 0)
        else:
            setattr(c10d, attr, None)

    # Step 3: build a fresh TCPStore on the dedicated gloo port and init.
    # rank-0 child is the store master; all others connect as clients.
    store = dist.PrefixStore(
        prefix=mp.current_process().name,
        store=dist.TCPStore(
            host_name=master_addr,
            port=master_port
        ),
    )

    # Step 4: init new process group with backend "gloo".
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
    )


@dcp_timer_decorator
def execute_async_persist_with_gloo(
    result_queue: mp.Queue,
    staged: dict[str, Any],
    checkpoint_id: Optional[Union[Path, str]],
    storage_writer: Optional[StorageWriter],
    planner: Optional[SavePlanner],
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    enable_consistency_check: bool = False,
) -> None:
    """Child-process entry for gloo-based async save.
    Reinitialises a **CPU-only gloo process group** on a dedicated port so that
    all collective communication (all_gather_object for plan exchange,
    all_gather_object for write_results) can run inside the child process,
    exactly mirroring what :func:`_save_impl` does synchronously.
    The parent process only stages tensors to CPU; all planning, collectives,
    disk I/O and metadata finalisation happen here.
    Design rationale
    ----------------
    * The training group uses NCCL (or hccl on Ascend) and lives in C++ global
      state that is invalidated across ``fork``.  We never touch it.
    * A fresh ``gloo`` group is initialised via a ``TCPStore`` client on the training
      rendezvous itself (``master_addr:master_port``), namespaced by a ``PrefixStore``
      keyed on this process name. The name includes the checkpoint
      directory, so ranks stay aligned after partial process recovery without a collective.
      All ranks must use the same directory string, and different saves on the same store
      must use different directories.
    * After :func:`_save_impl` completes the gloo group is destroyed so resources
      are released cleanly.

    Args:
        result_queue: IPC queue for returning status / metadata to parent join thread.
        staged: CPU-resident staged state dict (output of build_staged_state_dict).
        checkpoint_id: Checkpoint directory path.
        storage_writer: Pre-constructed StorageWriter (or None → FileSystemWriter).
        planner: Pre-constructed SavePlanner (or None → StandardSavePlanner).
        rank: Global rank of this process (inherited from parent).
        world_size: Total world size (inherited from parent).
        master_addr: TCP rendezvous address for the gloo store.
        master_port: Training master port; the child connects to that store as a client.
        enable_consistency_check: Check staged payload consistency on every save.
    """
    # ``api`` imports this module at load time, so this import stays function local: that is
    # what keeps the two from importing each other at load time.
    from hyper_parallel.core.distributed_checkpoint.api import _save_impl  # pylint: disable=import-outside-toplevel
    _start_parent_monitor()
    try:
        # Clear the original communication group information and establish the gloo communication.
        cleanup_and_reinit_process_group(
            master_addr,
            master_port,
            rank,
            world_size
        )
        meta = _save_impl(
            staged,
            checkpoint_id=checkpoint_id,
            storage_writer=storage_writer,
            planner=planner,
            enable_consistency_check=enable_consistency_check,
        )
        # The plan cache is also returned and can be reused for the next dcp async save.
        result_queue.put((AsyncPersistStatus.SUCCESS, (meta, StandardSavePlanner.cached_save_result)))
    except Exception:  # pylint: disable=broad-except
        result_queue.put((AsyncPersistStatus.FAILURE, traceback.format_exc()))
    finally:
        # Clean up the gloo group we created; ignore errors (process is exiting).
        if dist.is_initialized():
            dist.destroy_process_group()


@dcp_timer_decorator
def execute_async_persist(
    result_queue: mp.Queue,
    staged: dict[str, Any],
    checkpoint_id: Optional[Union[Path, str]],
    storage_writer: Optional[StorageWriter],
    planner: Optional[SavePlanner],
    no_dist: bool,
    use_collectives: bool,
    use_storage_comm: bool,
    enable_consistency_check: bool = False,
) -> None:
    """
    Perform asynchronous flushing to disk,
    which is not suitable for collective communication,
    or use the file system for collective communication.

    Args:
        result_queue: IPC queue for returning status / metadata to parent join thread.
        staged: CPU-resident staged state dict (output of build_staged_state_dict).
        checkpoint_id: Checkpoint directory path.
        storage_writer: Pre-constructed StorageWriter (or None → FileSystemWriter).
        planner: Pre-constructed SavePlanner (or None → StandardSavePlanner).
        no_dist: Whether it is a distributed scenario or a standalone scenario.
        use_collectives: Total world size (inherited from parent).
        use_storage_comm: Coordinate plans and writes through shared storage.
        enable_consistency_check: Check staged payload consistency on every save.
    """
    # ``api`` imports this module at load time, so this import has to stay function local.
    from hyper_parallel.core.distributed_checkpoint.api import _save_impl  # pylint: disable=import-outside-toplevel
    _start_parent_monitor()
    try:
        meta = _save_impl(
            staged,
            checkpoint_id=checkpoint_id,
            storage_writer=storage_writer,
            planner=planner,
            no_dist=no_dist,
            use_collectives=use_collectives,
            use_storage_comm=use_storage_comm,
            parent_topology=staged.topology if isinstance(staged, PersistState) else None,
            enable_consistency_check=enable_consistency_check,
        )
        # The plan cache is also returned and can be reused for the next dcp async save.
        result_queue.put((AsyncPersistStatus.SUCCESS, (meta, StandardSavePlanner.cached_save_result)))
    except Exception:  # pylint: disable=broad-except
        result_queue.put((AsyncPersistStatus.FAILURE, traceback.format_exc()))


def resolve_async_persist_result(
    proc: mp.Process,
    result_queue: mp.Queue,
    response: AsyncSaveResponse,
    async_callback: Callable[[], None],
) -> None:
    """Resolve a persist child's result without publishing cancelled saves.

    Runs in the training process's result thread. Receive the child's result and
    wait for it to exit. On success, run the publication callback and merge the
    child's plan cache before completing ``response.persist_completion`` with the
    checkpoint metadata. Child failures, missing results, unexpected statuses and
    callback errors are recorded on that Future for the caller to observe.

    Args:
        proc: Started child process performing checkpoint persistence.
        result_queue: IPC queue carrying the child's status and result payload.
        response: Save task holding the completion Future and finalization lock.
        async_callback: Collective-free callback publishing the completed save.

    Note:
        Finalization shares a lock with ``AsyncSaveResponse.abort()``. If abort
        cancels the Future first, discard the result without publishing or
        updating the plan cache. If finalization acquires the lock first, abort
        waits for publication and Future completion before proceeding.
    """
    result = None
    # Read before joining: a child may wait for its queue feeder to flush a large
    # payload. Timed reads also detect children that exit without returning one.
    while result is None:
        try:
            result = result_queue.get(timeout=_PERSIST_RESULT_POLL_SECONDS)
        except queue.Empty:
            if proc.is_alive():
                continue
            # The child may have put its result and exited while the wait above was
            # timing out, so look once more before giving up on it.
            try:
                result = result_queue.get_nowait()
            except queue.Empty:
                pass
            break

    proc.join()
    # Abort may race a result already received above. Keep the Future check,
    # publication and cache update under the same lock as cancellation.
    response.finalize(result, async_callback, proc.exitcode)
