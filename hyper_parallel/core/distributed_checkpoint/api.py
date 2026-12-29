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
"""Hyper Parallel Checkpoint API"""

import os
import threading
import multiprocessing as mp
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Union

import torch.distributed as dist

from hyper_parallel.core.distributed_checkpoint.async_persist import (
    AsyncSaveResponse,
    PersistState,
    build_staged_state_dict,
    execute_async_persist_with_gloo,
    execute_async_persist,
    resolve_async_persist_result,
)
from hyper_parallel.core.distributed_checkpoint.shared_storage_comm import (
    FileType, assemble_file_path, gather_all_results_from_storage,
)
from hyper_parallel.core.distributed_checkpoint.consistency_check import (
    _check_save_consistency, validate_checkpoint_metadata,
)
from hyper_parallel.core.distributed_checkpoint.filesystem_storage import (
    FileSystemReader,
    FileSystemWriter,
)
from hyper_parallel.core.distributed_checkpoint.metadata import (
    Metadata,
)
from hyper_parallel.core.distributed_checkpoint.planner import (
    SavePlan,
    SavePlanner,
    LoadPlan,
    LoadPlanner,
)
from hyper_parallel.core.distributed_checkpoint.standard_planner import (
    StandardSavePlanner,
    StandardLoadPlanner,
)
from hyper_parallel.core.distributed_checkpoint.storage import (
    StorageReader,
    StorageWriter,
)
from hyper_parallel.core.distributed_checkpoint.broadcast import (
    broadcast_groups_for_load,
    DEFAULT_BROADCAST_BATCH_BYTES,
)
from hyper_parallel.core.distributed_checkpoint.utils import (
    all_gather_object,
    dcp_timer_decorator,
    logger,
)


@dcp_timer_decorator
def _save_impl(
    state_dict: dict[str, Any],
    *,
    checkpoint_id: Optional[Union[Path, str]] = None,
    storage_writer: Optional[StorageWriter] = None,
    planner: Optional[SavePlanner] = None,
    no_dist: bool = False,
    use_collectives: bool = True,
    use_storage_comm: bool = False,
    enable_consistency_check: bool = False,
    parent_topology: Optional[tuple[int, int]] = None,
) -> Metadata:
    """Distributed checkpoint save implement(shared by :func:`save` and :func:`async_save`)."""
    # Convert checkpoint_id to Path if it's a string
    checkpoint_id = Path(checkpoint_id) if isinstance(checkpoint_id, str) else checkpoint_id

    # Determine if we're in distributed mode
    use_collectives = False if no_dist else use_collectives
    use_storage_comm = False if not use_collectives else use_storage_comm

    # Set up storage writer
    if storage_writer is None:
        if checkpoint_id is None:
            raise ValueError("Either storage_writer or checkpoint_id must be provided")
        storage_writer = FileSystemWriter(checkpoint_id)
    else:
        if checkpoint_id:
            storage_writer.initialize_writer(checkpoint_id)
        else:
            checkpoint_id = getattr(storage_writer, "checkpoint_dir", None)

    if use_storage_comm and checkpoint_id is None:
        raise ValueError(
            "Coordinating through the storage needs a checkpoint directory to exchange the "
            "plans and write results in: pass checkpoint_id, or a storage_writer exposing "
            "checkpoint_dir."
        )

    # Set up planner
    planner = StandardSavePlanner() if planner is None else planner

    # Get rank and coordinator info
    # Spawned storage-only children have no default process group.
    rank, world_size = parent_topology or (dist.get_rank(), dist.get_world_size())
    is_coordinator = rank == 0

    # Configure planner
    planner.configure_planner(
        state_dict=state_dict,
        world_size=world_size,
        is_coordinator=is_coordinator,
        rank=rank,
        use_collectives=use_collectives
    )

    # Configure storage writer (use_collectives for rank-local metadata when False)
    storage_writer.configure_writer(
        is_coordinator=is_coordinator,
        rank=rank,
        use_collectives=use_collectives
    )

    @dcp_timer_decorator
    def generate_final_plan_and_metadata() -> tuple[SavePlan, Metadata]:
        """Build this rank's final plan and the checkpoint metadata, caching both.

        Returns:
            tuple[SavePlan, Metadata]: The finalized local plan and the global metadata.
        """
        # Build local plan
        local_plan = planner.build_local_plan()
        local_plan = storage_writer.optimize_local_plan(local_plan)

        #Gather all local plans and build global plan
        all_local_plans = gather_all_results_from_storage(checkpoint_id,
                                                          is_coordinator,
                                                          world_size,
                                                          local_plan,
                                                          FileType.LOCAL_PLAN,
                                                          rank) if use_storage_comm \
            else all_gather_object(local_plan, world_size, use_collectives)
        # build_global_plan returns this rank's plan only: every rank runs it over the same
        # gathered plans and writes just its own shards.
        central_plan, global_metadata = planner.build_global_plan(all_local_plans)
        central_plan = storage_writer.optimize_global_plan(central_plan)

        # Finalize and cache plan
        finalized_plan = planner.finalize_plan(central_plan)
        # Add final plan and metadata to the cache
        if hasattr(planner, 'cache_result'):
            planner.cache_result(finalized_plan, global_metadata)
        return finalized_plan, global_metadata

    if enable_consistency_check:
        _check_save_consistency(
            planner, checkpoint_id=checkpoint_id, rank=rank, world_size=world_size,
            use_collectives=use_collectives, use_storage_comm=use_storage_comm,
        )
    cached_res = planner.get_cached() if hasattr(planner, 'get_cached') else None
    if cached_res:
        # Get final plan and metadata from cache
        logger.info("Hit final plan and metadata cache.")
        final_plan, metadata = cached_res.final_plan, cached_res.metadata
    else:
        # First time generating a plan and metadata.
        final_plan, metadata = generate_final_plan_and_metadata()

    # Write data
    write_results = storage_writer.execute_write(final_plan, planner)

    # Finalize checkpoint
    all_write_results = gather_all_results_from_storage(checkpoint_id,
                                                        is_coordinator,
                                                        world_size,
                                                        write_results,
                                                        FileType.STORAGE_DATA,
                                                        rank) if use_storage_comm \
        else all_gather_object(write_results, world_size, use_collectives)
    storage_writer.finalize_checkpoint(metadata, all_write_results)

    return metadata


@dcp_timer_decorator
def save(
    state_dict: dict[str, Any],
    *,
    checkpoint_id: Optional[Union[Path, str]] = None,
    storage_writer: Optional[StorageWriter] = None,
    planner: Optional[SavePlanner] = None,
    no_dist: bool = False,
    use_collectives: bool = True,
    enable_consistency_check: bool = False,
) -> Metadata:
    """
    Save a distributed checkpoint in SPMD style.

    This function saves a state_dict containing DTensors, where each rank
    only saves their local shards.

    Args:
        state_dict (dict[str, Any]): The state_dict to save.
        checkpoint_id (Optional[Union[Path, str]]): The ID/path of this checkpoint instance (can be Path or str).
            Default None.
        storage_writer (Optional[StorageWriter]): Instance of StorageWriter. If None, FileSystemWriter
            will be created based on checkpoint_id. Default None.
        planner (Optional[SavePlanner]): Instance of SavePlanner. If None, StandardSavePlanner will be used.
            Default None.
        no_dist (bool): If True, save in single process mode. Default False.
        use_collectives (bool): If True, use collective communication for coordination.
            If False, each rank saves its own shard data and rank-local metadata (.metadata_rank{rank}),
            with no cross-rank interaction. Default True.
        enable_consistency_check (bool): Check fresh payload digests and global shard consistency on every save.
            Default False. Independent of plan caching.

    Returns:
        Metadata: Metadata object for the saved checkpoint.
    """
    metadata = _save_impl(
        state_dict,
        checkpoint_id=checkpoint_id,
        storage_writer=storage_writer,
        planner=planner,
        no_dist=no_dist,
        use_collectives=use_collectives,
        enable_consistency_check=enable_consistency_check,
    )
    dist.barrier()
    return metadata


def _create_persist_process(
    result_queue: mp.Queue,
    staged: dict[str, Any],
    checkpoint_id: Optional[Union[Path, str]],
    storage_writer: Optional[StorageWriter],
    planner: Optional[SavePlanner],
    no_dist: bool,
    use_collectives: bool,
    use_gloo: bool,
    enable_consistency_check: bool = False,
) -> mp.Process:
    """
    Build the child process persisting the staged state_dict for :func:`async_save`.

    Depending on the caller, the child either runs the plan and write result collectives on a
    dedicated gloo group it reinitialises itself, or exchanges those results through the
    storage, or runs without any cross-rank interaction at all.
    Storage coordination clears this rank's old exchange files before constructing
    the child process.

    Args:
        result_queue (mp.Queue): IPC queue the child returns its status and metadata on.
        staged (dict[str, Any]): Host resident staged state_dict to persist.
        checkpoint_id (Optional[Union[Path, str]]): Same as :func:`async_save`.
        storage_writer (Optional[StorageWriter]): Same as :func:`async_save`.
        planner (Optional[SavePlanner]): Same as :func:`async_save`.
        no_dist (bool): Same as :func:`async_save`.
        use_collectives (bool): Same as :func:`async_save`.
        use_gloo (bool): Same as :func:`async_save`.
        enable_consistency_check (bool): Same as :func:`async_save`.

    Returns:
        mp.Process: The persist process, not started yet.

    Raises:
        AssertionError: If gloo communication is requested without MASTER_ADDR or MASTER_PORT.
    """
    world_size = dist.get_world_size()
    staged = PersistState(staged, (dist.get_rank(), world_size))
    need_comm = use_collectives and not no_dist and world_size > 1
    if not need_comm or not use_gloo:
        use_storage_comm = need_comm and not use_gloo
        if use_storage_comm:
            logger.info(
                "Use storage communication for dcp async save. "
                "Please ensure the checkpoint storage is shared storage."
            )
            _cleanup_stale_communication_files(checkpoint_id, storage_writer)
        return mp.Process(
            target=execute_async_persist,
            args=(
                result_queue,
                staged,
                checkpoint_id,
                storage_writer,
                planner,
                no_dist,
                use_collectives,
                use_storage_comm,
            ),
            kwargs={"enable_consistency_check": enable_consistency_check},
            name="AsyncCheckpointPersist",
        )
    logger.info("use Gloo communication for dcp async save.")
    rank = dist.get_rank()
    master_addr = os.environ.get("MASTER_ADDR", None)
    master_port = os.environ.get("MASTER_PORT", None)
    if master_addr is None:
        raise AssertionError("Async DCP needs MASTER_ADDR to use prefix store")
    if master_port is None:
        raise AssertionError("Async DCP needs MASTER_PORT to use prefix store")
    master_port = int(master_port)
    save_dir = checkpoint_id if checkpoint_id is not None else getattr(storage_writer, "checkpoint_dir", None)
    if save_dir is None:
        raise ValueError("Gloo async save requires checkpoint_id or storage_writer.checkpoint_dir")
    proc = mp.Process(
        target=execute_async_persist_with_gloo,
        args=(
            result_queue,
            staged,
            checkpoint_id,
            storage_writer,
            planner,
            rank,
            world_size,
            master_addr,
            master_port,
        ),
        kwargs={"enable_consistency_check": enable_consistency_check},
        name=f"AsyncCheckpointPersistGloo_{str(save_dir)}",
    )
    return proc


def _cleanup_stale_communication_files(
    checkpoint_id: Optional[Union[Path, str]],
    storage_writer: Optional[StorageWriter],
) -> None:
    """Remove stale communication files before ranks start a new save."""
    directory = checkpoint_id if checkpoint_id is not None else getattr(storage_writer, "checkpoint_dir", None)
    if directory is None:
        raise ValueError("Communication cleanup requires checkpoint_id or storage_writer.checkpoint_dir")
    rank = dist.get_rank()
    for file_type in FileType:
        path = assemble_file_path(directory, file_type, rank)
        Path(path).unlink(missing_ok=True)
        Path(f"{path}.tmp").unlink(missing_ok=True)
    # Complete files from a previous attempt are indistinguishable from new
    # results until every rank has removed its own files. Admit writers together.
    dist.barrier()


@dcp_timer_decorator
def async_save(
    state_dict: dict[str, Any],
    *,
    checkpoint_id: Optional[Union[Path, str]] = None,
    storage_writer: Optional[StorageWriter] = None,
    planner: Optional[SavePlanner] = None,
    no_dist: bool = False,
    use_collectives: bool = True,
    use_gloo: bool = False,
    callback: Optional[Callable[[], None]] = None,
    enable_consistency_check: bool = False,
) -> AsyncSaveResponse:
    """
    Asynchronous version of :func:`save` using a **background child process** for persistence.

    **Staging** (tensor / DTensor → host copy) runs **synchronously in the caller
    process** via :func:`build_staged_state_dict`, so no process pool is used for
    staging and the training stack sees a normal Python call path. When this
    function returns successfully, host staging is done and the original
    ``state_dict`` may be mutated.

    **Persistence** (plan, collectives, disk I/O) runs in **one** background
    :class:`multiprocessing.Process` that executes :func:`_save_impl` on the staged
    dict. A small background **thread** only joins that process and fills
    ``persist_completion``; it does not perform tensor work.

    Neither the thread nor the child process is a daemon, so a caller that exits with a
    checkpoint still in flight waits for it to land rather than losing it. Making only the
    thread a daemon would not shorten that wait either, since ``multiprocessing`` joins the
    non-daemon child at interpreter exit anyway; it would just drop ``persist_completion``
    and ``callback`` on the floor.

    The staged dict and ``storage_writer`` / ``planner`` must be picklable for the
    persist child process (same constraints as before for the worker path).

    .. warning::
        Experimental API. Always wait on ``persist_completion`` for a fully persisted checkpoint.

    Args:
        state_dict (dict[str, Any]): The state_dict to save.
        checkpoint_id (Optional[Union[Path, str]]): Same as :func:`save`.
        storage_writer (Optional[StorageWriter]): Same as :func:`save`.
        planner (Optional[SavePlanner]): Same as :func:`save`.
        no_dist (bool): Same as :func:`save`.
        use_collectives (bool): Same as :func:`save`.
        use_gloo (bool): Use Gloo to exchange plans and write results in the persist
            subprocesses. False uses shared checkpoint storage instead. Only applies
            when use_collectives=True, no_dist=False, and world size is greater than one.
            Gloo requires MASTER_ADDR and MASTER_PORT. Default False.
        callback(Callable): Async save callback function.
        enable_consistency_check (bool): Same as :func:`save`; checked in the persist child on staged tensors.

    Returns:
        AsyncSaveResponse: Contains ``persist_completion`` only; staging is synchronous.
    """
    # Copy the state_dict to cpu memory for async save
    staged = build_staged_state_dict(state_dict)

    persist_completion: Future[Metadata] = Future()
    result_queue: mp.Queue = mp.Queue(maxsize=1)
    proc = _create_persist_process(
        result_queue,
        staged,
        checkpoint_id,
        storage_writer,
        planner,
        no_dist,
        use_collectives,
        use_gloo,
        enable_consistency_check=enable_consistency_check,
    )

    # After the async save is completed, the user callback will be executed.
    def async_callback() -> None:
        """Run the user callback once the save has been persisted, if one was given."""
        if callback is not None:
            callback()

    # Deliberately not a daemon: it has to outlive the training loop long enough to resolve
    # persist_completion and run callback, and killing it early would not let the process exit
    # any sooner because the persist child is joined at interpreter exit regardless.
    response = AsyncSaveResponse(persist_completion, process=proc, result_queue=result_queue)
    join_thread = threading.Thread(
        target=resolve_async_persist_result,
        args=(proc, result_queue, response, async_callback),
        name="AsyncCheckpointPersistJoin",
    )
    response.join_thread = join_thread
    try:
        proc.start()
        join_thread.start()
    except BaseException:
        # The caller cannot own this response until we return it.
        response.abort()
        raise
    return response


def _open_checkpoint(
    checkpoint_id: Optional[Path],
    storage_reader: Optional[StorageReader],
    rank: int,
) -> tuple[StorageReader, Metadata, bool]:
    """
    The reader a load goes through, and what that reader says the checkpoint holds.

    Args:
        checkpoint_id (Optional[Path]): Where the checkpoint is, if the caller named it.
        storage_reader (Optional[StorageReader]): The reader to read through, or None to
            open a file system one on ``checkpoint_id``, which the caller has checked is
            there to open one on.
        rank (int): This rank, which names the rank-local metadata of a checkpoint that
            has no shared one.

    Returns:
        tuple[StorageReader, Metadata, bool]: The reader, the metadata, and whether that
        metadata came from the shared ``.metadata``. A checkpoint written without
        collectives has only a ``{rank}.metadata`` apiece, and comes back False: its ranks
        never agreed on one description of it, so a load of it has none to plan against
        together either.
    """
    if storage_reader is None:
        storage_reader = FileSystemReader(checkpoint_id)
    elif checkpoint_id:
        storage_reader.initialize_reader(checkpoint_id)

    try:
        return storage_reader, storage_reader.load_metadata(), True
    except FileNotFoundError:
        return storage_reader, storage_reader.load_metadata(rank=rank), False


def _build_load_plan(
    planner: LoadPlanner, storage_reader: StorageReader, rank: int, world_size: int, use_collectives: bool,
) -> LoadPlan:
    """Coordinate local read identities and return this rank's finalized plan."""
    local_plan = storage_reader.optimize_local_plan(planner.build_local_plan())
    # Only read identities cross ranks; keep this rank's complete storage requests.
    all_local_plans = all_gather_object(local_plan.identity(), world_size, use_collectives)
    all_local_plans[rank if len(all_local_plans) > 1 else 0] = local_plan
    central_plan = planner.build_global_plan(all_local_plans)
    central_plan = storage_reader.optimize_global_plan(central_plan)
    return planner.finalize_plan(central_plan)


def load(
    state_dict: dict[str, Any],
    *,
    checkpoint_id: Optional[Union[Path, str]] = None,
    storage_reader: Optional[StorageReader] = None,
    planner: Optional[LoadPlanner] = None,
    no_dist: bool = False,
    use_collectives: bool = True,
    broadcast_replicated_tensors: bool = True,
    broadcast_groups: Optional[dict[tuple, Any]] = None,
    broadcast_batch_bytes: int = DEFAULT_BROADCAST_BATCH_BYTES,
    enable_consistency_check: bool = False,
) -> None:
    """
    Load a distributed checkpoint into state_dict in SPMD style.

    Each rank will try to read the least amount of data necessary
    to fulfill the requested state_dict. When loading DTensor instances,
    each rank only reads data for their local shards.

    Args:
        state_dict (dict[str, Any]): The state_dict to load the checkpoint into (modified in-place).
        checkpoint_id (Optional[Union[Path, str]]): The ID/path of this checkpoint instance (can be Path or str).
            Default None.
        storage_reader (Optional[StorageReader]): Instance of StorageReader. If None, FileSystemReader
            will be created based on checkpoint_id. Default None.
        planner (Optional[LoadPlanner]): Instance of LoadPlanner. If None, StandardLoadPlanner will be used.
            Default None.
        no_dist (bool): If True, load without cross-rank synchronization. Default False.
        use_collectives (bool): If False, each rank loads `.metadata` or `rank.metadata`,
            there is no communication between ranks, and each rank loads its own data. Default True,
            matching :func:`save`. A checkpoint written without it has no shared `.metadata`, and a
            load falls back to the rank-local one and turns this off by itself, so the default costs
            nothing to a checkpoint that cannot use it. What it does ask, as :func:`save` already
            does, is that **every rank of the default process group call this together**: the plan
            exchange runs on that group, so a rank that stays out of it leaves the others waiting on
            a gather that never completes. A rank with nothing to load still takes part, passing an
            empty state dict. Pass False to load on some of the ranks only.
        broadcast_replicated_tensors (bool): If True, a tensor that several ranks load identically is
            read by one of them and sent to the rest instead of every rank reading it. Which rank
            reads which tensor is chosen so that the reads spread evenly over the group. Default
            True, which divides what a load takes off storage by the number of ranks holding the
            same copy. Only consulted together with ``use_collectives``: without the plan exchange
            there is no way to tell which ranks load the same shard, so a load that asks for this
            without it quietly reads every copy instead, which is correct but no faster.
        broadcast_groups (dict): The Communication groups for broadcast, keyed by rank tuple.
            Only valid together with broadcast_replicated_tensors; built on demand when not given.
        broadcast_batch_bytes (int): Shards smaller than this are gathered into one buffer and
            broadcast together, so that the cost of starting a broadcast is paid once for many
            of them rather than once each. Larger shards are sent on their own. Zero turns the
            gathering off. Only consulted together with broadcast_replicated_tensors.
            Every rank must pass the same value: what a rank gathers together is worked
            out from this and from the plan, without asking anybody, so ranks that
            disagreed would broadcast in different shapes and wait on each other.
        enable_consistency_check (bool): Validate persisted chunk bounds, overlap and shared-metadata coverage.
            Default False. Key, shape and dtype checks remain active independently.

    Returns:
        None. The state_dict is modified in-place.
    """
    # Convert checkpoint_id to Path if it's a string
    checkpoint_id = Path(checkpoint_id) if isinstance(checkpoint_id, str) else checkpoint_id

    # Determine if we're in distributed mode
    use_collectives = False if no_dist else use_collectives

    # Check the arguments
    if broadcast_groups and not broadcast_replicated_tensors:
        raise ValueError("broadcast_groups is only used when broadcast_replicated_tensors is True.")
    if storage_reader is None and checkpoint_id is None:
        raise ValueError("Either storage_reader or checkpoint_id must be provided")

    # Set up planner
    planner = StandardLoadPlanner() if planner is None else planner

    # ``no_dist`` must also work in a plain Python process. Keep the real rank
    # when a process group exists so rank-local checkpoint metadata still
    # resolves correctly for callers inside distributed jobs.
    if no_dist and not dist.is_initialized():
        rank = 0
        world_size = 1
    else:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    is_coordinator = rank == 0

    # Open the checkpoint. One saved without collectives has no shared metadata to plan
    # against, so a load of it cannot exchange plans however it was asked to.
    storage_reader, metadata, is_global_metadata = _open_checkpoint(checkpoint_id, storage_reader, rank)
    if enable_consistency_check:
        validate_checkpoint_metadata(metadata, require_complete=is_global_metadata)
    use_collectives = use_collectives and is_global_metadata

    # Configure planner
    planner.configure_planner(
        state_dict=state_dict,
        metadata=metadata,
        is_coordinator=is_coordinator,
        rank=rank,
        broadcast_replicated_tensors=broadcast_replicated_tensors,
        use_collectives=use_collectives,
    )

    # Configure storage reader
    storage_reader.configure_reader(
        metadata=metadata,
        is_coordinator=is_coordinator,
        rank=rank,
    )

    final_plan = _build_load_plan(planner, storage_reader, rank, world_size, use_collectives)

    # Build the groups the broadcasts go through, and destroy them once the read is
    # done. Creating one is collective, so what decides whether to do it has to be
    # something every rank agrees on before anybody reads -- these three are, where
    # "does this rank hold a shared shard" is not.
    scope = (
        broadcast_groups_for_load(final_plan.items, broadcast_groups)
        if broadcast_replicated_tensors and use_collectives and world_size > 1
        else nullcontext(broadcast_groups)
    )

    # Execute read
    with scope as groups:
        storage_reader.execute_read(final_plan, planner, groups, broadcast_batch_bytes)
