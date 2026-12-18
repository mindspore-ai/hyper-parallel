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
"""Communicate checkpoint plans, consistency reports and write results through files on shared storage."""

import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from typing import Any, Optional, Union

from hyper_parallel.core.distributed_checkpoint.planner import SavePlan
from hyper_parallel.core.distributed_checkpoint.storage import WriteResult
from hyper_parallel.core.distributed_checkpoint.utils import dcp_timer_decorator, logger


class FileType(Enum):

    LOCAL_PLAN = auto()
    STORAGE_DATA = auto()
    CONSISTENCY = auto()
    CONSISTENCY_RESULT = auto()


def batch_read_worker(file_batch: tuple[int], checkpoint_id: str, file_type: FileType) -> list:
    """
    Read one batch of files, waiting for the files that the other ranks have not written yet.

    Args:
        file_batch (tuple[int]): Contiguous file ids this worker is responsible for.
        checkpoint_id (str): Checkpoint directory holding the files.
        file_type (FileType): Which kind of file to read, local plan or storage data.

    Returns:
        list: Content of every file of ``file_batch``, in the order of the batch.

    Raises:
        TimeoutError: If some files are still unreadable after 1800 seconds.
    """
    results = [None] * len(file_batch)
    file_to_read = file_batch
    first_file_id = file_batch[0]

    # Read files in a round-robin manner,
    # If a file has not been generated yet, skip it and proceed to the next file.
    # Until all files have been read.
    timeout = 1800
    deadline = time.monotonic() + timeout
    while True:
        if not file_to_read:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"After waiting for 1800 seconds, "
                f"the {file_type.name} files: {file_to_read} still have not been read completely."
            )
        file_not_read = []
        for file_id in file_to_read:
            ret = load_file(checkpoint_id, file_type, file_id)
            if ret is None:
                file_not_read.append(file_id)
            else:
                results[file_id - first_file_id] = ret
        file_to_read = tuple(file_not_read)

    return results


@dcp_timer_decorator
def parallel_read_files(
    file_list: tuple[int],
    checkpoint_id: str,
    file_type: FileType,
    max_workers: int = 32
) -> list:
    """
    Split the total file list into multiple batches
    based on the number of parallel threads,
    then perform multi-threaded parallel reading to improve read efficiency.
    """
    if not file_list:
        return []

    batches, max_workers = construct_file_batches(file_list, max_workers)
    logger.info(
        "parallel read files, file type: %s, file count: %d, max read workers: %d",
        file_type.name, len(file_list), max_workers
    )

    # Use the thread pool to read data concurrently, improving the read efficiency.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        all_results = tuple(
            executor.map(lambda b: batch_read_worker(b, checkpoint_id, file_type), batches)
        )
    return [result for batch_results in all_results for result in batch_results]


def construct_file_batches(file_list: tuple[int], max_workers: int) -> (list[tuple[int]], int):
    """
    Split the total file list into multiple batches
    based on the number of parallel threads
    """
    n = len(file_list)
    max_workers = min(max_workers, n)
    if max_workers == 0:
        raise ValueError("Max workers number for parallel read batch file is 0!")
    batch_size = (n + max_workers - 1) // max_workers
    # Split the file list into max_workers sublists.
    batches = [
        file_list[i * batch_size: (i + 1) * batch_size]
        for i in range(max_workers)
    ]
    batches = [b for b in batches if b]
    return batches, max_workers


@dcp_timer_decorator
def gather_all_results_from_storage(
    checkpoint_id: str,
    is_coordinator: bool,
    world_size: int,
    results: Union[SavePlan, WriteResult],
    file_type: FileType,
    file_id: int
) -> list:
    """
    All node data is collected from the storage,
    which is classified into local plans, consistency reports and storage data.
    In the first step, each rank writes its own data.
    In the second step, every rank reads local plans. Only rank 0 reads consistency reports and write results.
    """
    logger.info("gather all results from storage, file type: %s", file_type.name)
    write_file(checkpoint_id, file_type, file_id, results)
    if not is_coordinator and file_type in (FileType.STORAGE_DATA, FileType.CONSISTENCY):
        return []

    # Plans have concurrent readers on every rank; other phases are coordinator-only.
    if file_type == FileType.LOCAL_PLAN:
        max_workers = min(16, max(os.cpu_count() // 32, 1))
    else:
        max_workers = min(64, max(os.cpu_count() // 2, 1))
    file_list = tuple(range(0, world_size))
    gathered = parallel_read_files(file_list,
                                   checkpoint_id,
                                   file_type,
                                   max_workers=max_workers)
    return gathered


def exchange_consistency_result(checkpoint_id: str, is_coordinator: bool,
                                result: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Publish rank zero's decision atomically; peers read only this small result."""
    if is_coordinator:
        write_file(checkpoint_id, FileType.CONSISTENCY_RESULT, 0, result)
        return result
    return parallel_read_files((0,), checkpoint_id, FileType.CONSISTENCY_RESULT, max_workers=1)[0]


def assemble_file_path(checkpoint_id: str, file_type: FileType, file_id: int) -> str:
    """
    Assemble file path to exchanges its results through.

    Args:
        checkpoint_id (str): Checkpoint directory holding the exchange files.
        file_type (FileType): Which kind of file, local plan or storage data.
        file_id (int): Rank that owns the file.

    Returns:
        str: Path of that rank's file.
    """
    return f"{checkpoint_id}/{file_type.name}_{file_id}.pkl"


def _safe_remove_file(file_path: str) -> None:
    """
    Delete a file that has been read, without letting the delete fail the load.

    What it held has already been read, so a file that will not go is a leftover worth a
    warning rather than a reason to fail a save that has its data. One attempt is enough:
    what refuses here - a read-only mount, a directory this rank may not write in - does
    not clear by asking again.

    Args:
        file_path (str): File to delete.
    """
    try:
        os.remove(file_path)
    except FileNotFoundError:
        pass
    except Exception as e:  # pylint: disable=broad-except
        logger.warning(
            "Could not remove the checkpoint exchange file %s, because the error: %s", file_path, e
        )


def load_file(checkpoint_id: str, file_type: FileType, file_id: int) -> Any:
    """
    Reads files from the storage.
    Currently, this function is mainly used to
    asynchronously save local plan and storage data files.

    Args:
        checkpoint_id (str): Checkpoint directory holding the file.
        file_type (FileType): Which kind of file to read, local plan or storage data.
        file_id (int): Id of the file within that kind.

    Returns:
        Any: The unpickled content of the file.
    """
    file_path = assemble_file_path(checkpoint_id, file_type, file_id)

    try:
        with open(file_path, "rb") as f:
            result = pickle.load(f)
    except FileNotFoundError:
        # The rank that owns this file has not written it yet; the caller comes back round.
        return None

    # Only rank zero reads reports and write results; plans and decisions have multiple readers.
    if file_type in (FileType.STORAGE_DATA, FileType.CONSISTENCY):
        _safe_remove_file(file_path)
    return result


@dcp_timer_decorator
def write_file(
    checkpoint_id: str,
    file_type: FileType,
    file_id: int,
    content: Any,
) -> None:
    """
    Write files to the storage.
    Currently, this function is mainly used to
    asynchronously save local plan and storage data files.

    Args:
        checkpoint_id (str): Checkpoint directory to write into.
        file_type (FileType): Which kind of file to write, local plan or storage data.
        file_id (int): Id of the file within that kind.
        content (Any): What to pickle into it.
    """
    final_path = assemble_file_path(checkpoint_id, file_type, file_id)

    temporary_path = f"{final_path}.tmp"
    try:
        # Same-directory replacement publishes only a completely written, closed pickle.
        with open(temporary_path, "wb") as target:
            pickle.dump(content, target, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, final_path)
    finally:
        _safe_remove_file(temporary_path)

    logger.info("write file type: %s, file path: %s", file_type.name, final_path)
