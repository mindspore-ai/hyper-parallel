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
"""Runtime patches installed for the duration of a level-1 dry run.

A dry run keeps the real training path and replaces only the steps that need
peers: collectives whose output the fake backend never writes, rank-0 duties
that no other process will perform, and expert IDs whose rows never left this
rank. :func:`dry_run_patches` installs those replacements around trainer
construction and training and restores them on exit, so production modules
carry no dry-run branches and keep looking up their normal helpers.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
import os
import sys

logger = logging.getLogger(__name__)

_MISSING = object()


def _dry_run_discover_indexed_paths(
    current_path: str,
    rank: int,
    world_size: int,
    distributed_walk: bool,
    file_suffix: str,
) -> list[str]:
    """Walk every shard in rank order instead of gathering per-rank layouts."""
    del rank
    # Imported lazily so importing this module stays torch-free.
    from hyper_parallel.data.indexed import indexed_data_config  # pylint: disable=C0415

    if not distributed_walk:
        return indexed_data_config._walk_data_directories(  # pylint: disable=protected-access
            [current_path], file_suffix)

    subdirectories = []
    top_files = []
    for name in os.listdir(current_path):
        path = os.path.join(current_path, name)
        if os.path.isdir(path):
            subdirectories.append(path)
        elif name.endswith(file_suffix):
            top_files.append(os.path.splitext(path)[0] if file_suffix == ".bin" else path)
    file_paths = list(top_files)
    for shard_rank in range(world_size):
        file_paths.extend(
            indexed_data_config._walk_data_directories(  # pylint: disable=protected-access
                subdirectories[shard_rank::world_size], file_suffix)
        )
    return file_paths


def _dry_run_is_cache_builder_rank(shared_storage: bool) -> bool:
    """The single dry-run process builds the shared cache whatever its rank."""
    del shared_storage
    return True


def _make_dry_run_create_dataloader_context(original):
    """Force every dry-run rank to read its own input instead of broadcasting."""

    def create_dataloader_parallel_context(
        mesh_context,
        *,
        data_index_cache: bool = False,
        tp_source_rank: int | None = 0,
        shared_storage: bool = True,
        barrier=None,
    ):
        """Force every dry-run rank to read its own DataLoader input."""
        tp_size = int(getattr(mesh_context, "tp_size", 1))
        if tp_source_rank is not None and tp_size > 1 and 0 <= tp_source_rank < tp_size:
            logger.info(
                "Dry run: this process owns its DataLoader input; "
                "the TP batch broadcast (tp_source_rank=%d) is skipped.",
                tp_source_rank,
            )
            tp_source_rank = None
        return original(
            mesh_context,
            data_index_cache=data_index_cache,
            tp_source_rank=tp_source_rank,
            shared_storage=shared_storage,
            barrier=barrier,
        )

    return create_dataloader_parallel_context


def _make_dry_run_broadcast(original):
    """Refuse a TP batch broadcast that would leave receivers uninitialized."""

    def broadcast(self, cp_local_batch, cu_seq_lens=None, *, broadcast_all_fields: bool = False):
        """Refuse a TP batch broadcast that would leave receivers uninitialized."""
        if (self.parallel_context.tp_source_rank is not None
                and self.parallel_context.tp_world_size > 1):
            raise RuntimeError(
                "A dry run cannot broadcast the batch: this process stands "
                "for one logical rank, but the batch is read only on TP rank "
                f"{self.parallel_context.tp_source_rank}. Build the DataLoader "
                "context with tp_source_rank=None so this process reads its own "
                "input (see create_dataloader_parallel_context)."
            )
        return original(
            self, cp_local_batch, cu_seq_lens, broadcast_all_fields=broadcast_all_fields)

    return broadcast


def _dry_run_is_index_cache_owner(rank: int) -> bool:
    """The single dry-run process fetches a missing shared index cache."""
    del rank
    return True


def _dry_run_all_gather_object(obj, world_size: int, use_collectives: bool):
    """Return only this process's own object instead of copies for every rank."""
    del world_size, use_collectives
    return [obj]


def _dry_run_ep_exchange_counts(counts, group=None):
    """Every peer sends back the counts this rank sent it."""
    del group
    return counts.clone()


def _dry_run_all_to_all(x, send_counts: list[int], recv_counts: list[int], group=None):
    """Return the payload unchanged after checking the caller's counts add up."""
    del group
    if sum(send_counts) != x.shape[0]:
        raise ValueError(
            f"dry-run all_to_all: send counts sum to {sum(send_counts)} "
            f"but the payload has {x.shape[0]} rows")
    if sum(recv_counts) != sum(send_counts):
        raise ValueError(
            "dry-run all_to_all: receive counts must sum to the send total "
            f"({sum(recv_counts)} != {sum(send_counts)})")
    return x


def _dry_run_ep_local_expert_ids(self, global_ids):
    """Fold slots that never left this rank onto its local expert range."""
    return global_ids % self.local_experts


def _dry_run_local_expert_indices(
    indices, expert_offset: int, local_expert_count: int
):
    """Fold received rows that never left this rank onto its local experts."""
    del expert_offset
    return indices % local_expert_count


class _Patcher:
    """Record and restore attribute replacements, including imported aliases."""

    def __init__(self) -> None:
        self._saved: list[tuple[object, str, object]] = []

    def patch(self, obj: object, name: str, value: object, *, aliases: bool = False) -> object:
        """Replace ``obj.name`` and optionally every loaded hyper_parallel alias."""
        original = getattr(obj, name)
        self._set(obj, name, value)
        if aliases:
            for module in list(sys.modules.values()):
                module_name = getattr(module, "__name__", "")
                if not isinstance(module_name, str):
                    continue
                if not (module_name == "hyper_parallel" or module_name.startswith("hyper_parallel.")):
                    continue
                if module is obj:
                    continue
                for attr, candidate in list(vars(module).items()):
                    if candidate is original:
                        self._set(module, attr, value)
        return original

    def _set(self, obj: object, name: str, value: object) -> None:
        self._saved.append((obj, name, getattr(obj, name, _MISSING)))
        setattr(obj, name, value)

    def restore(self) -> None:
        """Restore every replaced attribute in reverse order."""
        while self._saved:
            obj, name, original = self._saved.pop()
            if original is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, original)


def _install(patcher: _Patcher) -> None:
    # Imported lazily so importing this module stays torch-free.
    from hyper_parallel.core.distributed_checkpoint import api  # pylint: disable=C0415
    from hyper_parallel.data.indexed import indexed_data_config  # pylint: disable=C0415
    from hyper_parallel.data.parallel import batch_parallel, dataloader_parallel  # pylint: disable=C0415
    from hyper_parallel.data.tools import io  # pylint: disable=C0415
    from hyper_parallel.distributed.expert_parallel import collectives, ep_context, experts  # pylint: disable=C0415

    patcher.patch(indexed_data_config, "_discover_indexed_paths", _dry_run_discover_indexed_paths)
    patcher.patch(dataloader_parallel, "_is_global_cache_builder_rank", _dry_run_is_cache_builder_rank)
    patcher.patch(
        dataloader_parallel,
        "create_dataloader_parallel_context",
        _make_dry_run_create_dataloader_context(dataloader_parallel.create_dataloader_parallel_context),
        aliases=True,
    )
    patcher.patch(
        batch_parallel.TPBatchBroadcaster,
        "broadcast",
        _make_dry_run_broadcast(batch_parallel.TPBatchBroadcaster.broadcast),
    )
    patcher.patch(io, "_is_index_cache_owner", _dry_run_is_index_cache_owner)
    patcher.patch(api, "all_gather_object", _dry_run_all_gather_object)
    patcher.patch(collectives, "ep_exchange_counts", _dry_run_ep_exchange_counts, aliases=True)
    patcher.patch(collectives, "ep_all_to_all", _dry_run_all_to_all, aliases=True)
    patcher.patch(collectives, "ep_all_to_all_async", _dry_run_all_to_all, aliases=True)
    patcher.patch(ep_context.EPContext, "_local_expert_ids", _dry_run_ep_local_expert_ids)
    patcher.patch(experts, "_local_expert_indices", _dry_run_local_expert_indices, aliases=True)


@contextmanager
def dry_run_patches() -> Iterator[None]:
    """Install the dry-run replacements for the lifetime of one training run.

    Yields:
        None. The patches are active only inside the ``with`` block.
    """
    patcher = _Patcher()
    try:
        _install(patcher)
        yield
    finally:
        patcher.restore()
