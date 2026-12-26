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

A dry run keeps the real training path and replaces only steps whose input
value cannot be produced without peers: collectives the fake backend leaves
unwritten, rank-0 filesystem duties no other process will perform, expert
IDs whose rows never left this rank, and replica topology deduction that would
read the visible accelerator count of the host instead of the simulated
single-process world. Everything else (control flow, barriers, dataset cache
build ordering) runs unchanged against the fake backend.
:func:`dry_run_patches` installs those replacements around trainer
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
    from hyper_parallel.data.offline import build_dataset  # pylint: disable=C0415

    if not distributed_walk:
        return build_dataset._walk_data_directories(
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
            build_dataset._walk_data_directories(
                subdirectories[shard_rank::world_size], file_suffix)
        )
    return file_paths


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


def _dry_run_is_index_cache_owner(rank: int) -> bool:
    """The single dry-run process fetches a missing shared index cache."""
    del rank
    return True


def _dry_run_all_gather_object(local_object, world_size: int, use_collectives: bool):
    """Return this rank's own object as a one-element gather list.

    A single dry-run process has only its own plan/write results, matching the
    non-collective gather path. Callers handle a one-element list: the planner's
    ``_own_plan_index`` and ``_build_load_plan`` fall back to index 0, and other
    consumers (broadcast groups, finalize results) only iterate the entries.
    Returning ``world_size`` copies would tell the planner every peer holds this
    rank's shards and change ownership/redundancy decisions.
    """
    del world_size, use_collectives
    return [local_object]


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


def _make_dry_run_halo_exchange(original, get_backend):
    """Keep one-way convolution halos differentiable without reading an absent peer."""
    def exchange(input_tensor, input_splits, output_splits, group=None):
        """Use the native exchange for real groups and two-way transfers."""
        recv_rows = sum(output_splits)
        if (input_tensor.shape[0] and recv_rows) or get_backend(group) != "fake":
            return original(input_tensor, input_splits, output_splits, group=group)

        # At the first CP rank backward receives without sending, and at the
        # last rank forward does. FakeProcessGroup cannot copy from zero rows.
        # An empty reduction retains the gradient edge without reading tail values.
        zero = input_tensor[:0].sum()
        return zero.expand(recv_rows, *input_tensor.shape[1:]).clone()

    return exchange


def _make_dry_run_all_to_all():
    """Return a distinct all-to-all replacement for one patched attribute.

    ``ep_all_to_all`` and ``ep_all_to_all_async`` get separate function objects
    so restore can tell which production original each late-imported alias
    belongs to.
    """

    def ep_all_to_all(x, send_counts: list[int], recv_counts: list[int], group=None):
        """Return the payload unchanged after checking the caller's counts add up."""
        return _dry_run_all_to_all(x, send_counts, recv_counts, group)

    return ep_all_to_all


def _dry_run_ep_local_expert_ids(self, global_ids):
    """Fold slots that never left this rank onto its local expert range."""
    return global_ids % self.local_experts


def _dry_run_local_expert_indices(
    indices, expert_offset: int, local_expert_count: int
):
    """Fold received rows that never left this rank onto its local experts."""
    del expert_offset
    return indices % local_expert_count


def _dry_run_auto_deduce_replica_count(self) -> None:
    """Keep single-process fake PG runs on full dedup without node splitting.

    All simulated ranks live in one process, so there is no node boundary to
    split replicate groups at. Reading the visible accelerator count would
    falsely mark the simulated single-node world as inter-node.
    """
    del self


class _Patcher:
    """Record and restore attribute replacements, including imported aliases."""

    def __init__(self) -> None:
        self._saved: list[tuple[object, str, object]] = []
        self._replacements: list[tuple[object, object]] = []

    def patch(self, obj: object, name: str, value: object, *, aliases: bool = False) -> object:
        """Replace ``obj.name`` and optionally every loaded hyper_parallel alias."""
        original = getattr(obj, name)
        self._set(obj, name, value)
        self._replacements.append((value, original))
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
        """Restore every replaced attribute in reverse order.

        Modules imported while the patches were active can bind a patched
        function into their namespace after ``patch(aliases=True)`` scanned the
        already-loaded modules. After rolling back recorded attributes, scan
        the hyper_parallel modules again and restore any attribute still
        pointing at a patched function.
        """
        while self._saved:
            obj, name, original = self._saved.pop()
            if original is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, original)
        replacements = {
            id(value): original
            for value, original in self._replacements
            if value is not original
        }
        if not replacements:
            return
        for module in list(sys.modules.values()):
            module_name = getattr(module, "__name__", "")
            if not isinstance(module_name, str) or module_name == __name__:
                # Skip this module: its own helper definitions are the patched
                # values, not late-imported aliases.
                continue
            if not (module_name == "hyper_parallel" or module_name.startswith("hyper_parallel.")):
                continue
            for attr, candidate in list(vars(module).items()):
                original = replacements.get(id(candidate))
                if original is not None and candidate is not original:
                    setattr(module, attr, original)


def _install(patcher: _Patcher) -> None:
    """Queue every level-1 simulation-only patch on ``patcher``.

    Only helpers whose value cannot be derived without peers, or whose local
    device/topology query describes the host instead of the simulated
    single-process world, are patched; ordinary local computation stays
    untouched.

    Args:
        patcher: Patch stack collecting replacements for the ``with`` scope.
    """
    # Imported lazily so importing this module stays torch-free.
    from hyper_parallel.components.modules.attention.linear_attention_utils import (  # pylint: disable=C0415
        cp_convolution,
    )
    from hyper_parallel.core.distributed_checkpoint import utils as dcp_utils  # pylint: disable=C0415
    from hyper_parallel.core.optimizer import optimizer  # pylint: disable=C0415
    from hyper_parallel.data.offline import build_dataset  # pylint: disable=C0415
    from hyper_parallel.data.parallel import dataloader_parallel  # pylint: disable=C0415
    from hyper_parallel.data.tools import io  # pylint: disable=C0415
    from hyper_parallel.distributed.expert_parallel import collectives, ep_context, experts  # pylint: disable=C0415

    # Patch the halo call site, leaving other variable-split collectives untouched.
    patcher.patch(
        cp_convolution,
        "differentiable_all_to_all_single",
        _make_dry_run_halo_exchange(
            cp_convolution.differentiable_all_to_all_single, cp_convolution.dist.get_backend),
    )
    patcher.patch(
        optimizer.BaseDistributedOptimizer,
        "_auto_deduce_replica_count",
        _dry_run_auto_deduce_replica_count,
    )
    patcher.patch(
        build_dataset, "_discover_indexed_paths", _dry_run_discover_indexed_paths, aliases=True)
    patcher.patch(
        dataloader_parallel,
        "create_dataloader_parallel_context",
        _make_dry_run_create_dataloader_context(dataloader_parallel.create_dataloader_parallel_context),
        aliases=True,
    )
    patcher.patch(io, "_is_index_cache_owner", _dry_run_is_index_cache_owner)
    patcher.patch(dcp_utils, "all_gather_object", _dry_run_all_gather_object, aliases=True)
    patcher.patch(collectives, "ep_exchange_counts", _dry_run_ep_exchange_counts, aliases=True)
    patcher.patch(collectives, "ep_all_to_all", _make_dry_run_all_to_all(), aliases=True)
    patcher.patch(collectives, "ep_all_to_all_async", _make_dry_run_all_to_all(), aliases=True)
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


__all__ = ["dry_run_patches"]
