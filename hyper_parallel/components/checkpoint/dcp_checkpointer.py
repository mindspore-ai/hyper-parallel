# Copyright 2025-2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Distributed-checkpoint (DCP) backend for :class:`CheckpointerBase`."""

__all__ = [
    "STEP_PREFIX",
    "DistributedCheckpointer",
    "initialize_optimizer_state",
]

import gc
import logging
import os
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist

from hyper_parallel import SkipDTensorDispatch
from hyper_parallel.core.optimizer import ShardedOptimizer
from hyper_parallel.core.optimizer.optimizer import LAZY_STATE_PREFIX, MixedPrecisionOptimizer
from hyper_parallel.models.build_options import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_torch_device,
)
from hyper_parallel.components.checkpoint.base import CheckpointerBase
from hyper_parallel.core.distributed_checkpoint import (
    StandardLoadPlanner,
    async_save as dcp_async_save,
    load as dcp_load,
    save as dcp_save,
)
from hyper_parallel.core.distributed_checkpoint.filesystem_storage import FileSystemReader
from hyper_parallel.core.distributed_checkpoint.utils import flatten_state_dict
from hyper_parallel.core.optimizer.adamw import AdamW as HyperAdamW
from hyper_parallel.core.optimizer.muon import Muon as HyperMuon


logger = logging.getLogger(__name__)


def _empty_cache() -> None:
    """Collect host and device memory around checkpoint I/O."""
    gc.collect()
    if IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE:
        get_torch_device().empty_cache()

# Layout of a checkpoint root:
#
#   checkpoints/
#   ├── latest_checkpoint_iteration.txt       # step number of the newest checkpoint
#   └── global_step_42/
#       ├── .metadata                         # DCP global metadata, written last
#       ├── __0_0.safetensors, ...            # DCP shard payloads
#       └── extra_state/
#           └── extra_state_rank_{R}.pt       # per-rank training state
#
# ``.metadata`` doubles as the completeness signal: ``FileSystemWriter``'s
# ``finalize_checkpoint`` only writes it after every rank's shard writes have
# been collected, so a directory carrying it holds a fully persisted checkpoint
# and one missing it was interrupted mid-save.
STEP_PREFIX = "global_step_"
LATEST_CHECKPOINT_FILE = "latest_checkpoint_iteration.txt"
_EXTRA_STATE_DIR = "extra_state"
_EXTRA_STATE_FILE = "extra_state_rank_{rank}.pt"
_DCP_METADATA_FILE = ".metadata"

# ``extra_state`` must carry this key; the checkpointer stamps a sentinel over
# it in the skeleton handed to an embedded-bundle load, so a load that read
# nothing back is distinguishable from a genuine restore. A real checkpoint is
# never written at a step this low.
_STEP_KEY = "global_step"
_UNRESTORED_STEP = -1


def _get_rank() -> int:
    """Return this process' global rank, or 0 outside a process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _barrier() -> None:
    """Synchronize all ranks, tolerating single-process (non-distributed) runs."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _prune_missing_extra_state(state: Dict[str, Any], available: set[str], prefix: str = "extra_state") -> None:
    """Keep fresh restore templates from masquerading as absent saved progress.

    Args:
        state: Mutable loading template whose missing fields must be removed.
        available: Persisted extra-state leaf names.
        prefix: Flattened name of the current subtree.
    """
    for key in list(state):
        name = f"{prefix}.{key}"
        if isinstance(state[key], dict) and state[key]:
            _prune_missing_extra_state(state[key], available, name)
            if not state[key] and name not in available:
                del state[key]
        elif name not in available:
            # Lists containing mappings or tensors expose their own leaves to DCP.
            leaves, _ = flatten_state_dict({name: state[key]})
            if not any(leaf in available for leaf in leaves):
                del state[key]


def _validate_partial_load_mode(mode: str) -> None:
    """Reject unknown partial-restore policies before starting checkpoint I/O."""
    if mode not in ("none", "model", "optimizer", "all"):
        raise ValueError(f"partial_load_mode must be none, model, optimizer or all, got {mode!r}")


def _read_checkpoint_model_keys(path: str) -> set[str]:
    """Read the persisted model namespace from shared or rank-local metadata."""
    reader = FileSystemReader(path)
    shared = os.path.isfile(os.path.join(path, _DCP_METADATA_FILE))
    metadata = reader.load_metadata(**({} if shared else {"rank": _get_rank()}))
    return {key.removeprefix("model.") for key in metadata.state_dict_metadata if key.startswith("model.")}


def _restore_lazy_markers(planned: Dict[str, Any], optimizer: Any, available: Any) -> None:
    """Skip primed slots only when the writer explicitly recorded an uninitialized parameter."""
    if optimizer is None:
        return
    targets = optimizer if isinstance(optimizer, list) else [optimizer]
    for index, target in enumerate(targets):
        if not isinstance(target, dict):
            continue
        prefix = f"optimizer.{index}." if isinstance(optimizer, list) else "optimizer."
        marker = prefix + LAZY_STATE_PREFIX
        lazy = {key[len(marker):] for key in available if key.startswith(marker)}
        if not lazy:
            continue
        state = prefix + "state."
        saved = {key[len(state):].rsplit(".", 1)[0] for key in available if key.startswith(state)}
        if lazy & saved:
            raise RuntimeError(f"Conflicting lazy and initialized optimizer state: {sorted(lazy & saved)}")
        # Keep the original template intact for torch's flattened state loader.
        # The callback releases the temporary slots after loading parameter groups.
        for key in list(planned):
            if key.startswith(state):
                name = key[len(state):].rsplit(".", 1)[0]
                if name in lazy:
                    planned.pop(key)
                    target[LAZY_STATE_PREFIX + name] = True


class _ModelStrictLoadPlanner(StandardLoadPlanner):
    """Apply the configured model and optimizer missing-key policy."""

    def __init__(self, partial_load_mode: str = "none") -> None:
        """Select namespaces permitted to omit requested checkpoint entries."""
        super().__init__()
        _validate_partial_load_mode(partial_load_mode)
        self.partial_load_mode = partial_load_mode

    def configure_planner(
            self,
            state_dict: Dict[str, Any],
            metadata: Any,
            **kwargs: Any,
    ) -> None:
        """Normalize optional state before flattening the load skeleton.

        Args:
            state_dict: Model, optimizer and optional extra-state loading template.
            metadata: Persisted checkpoint metadata.
            **kwargs: Planner configuration forwarded to the base implementation.
        """
        extra = state_dict.get("extra_state")
        if isinstance(extra, dict):
            extra_keys = {key for key in metadata.state_dict_metadata if key.startswith("extra_state.")}
            _prune_missing_extra_state(extra, extra_keys)
        super().configure_planner(state_dict, metadata, **kwargs)
        _restore_lazy_markers(self.state_dict, state_dict.get("optimizer"), metadata.state_dict_metadata)

    def _validate_missing_keys(self, missing_keys: List[str]) -> None:
        """Warn for permitted namespaces and reject every other requested missing key."""
        permitted, required = [], []
        for key in sorted(missing_keys):
            if self.partial_load_mode == "all":
                permitted.append(key)
            elif self.partial_load_mode == "model" and key.startswith("model."):
                permitted.append(key)
            elif self.partial_load_mode == "optimizer" and key.startswith("optimizer."):
                permitted.append(key)
            else:
                required.append(key)
        if permitted:
            logger.warning("Checkpoint is missing permitted entries; keeping current target values: %s", permitted)
        if required:
            raise RuntimeError(f"Checkpoint is incomplete; missing requested entries: {required}")


def _optimizer_parameters(optimizer: Any) -> List[torch.Tensor]:
    """Return trainable parameters managed by an optimizer."""
    parameters = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.requires_grad:
                parameters.append(param)
    return parameters


def _prime_optimizer_state(
    optimizer: Any,
    params: List[torch.Tensor],
) -> None:
    """Run a parameter-neutral optimizer step to materialize its state."""
    for param in params:
        param.grad = torch.zeros_like(param)
    for group in optimizer.param_groups:
        if "lr" in group:
            group["lr"] = 0.0
        if "weight_decay" in group:
            group["weight_decay"] = 0.0
    # zeros_like must retain DTensor dispatch so newly created state keeps the parameter mesh and placements.
    with SkipDTensorDispatch(no_skip={torch.zeros_like}):
        optimizer.step()


def _materialize_hyper_optimizer_state(
        optimizer: Any,
        params: List[torch.Tensor],
) -> bool:
    """Create lazy Hyper AdamW/Muon state without executing an update step."""
    if isinstance(optimizer, torch.optim.SparseAdam):
        for param in params:
            state = optimizer.state[param]
            state.setdefault("step", 0)
            for name in ("exp_avg", "exp_avg_sq"):
                if name not in state:
                    state[name] = torch.zeros_like(param)
        return True
    if isinstance(optimizer, HyperMuon):
        state_keys = ("momentum_buffer",)
    elif isinstance(optimizer, HyperAdamW):
        state_keys = ("exp_avg", "exp_avg_sq")
    else:
        return False

    param_ids = {id(param) for param in params}
    # zeros_like must retain DTensor dispatch so newly created state keeps the parameter mesh and placements.
    with SkipDTensorDispatch(no_skip={torch.zeros_like}):
        for group in optimizer.param_groups:
            group["step"] = group.get("step") or 0
            for param in group["params"]:
                if id(param) not in param_ids:
                    continue
                state = optimizer.state[param]
                for state_key in state_keys:
                    state.setdefault(
                        state_key,
                        torch.zeros_like(param, memory_format=torch.preserve_format),
                    )
                if isinstance(optimizer, HyperAdamW) and group.get("amsgrad", False):
                    state.setdefault(
                        "max_exp_avg_sq",
                        torch.zeros_like(param, memory_format=torch.preserve_format),
                    )
    return True


def _restore_optimizer_hyperparams(
    optimizer: Any,
    saved_hyperparams: List[tuple[Optional[float], Optional[float]]],
) -> None:
    """Restore optimizer hyperparameters after state priming."""
    for group, (lr, weight_decay) in zip(optimizer.param_groups, saved_hyperparams):
        if lr is not None:
            group["lr"] = lr
        if weight_decay is not None:
            group["weight_decay"] = weight_decay
    optimizer.zero_grad(set_to_none=True)


def _leaf_optimizers(optimizer: Any) -> List[Any]:
    """Return the concrete optimizers that own lazy tensor state."""
    inner_optimizer = (
        optimizer.optimizer
        if isinstance(optimizer, MixedPrecisionOptimizer)
        else optimizer
    )
    children = getattr(inner_optimizer, "chained_optimizers", None)
    if children is not None:
        return [leaf for child in children for leaf in _leaf_optimizers(child)]
    return [inner_optimizer]


def initialize_optimizer_state(optimizer: Any) -> bool:
    """Materialize optimizer state so a DCP load has entries to fill.

    ``Optimizer.state`` is empty until the first ``step()``, and DCP loads
    strictly into the keys the caller's state_dict already contains. Restoring a
    freshly built optimizer therefore reads *nothing* and silently resumes with
    zeroed moments --- the model continues from the checkpoint while Adam starts
    over. Priming with zero gradients creates the ``exp_avg`` / ``exp_avg_sq``
    entries the checkpoint will overwrite.

    Hyper AdamW and Muon states are created directly. This avoids running Muon's
    HSDP communication and Newton-Schulz update merely to allocate zero momentum.
    Unknown optimizer implementations retain the parameter-neutral priming-step
    fallback, with ``lr`` and ``weight_decay`` forced to zero.

    Args:
        optimizer: Optimizer whose state is materialized.

    Returns:
        Whether every leaf with trainable parameters carries per-parameter state.
        Empty or fully frozen leaves need no state allocation and are ignored.
    """
    if isinstance(optimizer, ShardedOptimizer) or isinstance(getattr(optimizer, "dense", None), ShardedOptimizer):
        # Owner-local templates allocate only requested slots without a priming step.
        return True
    leaf_optimizers = _leaf_optimizers(optimizer)
    if all(leaf_optimizer.state for leaf_optimizer in leaf_optimizers):
        return True

    leaf_parameters = {
        leaf_optimizer: _optimizer_parameters(leaf_optimizer)
        for leaf_optimizer in leaf_optimizers
        if not leaf_optimizer.state
    }
    leaf_parameters = {leaf: params for leaf, params in leaf_parameters.items() if params}
    if any(
            param.grad is not None
            for params in leaf_parameters.values()
            for param in params
    ):
        logger.warning(
            "Optimizer parameters already carry gradients; skipping state priming "
            "to avoid corrupting them. Optimizer state may not be restored."
        )
        return False

    for leaf_optimizer, params in leaf_parameters.items():
        if _materialize_hyper_optimizer_state(leaf_optimizer, params):
            continue
        saved_hyperparams = [
            (group.get("lr"), group.get("weight_decay"))
            for group in leaf_optimizer.param_groups
        ]
        try:
            _prime_optimizer_state(leaf_optimizer, params)
        finally:
            _restore_optimizer_hyperparams(leaf_optimizer, saved_hyperparams)

    return all(leaf_optimizer.state for leaf_optimizer in leaf_parameters)


class DistributedCheckpointer(CheckpointerBase):
    """Persist a training payload through ``hyper_parallel``'s DCP.

    ``extra_state`` can live in either of two layouts, chosen by
    ``extra_state_per_rank`` at save time:

    * ``True`` --- one ``torch.save`` file per rank under ``extra_state/``.
      Always correct.
    * ``False`` --- embedded in the DCP payload. Fewer files, but DCP
      deduplicates entries sharing an FQN across ranks (see
      ``distributed_checkpoint/utils.py::plan_ownership_masks``), so every rank
      restores whichever rank's copy won. Only valid when the extra state is
      rank-invariant.

    :meth:`load` auto-detects which layout a checkpoint on disk used, so the
    flag may differ from the run that produced it.
    """

    def __init__(self, extra_state_per_rank: bool = True, *, use_gloo: bool = False,
                 enable_consistency_check: bool = False, partial_load_mode: str = "none") -> None:
        """Select the extra-state layout and asynchronous coordination mode.

        Args:
            extra_state_per_rank: Save extra state in a separate file per rank.
            use_gloo: Use Gloo for asynchronous cross-rank coordination. False
                exchanges plans and write results through shared checkpoint storage.
                Only affects asynchronous saves.
            enable_consistency_check: Compare replicas on save and validate checkpoint chunk layouts on save/load.
                Disabled by default because each checked save scans tensors and exchanges digests.
            partial_load_mode: Permit missing model, optimizer or all requested entries, warning instead of raising.
                "none" requires complete requested state by default.
        """
        _validate_partial_load_mode(partial_load_mode)
        self.partial_load_mode = partial_load_mode
        self.extra_state_per_rank = extra_state_per_rank
        self.use_gloo = use_gloo
        self.enable_consistency_check = enable_consistency_check
        self._async_save_response: Optional[Any] = None

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extra_state_path(checkpoint_dir: str, rank: int) -> str:
        """Return this rank's extra_state file inside ``checkpoint_dir``."""
        return os.path.join(
            checkpoint_dir, _EXTRA_STATE_DIR, _EXTRA_STATE_FILE.format(rank=rank)
        )

    @staticmethod
    def _is_complete(checkpoint_path: str) -> bool:
        """Report whether ``checkpoint_path`` holds a fully persisted checkpoint.

        Presence of the DCP metadata file is the signal: it is written only once
        every rank's shards are on disk. ``use_collectives=False`` names it
        ``{rank}.metadata`` instead of a single shared ``.metadata``, so both
        spellings count.
        """
        if not os.path.isdir(checkpoint_path):
            return False
        if os.path.isfile(os.path.join(checkpoint_path, _DCP_METADATA_FILE)):
            return True
        return any(
            name.endswith(_DCP_METADATA_FILE) for name in os.listdir(checkpoint_path)
        )

    @staticmethod
    def _latest_pointer_path(checkpoint_dir: str) -> str:
        """Return the path of the newest-checkpoint pointer file."""
        return os.path.join(checkpoint_dir, LATEST_CHECKPOINT_FILE)

    def _write_latest_pointer(self, checkpoint_dir: str, global_step: int) -> None:
        """Record which checkpoint is newest, so resume need not scan the tree.

        Only the step number is stored: the directory name is
        ``STEP_PREFIX + step``, and that prefix is a module constant rather than
        anything configurable, so writing it down would just be a second copy of
        a value the reader already has.
        """
        with open(self._latest_pointer_path(checkpoint_dir), "w", encoding="utf-8") as handle:
            handle.write(f"{global_step}\n")

    def _read_latest_pointer(self, checkpoint_dir: str) -> Optional[str]:
        """Resolve the pointer file to a usable checkpoint directory.

        Returns ``None`` when the file is absent, unreadable, or names a
        checkpoint that is missing or incomplete --- every one of which is a
        reason to fall back to scanning rather than to fail.
        """
        pointer_path = self._latest_pointer_path(checkpoint_dir)
        if not os.path.isfile(pointer_path):
            return None

        try:
            with open(pointer_path, encoding="utf-8") as handle:
                global_step = int(handle.read().strip())
        except (OSError, ValueError):
            logger.warning(
                "Ignoring unreadable %s; falling back to scanning %s.",
                pointer_path,
                checkpoint_dir,
            )
            return None

        candidate = os.path.join(checkpoint_dir, f"{STEP_PREFIX}{global_step}")
        if not self._is_complete(candidate):
            logger.warning(
                "%s points at %s, which is missing or incomplete; falling back to "
                "scanning %s.",
                pointer_path,
                candidate,
                checkpoint_dir,
            )
            return None
        return candidate

    def _list_checkpoints(self, checkpoint_dir: str) -> List[tuple]:
        """List ``(step, path)`` for every complete checkpoint, oldest first."""
        if not os.path.isdir(checkpoint_dir):
            return []

        found = []
        for entry in os.listdir(checkpoint_dir):
            entry_path = os.path.join(checkpoint_dir, entry)
            if not os.path.isdir(entry_path) or not entry.startswith(STEP_PREFIX):
                continue
            try:
                step = int(entry[len(STEP_PREFIX):])
            except ValueError:
                continue
            if self._is_complete(entry_path):
                found.append((step, entry_path))

        found.sort(key=lambda item: item[0])
        return found

    def find_latest_checkpoint(self, checkpoint_dir: str) -> Optional[str]:
        """Return a complete checkpoint itself or the newest one under its root.

        The pointer file written after each save answers this in one read. It is
        only a cache, though --- checkpoints produced before it existed, or
        copied in by hand, are still found by scanning the directory. A
        checkpoint interrupted mid-save has no DCP metadata and is skipped by
        both paths, so resume never lands on a half-written one.

        Args:
            checkpoint_dir: Concrete checkpoint directory or root containing saved steps.
        """
        if self._is_complete(checkpoint_dir):
            return checkpoint_dir
        from_pointer = self._read_latest_pointer(checkpoint_dir)
        if from_pointer is not None:
            return from_pointer

        candidates = self._list_checkpoints(checkpoint_dir)
        if not candidates:
            return None
        return candidates[-1][1]

    # ------------------------------------------------------------------
    # Async coordination
    # ------------------------------------------------------------------

    def maybe_wait_for_async_save(self) -> None:
        """Block until an in-flight async save finishes.

        Safe to call when nothing is pending. This is the single entry point for
        async-save coordination --- it runs before every new save, before a
        restore, and at train end, so two saves never overlap and the process
        never exits with a half-persisted checkpoint. Publishing the checkpoint
        is not done here: the persist callback has already written the pointer by
        the time the future resolves, and waiting for this call to come around
        would leave the checkpoint unnamed until the next save.
        """
        if self._async_save_response is None:
            return

        rank = _get_rank()
        try:
            logger.info("[rank %s] waiting for async DCP save to finish...", rank)
            self._async_save_response.persist_completion.result()
            logger.info("[rank %s] async DCP save has been finished...", rank)
        except Exception:  # pylint: disable=broad-except
            logger.exception("[rank %s] async DCP save failed", rank)
            raise
        finally:
            self._async_save_response = None

    def abort_async_save(self) -> None:
        """Discard an in-flight checkpoint before process recovery.

        Completed checkpoints remain published. The attempted save-step marker
        belongs to the callback and is retained even when persistence is dropped.
        """
        if self._async_save_response is None:
            return
        self._async_save_response.abort()
        self._async_save_response = None

    def raise_for_failed_async_save(self) -> None:
        """Re-raise an in-flight async save's failure as soon as it is known.

        Non-blocking: a save still running is left alone, so a training loop can
        afford to ask every step. That is the point --- the thread that resolves
        the future cannot propagate anything into the training loop, so a failure
        otherwise waits for the next :meth:`maybe_wait_for_async_save`, which is
        the next save, and a long ``save_steps`` interval turns one failed save
        into thousands of wasted steps.
        """
        response = self._async_save_response
        if response is None or not response.persist_completion.done():
            return

        # Dropped before the raise, so one failed save is reported once rather
        # than at every step that follows it. The drain has nothing left to wait
        # for either way.
        self._async_save_response = None
        response.persist_completion.result()

    def _publish_latest(self, save_dir: str, step: int) -> None:
        """Point the latest-checkpoint file at a checkpoint that is fully on disk.

        Deliberately collective-free: the async path calls this from its persist
        callback, which runs on a background thread while the training loop is
        still issuing its own collectives, and a ``dist`` call from there would
        race them. Rank 0 writing on its own is enough, because the persisting
        child processes coordinate among themselves and rank 0 hosts their
        coordinator --- its success already implies every rank's shards and the
        shared ``.metadata`` have landed.
        """
        if _get_rank() == 0:
            self._write_latest_pointer(os.path.dirname(save_dir), step)

        logger.info(
            "Distributed checkpoint saved successfully: global_step=%s, dir=%s",
            step,
            save_dir,
        )

    def _finalize_checkpoint(self, save_dir: str, step: int) -> None:
        """Publish a synchronously written checkpoint as the newest one.

        The leading barrier holds rank 0 until every rank has finished writing,
        so the pointer is never published over a checkpoint that is still being
        assembled; the trailing one keeps the ranks in step afterwards. The async
        path cannot borrow this and publishes from its persist callback instead.
        """
        _barrier()
        self._publish_latest(save_dir, step)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        path: str,
        state: Dict[str, Any],
        *,
        global_step: int,
        save_async: bool = False,
    ) -> None:
        """Write ``state`` into ``path``; see :meth:`CheckpointerBase.save`."""
        # Never let two saves overlap: they would compete for host memory and,
        # in async mode, race on the checkpoint directory.
        self.maybe_wait_for_async_save()

        payload = dict(state)
        extra_state = payload.pop("extra_state", None)

        if extra_state is not None and self.extra_state_per_rank:
            os.makedirs(os.path.join(path, _EXTRA_STATE_DIR), exist_ok=True)
            _barrier()
            # Written before the shards so that every persisted model/optimizer
            # payload is already backed by the progress state to resume from it.
            torch.save(extra_state, self._extra_state_path(path, _get_rank()))
        else:
            os.makedirs(path, exist_ok=True)
            _barrier()
            if extra_state is not None:
                payload["extra_state"] = extra_state

        # Free residual training-step allocations before DCP allocates its
        # collective buffers for the gather pass.
        _empty_cache()

        if save_async:
            # Publishing from the persist callback, rather than from the next
            # ``maybe_wait_for_async_save``, is what keeps the pointer honest:
            # a run that dies after an async save has landed but before the
            # next save would otherwise leave a complete checkpoint on disk
            # that the pointer never names.
            self._async_save_response = dcp_async_save(
                payload,
                checkpoint_id=path,
                use_gloo=self.use_gloo,
                callback=partial(self._publish_latest, path, global_step),
                enable_consistency_check=self.enable_consistency_check,
            )
            logger.info("Async DCP save dispatched: %s", path)
        else:
            dcp_save(payload, checkpoint_id=path, enable_consistency_check=self.enable_consistency_check)
            logger.info("Sync DCP save completed: %s", path)

        _empty_cache()

        if not save_async:
            self._finalize_checkpoint(path, global_step)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(
        self,
        path: str,
        state: Dict[str, Any],
        *,
        extra_state_skeleton: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fill ``state`` from ``path``; see :meth:`CheckpointerBase.load`.

        Args:
            path: Checkpoint directory to read.
            state: Payload whose existing tensors receive the stored values.
            extra_state_skeleton: Training state template, or None to skip it.

        Returns:
            The populated state payload.
        """
        self.maybe_wait_for_async_save()

        # Auto-detect the layout the checkpoint was written with, so the
        # configured ``extra_state_per_rank`` may differ from the producing run.
        extra_state_file = self._extra_state_path(path, _get_rank())
        from_file = os.path.isfile(extra_state_file)
        rank_file_missing = not from_file
        if rank_file_missing and extra_state_skeleton is not None:
            extra_state_file = self._extra_state_path(path, 0)
            from_file = os.path.isfile(extra_state_file)

        if extra_state_skeleton is not None and not from_file:
            skeleton = dict(extra_state_skeleton)
            skeleton[_STEP_KEY] = _UNRESTORED_STEP
            state["extra_state"] = skeleton

        try:
            dcp_load(
                state,
                checkpoint_id=path,
                planner=_ModelStrictLoadPlanner(partial_load_mode=self.partial_load_mode),
                enable_consistency_check=self.enable_consistency_check,
            )
        except Exception:
            logger.exception("Failed to load checkpoint from %s", path)
            raise

        if extra_state_skeleton is not None:
            state["extra_state"] = self._read_extra_state(
                path, state, extra_state_file, from_file
            )
            if rank_file_missing and from_file:
                # Rank zero supplies common progress, but cannot supply another rank's RNG.
                state["extra_state"].pop("rng_state", None)

        # Hold every rank here until all of them have finished reading, so no
        # rank starts training against a checkpoint others are still loading.
        _barrier()
        return state

    def validate_model_keys(self, path: str, expected_keys: set[str], *,
                            allowed_extra_keys: Optional[set[str]] = None) -> None:
        """Check the global trainable namespace before a PEFT restore mutates live tensors.

        Args:
            path: Checkpoint directory containing shared or rank-local DCP metadata.
            expected_keys: Required model state keys requested by this rank, without a model prefix.
            allowed_extra_keys: Known local state allowed in the checkpoint but not loaded.
                None requires an exact match of the global trainable namespace.
        """
        available, error = set(), None
        try:
            available = _read_checkpoint_model_keys(path)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Every rank must reach the same preflight exchange even if its storage read fails.
            error = f"{type(exc).__name__}: {exc}"
        local = (set(expected_keys), set(allowed_extra_keys or ()), available, error)
        inventories = [local]
        if dist.is_available() and dist.is_initialized():
            inventories = [None] * dist.get_world_size()
            dist.all_gather_object(inventories, local)
        required_sets, optional_sets, persisted_sets, read_errors = zip(*inventories)
        errors = [message for message in read_errors if message is not None]
        if errors:
            raise RuntimeError(f"Cannot validate PEFT checkpoint model keys: {errors}")
        expected = set().union(*required_sets)
        allowed = set().union(*optional_sets)
        persisted = set().union(*persisted_sets)
        missing = sorted(f"model.{key}" for key in expected - persisted)
        unexpected = sorted(f"model.{key}" for key in persisted - expected - allowed)
        if (missing and self.partial_load_mode not in ("model", "all")) or unexpected:
            raise RuntimeError(
                "PEFT checkpoint trainable keys differ from the current model: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

    def load_rank_dataloader_states(self, path: str, global_step: int,
                                    reader_ranks: Optional[range] = None) -> list[dict[str, Any]]:
        """Read saved data streams, including ranks absent from the current mesh.

        Args:
            path: Complete checkpoint step directory.
            global_step: Expected committed optimizer step.
            reader_ranks: One producing rank per saved DP lane, when known.
        """
        if reader_ranks is None:
            files = sorted((Path(path) / _EXTRA_STATE_DIR).glob("extra_state_rank_*.pt"))
            if not files:
                raise ValueError("Elastic Online resume requires checkpoint.save_extra_state_per_rank=true")
        else:
            files = [Path(self._extra_state_path(path, rank)) for rank in reader_ranks]
        states = []
        for file in files:
            extra = torch.load(file, map_location="cpu", weights_only=False, mmap=True)
            if extra["global_step"] != global_step:
                raise ValueError("Checkpoint rank states belong to different optimizer steps")
            if extra.get("train_dataloader"):
                states.append(extra["train_dataloader"])
        return states

    def _read_extra_state(
        self,
        path: str,
        state: Dict[str, Any],
        extra_state_file: str,
        from_file: bool,
    ) -> Dict[str, Any]:
        """Return the extra_state bundle from wherever the checkpoint kept it."""
        if from_file:
            logger.info("Reading extra_state from %s", extra_state_file)
            return torch.load(extra_state_file, weights_only=False)

        extra = state.get("extra_state") or {}
        if extra.get(_STEP_KEY, _UNRESTORED_STEP) == _UNRESTORED_STEP:
            raise FileNotFoundError(
                f"Checkpoint {path} carries no training state for rank "
                f"{_get_rank()}: neither a per-rank file ({extra_state_file}) nor "
                "an extra_state entry inside the DCP. Resume needs the progress "
                "state saved beside the model shards; set "
                "checkpoint.restore_train_state=false to load the weights only."
            )
        logger.info("Read extra_state embedded in the DCP state dict")
        return extra
