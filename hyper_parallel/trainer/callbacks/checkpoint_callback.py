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
"""CheckpointerCallback --- save/restore policy on top of a Checkpointer."""

__all__ = ["CheckpointerCallback"]

import math
import os
import random
import shutil
import time
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch

from hyper_parallel.trainer.runtime.timers import get_timers
from hyper_parallel.components.checkpoint import build_checkpointer
from hyper_parallel.components.checkpoint.dcp_checkpointer import (
    STEP_PREFIX,
    initialize_optimizer_state,
)
from hyper_parallel.components.optim.quantized_parameters import refresh_quantized_parameters
from hyper_parallel.core.fully_shard.extension import is_fsdp_local_tensor_extension
from hyper_parallel.components.optim.mixed_precision_optimizer import (
    MIXED_PRECISION_OPTIMIZER_STATE_KEY,
    MixedPrecisionOptimizer,
)
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.distributed_checkpoint.utils import all_gather_object, flatten_state_dict
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.data.batching.elastic_online import online_state
from hyper_parallel.high_availability.group_registry import is_recovery_reboot
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models._transformers.model_builder import (
    validate_model_init_dtype,
)
from hyper_parallel.trainer.runtime.logging import create_logger
from hyper_parallel.trainer.runtime.memory import empty_cache
from hyper_parallel.trainer.runtime.device import (
    get_device_rng_state,
    set_device_rng_state,
)
from hyper_parallel.models.external_state import CheckpointRuntime, get_model_external_state
from hyper_parallel.trainer.runtime.distributed import all_reduce
from .base import Callback, TrainerState


if TYPE_CHECKING:
    from hyper_parallel.trainer.base import BaseTrainer


logger = create_logger(__name__)
_HF_CHECKPOINT_DIR = "hf_ckpt"
_HF_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def _as_list(value: Any) -> List[Any]:
    """Normalize an optional single-or-list component into a list."""
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _training_parts(trainer: Any) -> list:
    """Use the same ordered parts as Trainer.after_optimizer_step."""
    return getattr(trainer, "model_parts", None) or [getattr(trainer, "model", None)]


def _model_training_state(trainer: Any) -> Dict[str, Any]:
    """Keep the single-model checkpoint format and identify stateful pipeline parts by index."""
    parts = _training_parts(trainer)
    states = {str(i): part.training_state_dict() for i, part in enumerate(parts)
              if callable(getattr(part, "training_state_dict", None))}
    if not states:
        return {}
    return {"model_training": states["0"]} if len(parts) == 1 else {"model_training_parts": states}


def _restore_model_training_state(trainer: Any, extra: Dict[str, Any]) -> None:
    """Restore completed-step state only when all saved parts have matching owners."""
    if "model_training" not in extra and "model_training_parts" not in extra:
        return
    parts = _training_parts(trainer)
    states = extra.get("model_training_parts")
    if states is None:
        if len(parts) != 1:
            raise ValueError("Single-model training state cannot be applied to multiple model parts")
        states = {"0": extra["model_training"]}
    loaders = {str(i): part.load_training_state_dict for i, part in enumerate(parts)
               if callable(getattr(part, "load_training_state_dict", None))}
    if set(loaders) != set(states):
        raise ValueError("Checkpoint training state does not match the current model parts")
    for index, load in loaders.items():
        load(states[index])


def _state_leaf_keys(value: Any) -> frozenset[str]:
    """Use DCP's own traversal to list persisted dense optimizer leaves."""
    flat, _ = flatten_state_dict({"optimizer": value})
    return frozenset(key.removeprefix("optimizer.") for key in flat)


def _unwrap_single(values: List[Any]) -> Any:
    """Collapse a one-element list so single-component runs keep a flat state."""
    if len(values) == 1:
        return values[0]
    return values


def _cleanup_muon_checkpoint_state(optimizer: Any) -> None:
    """Release ordinary Muon replicas after checkpoint consumers finish."""
    if isinstance(optimizer, MixedPrecisionOptimizer):
        optimizer = optimizer.optimizer
    leaves = optimizer.chained_optimizers if isinstance(optimizer, ChainedOptimizer) else (optimizer,)
    for leaf in leaves:
        # Swap wrappers and subclasses own their checkpoint state lifecycle.
        if type(leaf) is Muon:  # pylint: disable=unidiomatic-typecheck
            leaf.cleanup_synced_state()


class CheckpointerCallback(Callback):
    """Decide when to checkpoint and what goes in it.

    This callback owns *policy* --- the save cadence, duplicate suppression, and
    the mapping between trainer objects and the persisted payload. Writing that
    payload to disk and reading it back belongs to the
    :class:`~hyper_parallel.components.checkpoint.CheckpointerBase` it delegates
    to, so the storage format can change without touching this file.

    The payload is the model and optimizer state dicts plus an ``extra_state``
    bundle holding what those cannot represent: ``global_step`` / ``epoch``, the
    LR scheduler, the dataloader position, and the CPU / device / Python RNG
    states.

    DCP saving, Hugging Face export, and restoring are independently controlled
    by ``save_ckpt``, ``save_hf_weights``, and ``restore_from``. This permits a
    restore-only run as well as exporting Hugging Face weights from an existing
    DCP checkpoint without writing another DCP checkpoint.

    Restore runs in :meth:`on_train_begin`, i.e. after the model, optimizer,
    scheduler and dataloader exist but before the first training step.
    """

    def __init__(self, trainer: "BaseTrainer") -> None:
        """Read the checkpoint configuration and build the checkpointer."""
        super().__init__(trainer)
        ckpt_cfg = trainer.config.checkpoint
        # ``save_ckpt`` gates the write path only --- this callback is also
        # registered for restore-only runs. Folding it into the cadence fields
        # makes "saving is off" structural (there is simply no cadence) instead
        # of a second enable check inside every save hook.
        self._save_ckpt = ckpt_cfg.save_ckpt
        self._checkpoint_dir = ckpt_cfg.checkpoint_dir
        self._save_steps = ckpt_cfg.save_steps if self._save_ckpt else 0
        self._save_epochs = ckpt_cfg.save_epochs if self._save_ckpt else 0
        save_time_interval_minutes = float(ckpt_cfg.save_time_interval_minutes)
        if not math.isfinite(save_time_interval_minutes):
            raise ValueError("checkpoint.save_time_interval_minutes must be finite")
        self._save_time_interval_seconds = (
            max(save_time_interval_minutes, 0.0) * 60.0
            if self._save_ckpt
            else 0.0
        )
        self._next_time_save: Optional[float] = None
        self._save_total_limit = ckpt_cfg.save_total_limit
        self._is_async = ckpt_cfg.is_async
        self._is_peft = ckpt_cfg.is_peft
        self._save_optimizer = ckpt_cfg.save_optimizer
        self._save_train_state = ckpt_cfg.save_train_state
        self._save_hf_weights = ckpt_cfg.save_hf_weights
        self._save_extra_state_per_rank = ckpt_cfg.save_extra_state_per_rank

        if self._save_hf_weights and self._is_peft:
            raise ValueError(
                "checkpoint.save_hf_weights does not yet support PEFT checkpoints"
            )

        self._restore_from = ckpt_cfg.restore_from
        self._restore_optimizer = ckpt_cfg.restore_optimizer
        self._restore_train_state = ckpt_cfg.restore_train_state
        self._restore_dataloader_state = ckpt_cfg.restore_dataloader_state

        external = get_model_external_state(getattr(trainer, "model", None))
        if external is not None:
            if self._is_async or self._is_peft:
                raise ValueError("Host external state requires synchronous non-PEFT checkpointing")
            if self._save_ckpt and (not self._save_optimizer or not self._save_train_state):
                raise ValueError("Host checkpoint requires optimizer and train-state saving")
            if self._restore_optimizer != self._restore_train_state:
                raise ValueError("Host restore requires optimizer and train state together")
            if trainer.mesh.pp_size > 1 and not self._save_extra_state_per_rank:
                raise ValueError("Host PP checkpoint requires per-rank extra state")

        self._last_saved_step: int = -1
        self._last_hf_saved_step: int = -1
        self._initial_checkpoint_processed = False
        self._pending_optimizer_restore: Optional[str] = None
        self._pending_optimizer_load_plan: Any = None
        self._pending_scheduler_state: Any = None
        self.checkpointer = build_checkpointer(
            extra_state_per_rank=self._save_extra_state_per_rank,
        )
        self._hf_checkpoint_manager = (
            CheckpointManager(trainer.model, getattr(trainer, "graph_compiler", None))
            if self._save_hf_weights
            else None
        )

    # ------------------------------------------------------------------
    # Hook dispatchers
    # ------------------------------------------------------------------

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Log the checkpoint configuration and restore any requested state.

        Args:
            state: Trainer or external model state.
        """
        timers = get_timers()
        logger.info(
            "Checkpoint configuration: "
            "checkpoint_dir=%s, save_ckpt=%s, save_hf_weights=%s, "
            "save_steps=%s, save_epochs=%s, save_time_interval_minutes=%s, "
            "save_total_limit=%s, "
            "is_async=%s, is_peft=%s, "
            "save_extra_state_per_rank=%s, restore_from=%s",
            self._checkpoint_dir,
            self._save_ckpt,
            self._save_hf_weights,
            self._save_steps,
            self._save_epochs,
            self._save_time_interval_seconds / 60.0,
            self._save_total_limit,
            self._is_async,
            self._is_peft,
            self._save_extra_state_per_rank,
            self._restore_from,
        )
        if self._save_time_interval_seconds > 0:
            self._next_time_save = time.monotonic() + self._save_time_interval_seconds
        if self._initial_checkpoint_processed:
            return
        if not is_recovery_reboot():
            timers("checkpoint_restore").start()
            self._load_checkpoint()
            timers("checkpoint_restore").stop()
        if self._restore_optimizer and not self._uses_graph_parameter_views():
            compiler = getattr(self.trainer, "graph_compiler", None)
            if compiler is not None and not compiler.is_compiled:
                optimizers = _as_list(self.trainer.optimizer)
                compiler.add_post_compile_hook(
                    lambda: compiler.reshard_optimizer_state(optimizers)
                )
        self._initial_checkpoint_processed = True

    def on_step_end(  # pylint: disable=arguments-differ
        self, state: TrainerState, **kwargs: Any
    ) -> None:
        """Save on either the configured step or elapsed-time cadence."""
        self.checkpointer.raise_for_failed_async_save()
        step_due = self._save_steps > 0 and state.global_step % self._save_steps == 0
        time_due = self._time_checkpoint_due()
        if not step_due and not time_due:
            return

        if state.global_step != self._last_saved_step:
            self._save_checkpoint(state)
        if time_due:
            self._advance_time_deadline()

    def on_epoch_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Save on the configured epoch cadence.

        Args:
            state: Trainer or external model state.
        """
        if self._save_epochs > 0 and (state.epoch + 1) % self._save_epochs == 0:
            if state.global_step != self._last_saved_step:
                self._save_checkpoint(state)
            else:
                logger.info(
                    "Skipping duplicate checkpoint save at epoch_end "
                    "(global_step %s already saved at step_end).",
                    state.global_step,
                )

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Persist the final step, then drain any in-flight async save.

        Always saved when saving is on and the step is not already on disk:
        losing the last stretch of training to a cadence that happened not to
        land on the final step is never what anyone wants.

        Args:
            state: Trainer or external model state.
        """
        if (
            self._save_ckpt
            and state.global_step > 0
            and state.global_step != self._last_saved_step
        ):
            # The process is about to exit, so the last checkpoint is written
            # synchronously regardless of ``is_async``.
            self._save_checkpoint(state, force_sync=True)
        self.wait_for_pending_save()
        if (
            self._save_hf_weights
            and state.global_step > 0
            and state.global_step != self._last_hf_saved_step
        ):
            save_dir = os.path.join(
                self._checkpoint_dir, f"{STEP_PREFIX}{state.global_step}"
            )
            timers = get_timers()
            timers("checkpoint_save").start()
            self._save_hf_checkpoint(save_dir, state.global_step)
            self._rotate_checkpoints()
            timers("checkpoint_save").stop()

    def cleanup_state(self) -> None:
        """Reset save bookkeeping and abort local persistence before device restart."""
        self._last_saved_step = -1
        self._pending_optimizer_restore = None
        self._pending_optimizer_load_plan = None
        self._pending_scheduler_state = None
        self.checkpointer.abort_async_save()

    def wait_for_pending_save(self) -> None:
        """Block until the checkpointer's in-flight async save is persisted."""
        self.checkpointer.maybe_wait_for_async_save()
        self._rotate_checkpoints()

    # ------------------------------------------------------------------
    # Payload assembly
    # ------------------------------------------------------------------

    def _model_state_dict(self) -> Dict[str, Any]:
        """Return the model state to persist, trainable-only under PEFT."""
        model = self.trainer.model
        state_dict = model.state_dict()
        if getattr(self.trainer, "graph_compiler", None) is not None:
            # Graph tracing dependencies are optional for eager checkpointing.
            from hyper_parallel.compile.checkpoint_metadata import (  # pylint: disable=C0415
                annotate_model_state_dict,
            )
            annotate_model_state_dict(self.trainer, state_dict)
        external = get_model_external_state(model)
        if external is not None:
            missing = set(external.parameters) - set(state_dict)
            if missing:
                raise RuntimeError(f"External model FQNs missing from state_dict: {sorted(missing)}")
            state_dict = {key: value for key, value in state_dict.items()
                          if key not in external.parameters}
        if not self._is_peft:
            return state_dict

        trainable = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        return {name: value for name, value in state_dict.items() if name in trainable}

    def _optimizer_state_dict(self, optimizers: List[Any]) -> Any:
        """Collect optimizer state, attaching graph metadata only in graph mode."""
        state_dict = _unwrap_single([optimizer.state_dict() for optimizer in optimizers])
        if getattr(self.trainer, "graph_compiler", None) is None:
            return state_dict
        # Graph tracing dependencies are optional for eager checkpointing.
        from hyper_parallel.compile.checkpoint_metadata import (  # pylint: disable=C0415
            annotate_optimizer_state_dict,
        )
        return annotate_optimizer_state_dict(self.trainer, state_dict)

    def _collect_extra_state(self, state: TrainerState) -> Dict[str, Any]:
        """Build the extra_state bundle (progress / scheduler / dataloader / RNG)."""
        # Prefer the iterator snapshot: with background prefetching the loader has
        # already advanced past the batch the training step actually consumed.
        dataloader_state: Dict[str, Any] = {}
        data_iterator = getattr(self.trainer, "data_iterator", None)
        if data_iterator is not None and hasattr(data_iterator, "state_dict"):
            dataloader_state = data_iterator.state_dict()
        elif self.trainer.train_dataloader is not None and hasattr(
            self.trainer.train_dataloader, "state_dict"
        ):
            dataloader_state = self.trainer.train_dataloader.state_dict()

        schedulers = _as_list(self.trainer.lr_scheduler)
        lr_scheduler_sd = _unwrap_single([sch.state_dict() for sch in schedulers])

        extra = {
            "global_step": state.global_step,
            "epoch": state.epoch,
            "lr_scheduler": lr_scheduler_sd,
            "train_dataloader": dataloader_state,
            "rng_state": {
                "torch_cpu": torch.get_rng_state(),
                "torch_device": get_device_rng_state(),
                "python": random.getstate(),
            },
        }
        reader_layout = self._online_reader_layout()
        if reader_layout is not None and self._save_extra_state_per_rank:
            extra["online_reader_layout"] = reader_layout
        extra.update(_model_training_state(self.trainer))
        meter = getattr(self.trainer, "environ_meter_callback", None)
        if meter is not None:
            extra["environ_meter"] = meter.state_dict()
        monitor = getattr(self.trainer, "monitor", None)
        if monitor is not None:
            extra["monitor"] = {"session": monitor.state_dict()}
        return extra

    def _resume_position(self) -> Tuple[int, int]:
        """Return the ``(epoch, step)`` position the training loop resumes from.

        Read off the same two values the loops use rather than re-derived from
        ``global_step``: they re-enter ``state.epoch`` and skip the optimizer steps
        its predecessors consumed, and ``state.epoch`` is restored from the
        checkpoint. Dividing ``global_step`` instead would be a second answer that
        can disagree with the loop, and it would have to divide by
        ``train_steps`` --- the optimizer steps one epoch holds --- not by the
        dataloader's length, which counts micro-batches.

        Returns:
            The epoch training resumes in, and its offset within that epoch.
        """
        state = self.trainer.state
        return state.epoch, state.global_step - state.epoch * self.trainer.train_steps

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _time_checkpoint_due(self) -> bool:
        """Return one rank-consistent decision for the elapsed-time cadence."""
        if self._next_time_save is None:
            return False

        local_due = int(time.monotonic() >= self._next_time_save)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return bool(all_reduce(local_due, op="max"))
        return bool(local_due)

    def _advance_time_deadline(self) -> None:
        """Move the time deadline forward without accumulating save latency."""
        if self._next_time_save is None:
            return
        now = time.monotonic()
        elapsed = max(now - self._next_time_save, 0.0)
        elapsed_intervals = int(elapsed // self._save_time_interval_seconds)
        self._next_time_save += (elapsed_intervals + 1) * self._save_time_interval_seconds

    def _save_checkpoint(self, state: TrainerState, force_sync: bool = False) -> None:
        """Time the complete host save call, including HF export when configured.

        Async DCP without HF export returns after submission; its background
        persistence is outside this interval.
        """
        if self._pending_optimizer_restore is not None:
            raise RuntimeError("Cannot save before deferred graph optimizer restore completes")
        timers = get_timers()
        timers("checkpoint_save").start()
        if (
                self._save_total_limit is not None
                and self._save_total_limit > 0
                and self._is_async
                and self._last_saved_step >= 0
        ):
            # Complete and rotate the preceding async checkpoint before
            # starting a new one. This temporarily allows limit + 1
            # directories instead of deleting the last known-good checkpoint
            # while its replacement is still being written.
            self.wait_for_pending_save()

        save_dir = os.path.join(self._checkpoint_dir, f"{STEP_PREFIX}{state.global_step}")
        save_async = self._is_async and not force_sync

        logger.info(
            "Saving checkpoint: global_step=%s, epoch=%s, dir=%s, is_async=%s, "
            "extra_state_per_rank=%s, optimizer=%s, train_state=%s",
            state.global_step,
            state.epoch,
            save_dir,
            save_async,
            self._save_extra_state_per_rank,
            self._save_optimizer,
            self._save_train_state,
        )

        checkpoint_state: Dict[str, Any] = {"model": self._model_state_dict()}
        optimizers = _as_list(self.trainer.optimizer) if self._save_optimizer else []
        if self._save_optimizer:
            checkpoint_state["optimizer"] = self._optimizer_state_dict(optimizers)
        if self._save_train_state:
            checkpoint_state["extra_state"] = self._collect_extra_state(state)

        external = get_model_external_state(self.trainer.model)
        if external is not None:
            persisted_keys = (_state_leaf_keys(checkpoint_state["optimizer"])
                              if "optimizer" in checkpoint_state else frozenset())
            external.before_checkpoint_save(CheckpointRuntime(
                step_dir=save_dir, global_step=state.global_step,
                mesh_context=self.trainer.mesh,
                include_optimizer=self._save_optimizer,
                include_train_state=self._save_train_state,
                persisted_optimizer_keys=persisted_keys,
            ))

        model_integration = getattr(self.trainer, "model_integration", None)
        if model_integration is not None:
            model_integration.capture_checkpoint_payload(
                "before_save",
                save_dir,
                checkpoint_state,
            )

        self.checkpointer.save(
            save_dir,
            checkpoint_state,
            global_step=state.global_step,
            save_async=save_async,
        )

        # Bookkeeping reflects the dispatched step immediately, including in async
        # mode: otherwise on_epoch_end would queue the same step again while the
        # first save is still in flight.
        self._last_saved_step = state.global_step
        # save() has finished snapshotting even when disk persistence is async.
        del checkpoint_state
        cleanup_targets = (
            [external.optimizer_for_dcp()] if external is not None and optimizers else optimizers
        )
        for optimizer in cleanup_targets:
            _cleanup_muon_checkpoint_state(optimizer)
        if self._save_hf_weights:
            # The full-weight gather is memory-intensive, so never overlap it
            # with an asynchronous DCP persistence job.
            self.checkpointer.maybe_wait_for_async_save()
            self._save_hf_checkpoint(save_dir, state.global_step)
            self._rotate_checkpoints()
        elif not save_async:
            self._rotate_checkpoints()
        timers("checkpoint_save").stop()

    def _save_hf_checkpoint(self, save_dir: str, global_step: int) -> None:
        """Collect and export one Transformers-compatible model checkpoint."""
        if self._hf_checkpoint_manager is None:
            raise RuntimeError("Hugging Face checkpoint manager is not initialized")

        hf_dir = os.path.join(save_dir, _HF_CHECKPOINT_DIR)
        logger.info(
            "Saving Hugging Face weights: global_step=%s, dir=%s",
            global_step,
            hf_dir,
        )

        write_assets = self._hf_checkpoint_manager.save_pretrained(hf_dir)
        if write_assets:
            self._save_hf_assets(hf_dir)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        self._last_hf_saved_step = global_step
        if write_assets:
            logger.info(
                "Hugging Face checkpoint saved successfully: global_step=%s, dir=%s",
                global_step,
                hf_dir,
            )

    @staticmethod
    def _checkpoint_step(name: str) -> Optional[int]:
        """Parse an exact ``global_step_<integer>`` directory name."""
        if not name.startswith(STEP_PREFIX):
            return None
        suffix = name[len(STEP_PREFIX):]
        if not suffix or not suffix.isascii() or not suffix.isdigit():
            return None
        if len(suffix) > 1 and suffix.startswith("0"):
            return None
        return int(suffix)

    @staticmethod
    def _is_complete_checkpoint(path: str) -> bool:
        """Return whether a managed step directory contains a complete payload."""
        try:
            with os.scandir(path) as entries:
                if any(
                        entry.is_file(follow_symlinks=False)
                        and (
                            entry.name == ".metadata"
                            or (
                                entry.name[:-len(".metadata")].isascii()
                                and entry.name[:-len(".metadata")].isdigit()
                                and entry.name.endswith(".metadata")
                            )
                        )
                        for entry in entries
                ):
                    return True
        except OSError:
            return False

        hf_dir = os.path.join(path, _HF_CHECKPOINT_DIR)
        if os.path.islink(hf_dir) or not os.path.isdir(hf_dir):
            return False
        return any(os.path.isfile(os.path.join(hf_dir, name)) for name in _HF_WEIGHT_FILES)

    def _list_managed_checkpoints(self) -> List[tuple[int, str]]:
        """List completed, non-symlink checkpoint directories from oldest to newest."""
        checkpoint_root = os.path.realpath(self._checkpoint_dir)
        try:
            entries = os.scandir(checkpoint_root)
        except OSError:
            return []

        checkpoints = []
        with entries:
            for entry in entries:
                step = self._checkpoint_step(entry.name)
                if step is None or entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    continue
                resolved_path = os.path.realpath(entry.path)
                if os.path.dirname(resolved_path) != checkpoint_root:
                    logger.warning("Skipping checkpoint outside configured root: %s", entry.path)
                    continue
                if self._is_complete_checkpoint(resolved_path):
                    checkpoints.append((step, resolved_path))

        checkpoints.sort(key=lambda item: item[0])
        return checkpoints

    def _rotate_checkpoints(self) -> None:
        """Delete oldest completed checkpoints while preserving active saves."""
        limit = self._save_total_limit
        if limit is None or limit <= 0:
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        checkpoints = self._list_managed_checkpoints()
        delete_count = len(checkpoints) - limit
        if delete_count <= 0:
            return

        protected_steps = {
            step
            for step in (self._last_saved_step, self._last_hf_saved_step)
            if step >= 0
        }
        deletable = [item for item in checkpoints if item[0] not in protected_steps]
        if len(deletable) < delete_count:
            logger.warning(
                "Checkpoint limit %s cannot be met without deleting an active checkpoint; "
                "keeping %s completed checkpoints.",
                limit,
                len(checkpoints) - len(deletable),
            )
            delete_count = len(deletable)

        for step, checkpoint_path in deletable[:delete_count]:
            # Revalidate immediately before deletion so a replaced path or
            # symlink can never redirect rotation outside checkpoint_dir.
            checkpoint_root = os.path.realpath(self._checkpoint_dir)
            if (
                    os.path.islink(checkpoint_path)
                    or not os.path.isdir(checkpoint_path)
                    or os.path.dirname(os.path.realpath(checkpoint_path)) != checkpoint_root
                    or self._checkpoint_step(os.path.basename(checkpoint_path)) != step
            ):
                logger.warning("Skipping unsafe checkpoint deletion target: %s", checkpoint_path)
                continue
            try:
                shutil.rmtree(checkpoint_path)
            except OSError as exc:
                logger.warning("Failed to delete old checkpoint %s: %s", checkpoint_path, exc)
                continue
            logger.info(
                "Deleted old checkpoint due to save_total_limit=%s: %s",
                limit,
                checkpoint_path,
            )

    def _save_hf_assets(self, hf_dir: str) -> None:
        """Write the tokenizer or processor assets next to exported weights."""
        processor = getattr(self.trainer, "processor", None)
        if processor is not None:
            processor.save_pretrained(hf_dir)
            return

        chat_template = getattr(self.trainer, "chat_template", None)
        if chat_template is not None:
            chat_template.save_pretrained(hf_dir)
            return

        tokenizer = getattr(self.trainer, "tokenizer", None)
        if tokenizer is not None:
            save_tokenizer = getattr(tokenizer, "save_pretrained", None)
            if callable(save_tokenizer):
                save_tokenizer(hf_dir)
            else:
                logger.warning(
                    "Tokenizer %s has no exportable assets; HF weights were saved without tokenizer files.",
                    type(tokenizer).__name__,
                )

    # ------------------------------------------------------------------
    # Load / restore
    # ------------------------------------------------------------------

    def _resolve_restore_path(self) -> Optional[str]:
        """Resolve ``restore_from`` (including ``LATEST``) to a directory."""
        if self._restore_from is None:
            logger.info("No checkpoint to restore (restore_from is None).")
            return None

        restore_path = self._restore_from
        if restore_path.upper() == "LATEST":
            logger.info(
                "restore_from='LATEST', searching for the latest checkpoint in %s",
                self._checkpoint_dir,
            )
            resolved = self.checkpointer.find_latest_checkpoint(self._checkpoint_dir)
            if resolved is None:
                logger.warning(
                    "restore_from='LATEST' but no checkpoint found in %s; "
                    "starting from scratch.",
                    self._checkpoint_dir,
                )
                return None
            logger.info("Resolved LATEST checkpoint: %s", resolved)
            return resolved

        if not os.path.isdir(restore_path):
            raise FileNotFoundError(f"Checkpoint directory not found: {restore_path}")
        resolved = self.checkpointer.find_latest_checkpoint(restore_path)
        if resolved is None:
            raise FileNotFoundError(f"No complete checkpoint found in: {restore_path}")
        return resolved

    def _build_restore_skeleton(self, restore_path: str, external: Any,
                                *, defer_optimizer: bool = False) -> tuple[Dict[str, Any], List[Any]]:
        """Initialize lazy dense moments and create the DCP load skeleton."""
        optimizers = _as_list(self.trainer.optimizer) if self._restore_optimizer and not defer_optimizer else []
        for optimizer in optimizers:
            target = external.optimizer_for_dcp() if external is not None else optimizer
            if not initialize_optimizer_state(target):
                logger.warning(
                    "Could not materialize optimizer state before loading; "
                    "optimizer moments may not be restored from %s.",
                    restore_path,
                )

        checkpoint_state: Dict[str, Any] = {"model": self._model_state_dict()}
        if optimizers:
            checkpoint_state["optimizer"] = self._optimizer_state_dict(optimizers)
            if any(is_fsdp_local_tensor_extension(getattr(param, "_local_tensor", param))
                   for param in self.trainer.model.parameters()):
                for state in _as_list(checkpoint_state["optimizer"]):
                    if MIXED_PRECISION_OPTIMIZER_STATE_KEY in state:
                        # Model loading writes into main weights; loaded masters must not alias them.
                        state[MIXED_PRECISION_OPTIMIZER_STATE_KEY] = build_staged_state_dict(
                            state[MIXED_PRECISION_OPTIMIZER_STATE_KEY],
                        )
        return checkpoint_state, optimizers

    def _uses_graph_parameter_views(self) -> bool:
        """Distinguish graph-bound optimizers from pre-compile dense-state restore."""
        if getattr(self.trainer, "graph_compiler", None) is None:
            return False
        for optimizer in _as_list(self.trainer.optimizer):
            if isinstance(optimizer, MixedPrecisionOptimizer):
                optimizer = optimizer.optimizer
            if isinstance(optimizer, ChainedOptimizer) and optimizer.parameter_views is not None:
                return True
        return False

    def _restore_bound_graph_optimizer(self) -> None:
        """Apply deferred optimizer restore using the checkpointer's loading policy."""
        restore_path = self._pending_optimizer_restore
        if restore_path is None:
            return
        compiler = self.trainer.graph_compiler
        optimizers = _as_list(self.trainer.optimizer)
        for optimizer in optimizers:
            optimizer.bind_parameter_layouts(compiler.optimizer_parameter_layouts)
            if not initialize_optimizer_state(optimizer):
                raise RuntimeError("Could not initialize bound graph optimizer state for checkpoint restore")
        payload = {"optimizer": self._optimizer_state_dict(optimizers)}
        self.checkpointer.load(restore_path, payload, strict_model=False)
        load_plan = self._pending_optimizer_load_plan
        self._validate_optimizer_payload(payload, load_plan)
        persisted_keys = load_plan.persisted_optimizer_keys if load_plan is not None else None
        self._load_optimizer_payload(payload, optimizers, persisted_keys)
        # Loading parameter groups can overwrite the LR restored before compilation.
        # Reapply only scheduler state; the current batch has already consumed data/RNG.
        self._apply_scheduler_state(self._pending_scheduler_state)
        for optimizer in optimizers:
            _cleanup_muon_checkpoint_state(optimizer)
        self._pending_optimizer_restore = None
        self._pending_optimizer_load_plan = None
        self._pending_scheduler_state = None
        logger.info(
            "Deferred optimizer restore hook finished: path=%s, global_step=%s, configured restore_optimizer=%s",
            restore_path, self.trainer.state.global_step, self._restore_optimizer,
        )

    def _load_optimizer_payload(self, checkpoint_state: Dict[str, Any], optimizers: List[Any],
                                persisted_keys: Optional[frozenset[str]]) -> None:
        """Restore dense optimizer leaves or reload dense main parameters."""
        optimizer_sds = _as_list(checkpoint_state.get("optimizer"))
        for optimizer, optimizer_sd in zip(optimizers, optimizer_sds):
            optimizer.load_state_dict(optimizer_sd)
            drop_primed = getattr(optimizer, "drop_unpersisted_dense_state", None)
            if drop_primed is not None and persisted_keys is not None:
                drop_primed(persisted_keys)
        if not optimizers:
            for optimizer in _as_list(self.trainer.optimizer):
                if isinstance(optimizer, MixedPrecisionOptimizer):
                    optimizer.reload_model_params()

    def _validate_optimizer_payload(self, checkpoint_state: Dict[str, Any], load_plan: Any) -> None:
        """Reject a dense restore skeleton that drops externally recorded optimizer keys."""
        if load_plan is None or not self._restore_optimizer:
            return
        available = _state_leaf_keys(checkpoint_state.get("optimizer", {}))
        if getattr(load_plan, "optimizer_keys_are_global", False):
            available = frozenset().union(*all_gather_object(available, self.trainer.world_size, use_collectives=True))
        missing_optimizer_keys = load_plan.persisted_optimizer_keys - available
        if missing_optimizer_keys:
            raise RuntimeError(f"Dense optimizer skeleton lost persisted keys: {sorted(missing_optimizer_keys)}")

    def _restore_model_payload(self, model_state: Dict[str, Any], external: Any) -> None:
        """Restore precisely the supported model subset and inspect omitted keys."""
        if external is not None:
            full_model_keys = set(self.trainer.model.state_dict())
            dense_model_keys = set(model_state)
            if full_model_keys - dense_model_keys != set(external.parameters):
                raise RuntimeError("Dense checkpoint model keys differ from exact external exclusions")
        allowed_missing = None
        if self._is_peft:
            expected = set(self._model_state_dict())
            actual = set(model_state)
            if actual != expected:
                raise RuntimeError(
                    f"PEFT restore payload differs from trainable keys: "
                    f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
                )
            allowed_missing = set(self.trainer.model.state_dict()) - expected
        load_result = self.trainer.model.load_state_dict(
            model_state, strict=not self._is_peft and external is None
        )
        if allowed_missing is not None and load_result is not None and (
                set(load_result.missing_keys) != allowed_missing or load_result.unexpected_keys):
            raise RuntimeError("PEFT restore omitted keys beyond the frozen state and saved parameter aliases")
        if external is not None and load_result is not None and (
                set(load_result.missing_keys) != set(external.parameters)
                or load_result.unexpected_keys):
            raise RuntimeError("Dense checkpoint model keys differ from exact external exclusions")

    def _apply_restored_payload(self, checkpoint_state: Dict[str, Any], optimizers: List[Any],
                                external: Any, runtime: Any, restore_path: str,
                                load_plan: Any) -> None:
        """Install the loaded dense and external model, optimizer, and train state."""
        self._restore_model_payload(checkpoint_state["model"], external)
        validate_model_init_dtype(
            self.trainer.model,
            self.trainer.config.model_init_dtype,
        )
        persisted_keys = load_plan.persisted_optimizer_keys if load_plan is not None else None
        self._load_optimizer_payload(checkpoint_state, optimizers, persisted_keys)
        refresh_quantized_parameters(self.trainer.model)

        if self._restore_train_state:
            self._apply_extra_state(checkpoint_state["extra_state"])
        else:
            logger.info(
                "restore_train_state=False: loaded weights only from %s "
                "(step, scheduler, dataloader and RNG start fresh).",
                restore_path,
            )

        if external is not None:
            external.after_checkpoint_load(runtime, load_plan)
            if not self._restore_optimizer:
                dense = external.optimizer_for_dcp()
                if isinstance(dense, MixedPrecisionOptimizer):
                    dense.reload_model_params()
                external.after_weights_only_load()

    def _validate_peft_checkpoint(self, restore_path: str, model_state: Dict[str, Any]) -> None:
        """Require complete trainable keys, permitting known extras only for weights-only loads."""
        expected_keys = set(model_state)
        allowed_extra_keys = None
        if not self._restore_optimizer and not self._restore_train_state:
            # Weights-only initialization may reuse a full checkpoint while retaining the frozen base.
            allowed_extra_keys = set(self.trainer.model.state_dict()) - expected_keys
        self.checkpointer.validate_model_keys(restore_path, expected_keys, allowed_extra_keys=allowed_extra_keys)

    def _build_extra_state_skeleton(self) -> Optional[Dict[str, Any]]:
        """Prepare training-state load targets, including the dataloader cursor template."""
        # The skeleton gives an embedded extra_state bundle keys to be read into;
        # the checkpointer decides whether it is actually needed for this layout.
        extra_state_skeleton = (
            self._collect_extra_state(self.trainer.state)
            if self._restore_train_state
            else None
        )
        if extra_state_skeleton is not None and self._restore_dataloader_state:
            loader_template = getattr(self.trainer.train_dataloader, "state_dict_for_load", None)
            if callable(loader_template):
                extra_state_skeleton["train_dataloader"] = loader_template()
        return extra_state_skeleton

    def _load_checkpoint(self) -> None:
        """Restore a checkpoint into the trainer's live objects."""
        restore_path = self._resolve_restore_path()
        if restore_path is None:
            return

        logger.info(
            "Loading checkpoint from %s: configured restore_optimizer=%s",
            restore_path, self._restore_optimizer,
        )
        external = get_model_external_state(self.trainer.model)
        runtime = None
        load_plan = None
        if external is not None:
            runtime = CheckpointRuntime(
                step_dir=restore_path, global_step=None,
                mesh_context=self.trainer.mesh,
                include_optimizer=self._restore_optimizer,
                include_train_state=self._restore_train_state,
            )
            load_plan = external.before_checkpoint_load(runtime)

        defer_optimizer = self._restore_optimizer and self._uses_graph_parameter_views()
        checkpoint_state, optimizers = self._build_restore_skeleton(
            restore_path, external, defer_optimizer=defer_optimizer,
        )

        extra_state_skeleton = self._build_extra_state_skeleton()

        if self._is_peft:
            self._validate_peft_checkpoint(restore_path, checkpoint_state["model"])
        self.checkpointer.load(
            restore_path,
            checkpoint_state,
            # The PEFT skeleton already excludes frozen weights. Every requested model key is required.
            strict_model=True,
            extra_state_skeleton=extra_state_skeleton,
        )
        self._restore_rank_data_state(restore_path, checkpoint_state)
        if not defer_optimizer:
            self._validate_optimizer_payload(checkpoint_state, load_plan)
        model_integration = getattr(self.trainer, "model_integration", None)
        if model_integration is not None:
            model_integration.capture_checkpoint_payload(
                "after_load",
                restore_path,
                checkpoint_state,
            )

        self._apply_restored_payload(
            checkpoint_state, optimizers, external, runtime, restore_path,
            load_plan,
        )

        if defer_optimizer:
            self._pending_optimizer_restore = restore_path
            self._pending_optimizer_load_plan = load_plan
            if self._restore_train_state:
                self._pending_scheduler_state = deepcopy(checkpoint_state["extra_state"].get("lr_scheduler"))
            self.trainer.graph_compiler.add_post_compile_hook(self._restore_bound_graph_optimizer)

        del checkpoint_state
        cleanup_targets = (
            [external.optimizer_for_dcp()] if external is not None and optimizers else optimizers
        )
        for optimizer in cleanup_targets:
            _cleanup_muon_checkpoint_state(optimizer)
        empty_cache()
        # Computed here because this log is the only consumer: the training loops
        # derive their own starting position from ``state`` instead, so carrying it
        # on the trainer would be state nobody reads.
        start_epoch, start_step = self._resume_position()
        message = ("Model and training state loaded; optimizer restore pending graph compilation"
                   if self._pending_optimizer_restore else "Checkpoint loaded successfully")
        message += ": path=%s, global_step=%s, start_epoch=%s, start_step=%s"
        logger.info(
            message,
            restore_path,
            self.trainer.state.global_step,
            start_epoch,
            start_step,
        )

    def _online_reader_layout(self) -> Optional[Dict[str, Any]]:
        """Describe the mesh that assigned physical ranks to Online readers."""
        context = getattr(self.trainer, "dataloader_context", None)
        if context is None or not hasattr(self.trainer.train_dataloader, "needs_rank_states"):
            return None
        mesh = self.trainer.mesh
        return {"pp": mesh.pp_size, "dp": mesh.dp_size, "cp": mesh.cp_size, "tp": mesh.tp_size,
                "ep": mesh.ep_size, "tp_source": context.tp_source_rank}

    def _restore_rank_data_state(self, restore_path: str, checkpoint_state: Dict[str, Any]) -> None:
        """Resolve logical loader ownership independently of current model-parallel ranks."""
        if not self._restore_train_state:
            return
        extra = checkpoint_state["extra_state"]
        saved = extra.get("online_reader_layout")
        current = self._online_reader_layout()
        if saved is not None and saved != current:
            extra.pop("rng_state", None)
        needs_rank_states = getattr(self.trainer.train_dataloader, "needs_rank_states", None)
        if not self._restore_dataloader_state or needs_rank_states is None:
            return
        readers_changed = saved is not None and current is not None and any(
            saved[key] != current[key] for key in ("dp", "cp", "tp", "pp", "tp_source")
        )
        data_state = extra.get("train_dataloader")
        # Older rank files have no mesh tag. An idle TP replica can become a reader at the same DP coordinate.
        idle_reader = (saved is None and current is not None and extra["global_step"] > 0
                       and online_state(data_state or {}).get("batches_yielded") == 0
                       and self.trainer.dataloader_context.build_on_rank())
        if readers_changed or idle_reader or needs_rank_states(data_state) is True:
            load_states = self.checkpointer.load_rank_dataloader_states
            if saved is None:
                states = load_states(restore_path, extra["global_step"])
            else:
                # In [PP, DP, CP, TP] order, use one producing TP coordinate on stage/CP zero.
                stride = saved["cp"] * saved["tp"]
                readers = range(saved["tp_source"] or 0, saved["dp"] * stride, stride)
                states = load_states(restore_path, extra["global_step"], readers)
            extra["train_dataloader"] = {"rank_states": states}

    def _apply_extra_state(self, extra: Dict[str, Any]) -> None:
        """Restore progress, scheduler, dataloader position and RNG state."""
        trainer = self.trainer
        _restore_model_training_state(trainer, extra)
        self._restore_dataloader(extra.get("train_dataloader"))
        monitor_state = extra.get("monitor", {})
        monitor = getattr(trainer, "monitor", None)
        if monitor is not None and "session" in monitor_state:
            monitor.load_state_dict(monitor_state["session"])
        trainer.state.global_step = extra["global_step"]
        if monitor is not None:
            monitor.step = trainer.state.global_step
        persisted_epoch = extra.get("epoch", 0)
        trainer.state.epoch = persisted_epoch

        # The restored step is already on disk. Without this, resuming a run that
        # had nothing left to do would have ``on_train_end`` rewrite the very
        # checkpoint it just loaded.
        self._last_saved_step = trainer.state.global_step

        self._apply_scheduler_state(extra.get("lr_scheduler"))

        meter = getattr(trainer, "environ_meter_callback", None)
        if meter is not None:
            meter_state = extra.get("environ_meter", monitor_state.get("meter"))
            if meter_state is None:
                logger.warning("Checkpoint has no cumulative data metrics; consumed samples/tokens restart at zero.")
            else:
                meter.load_state_dict(meter_state)

        rng_state = extra.get("rng_state") or {}
        torch_cpu_rng = rng_state.get("torch_cpu")
        if torch_cpu_rng is not None:
            torch.set_rng_state(torch_cpu_rng)
        set_device_rng_state(rng_state.get("torch_device"))
        python_rng = rng_state.get("python")
        if python_rng is not None:
            random.setstate(python_rng)

    def _restore_dataloader(self, dataloader_state: Any) -> None:
        """Require a usable saved cursor on ranks that own a training loader.

        Args:
            dataloader_state: Persisted loader state, or None when absent.
        """
        if not self._restore_dataloader_state:
            logger.info("restore_dataloader_state=False: retaining the configured dataloader start.")
            return
        loader = self.trainer.train_dataloader
        if loader is None:
            return
        if not isinstance(dataloader_state, Mapping) or not dataloader_state:
            raise ValueError("restore_dataloader_state=True but checkpoint has no usable train_dataloader state")
        load = getattr(loader, "load_state_dict", None)
        if not callable(load):
            raise ValueError(f"restore_dataloader_state=True but {type(loader).__name__} cannot restore data state")
        load(dataloader_state)
    def _apply_scheduler_state(self, lr_scheduler_sd: Any) -> None:
        """Restore scheduler counters and group learning rates without advancing them."""
        schedulers = _as_list(self.trainer.lr_scheduler)
        if lr_scheduler_sd and schedulers:
            scheduler_sds = _as_list(lr_scheduler_sd)
            if len(scheduler_sds) != len(schedulers):
                logger.warning(
                    "Checkpoint carries %s LR scheduler state dict(s) but this "
                    "run has %s scheduler(s); only the first %s pair(s) are "
                    "restored and any extra scheduler(s) keep their freshly "
                    "initialized state.",
                    len(scheduler_sds),
                    len(schedulers),
                    min(len(scheduler_sds), len(schedulers)),
                )
            for scheduler, scheduler_sd in zip(schedulers, scheduler_sds):
                scheduler.load_state_dict(scheduler_sd)
