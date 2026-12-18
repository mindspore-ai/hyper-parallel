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
"""Activation offload with graph-aware concurrent trace replay."""

from __future__ import annotations

import contextvars
import logging
from types import TracebackType

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode_stack

from hyper_parallel.auto_parallel.hyper_offload.api.config import OffloadConfig
from hyper_parallel.auto_parallel.hyper_offload.api.scope import (
    dispatch_framework_op,
    dispatch_framework_read,
    has_managed_inputs,
    inside_fsdp_runtime,
)
from hyper_parallel.auto_parallel.hyper_offload.execution.graph_lanes import GraphLanes
from hyper_parallel.auto_parallel.hyper_offload.execution.replay.graph import GraphReplayExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.saved_tensors import (
    SavedNative, SavedTensorRecorder, SavedTensorReplay,
)
from hyper_parallel.auto_parallel.hyper_offload.execution.replay import ReplayExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.warmup import WarmupExecutor
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyAction, ResidencySchedule, copy_actions
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import ActivationTrace
from hyper_parallel.auto_parallel.hyper_offload.planning.peak import PeakResidencyPlanner
from hyper_parallel.auto_parallel.hyper_offload.runtime.residency import ResidencyManager

from hyper_parallel.components.csa_layout import _device_lengths
from hyper_parallel.components.ops.impl.dsa._lightning_indexer import (
    _bsnd_indexer_metadata, _tnd_indexer_metadata,
)
from hyper_parallel.components.ops.impl.dsa._sparse_flash_mla import (
    _attention_metadata, _tnd_attention_metadata,
)
from hyper_parallel.components.ops.impl.dsa._sparse_lightning_indexer_kl_loss_grad import (
    _kl_metadata, _tnd_kl_metadata,
)

logger = logging.getLogger(__name__)

# Context variable tracking the active OffloadSession (set on __enter__).
_active_session: contextvars.ContextVar[OffloadSession | None] = contextvars.ContextVar("_active_session", default=None)


def _pack_native(tensor: torch.Tensor) -> SavedNative:
    return SavedNative(tensor.detach(), tensor._version)  # pylint: disable=protected-access


def _unpack_native(packed: SavedNative) -> torch.Tensor:
    if packed.tensor._version != packed.version:  # pylint: disable=protected-access
        raise RuntimeError("a tensor saved for backward was modified in place")
    return packed.tensor


class ActivationDispatchMode(TorchDispatchMode):
    """Dispatch mode that delegates to a :class:`BaseExecutor`.

    The executor (warmup or replay) is selected by
    :class:`OffloadSession` and never swapped while this mode
    is active.
    """

    def __init__(self, session: OffloadSession, *, record_framework_ops: bool = False) -> None:
        """Bind this dispatch mode to the active offload session."""
        super().__init__()
        self.session = session
        self._executor = session.executor
        self._record_framework_ops = record_framework_ops
        self._replay_framework_ops = (
            record_framework_ops and isinstance(session.executor, ReplayExecutor)
            and not isinstance(session.executor, GraphReplayExecutor)
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        """Dispatch a torch operation."""
        # Opaque boundaries own their inner lifetimes. Native tensors need no
        # framework ownership check; subclasses still take the guarded path.
        opaque = self._executor.in_opaque_region
        if opaque and all(tensor_type is torch.Tensor for tensor_type in types):
            return func(*args, **(kwargs or {}))
        if self._replay_framework_ops and not opaque:
            return self._executor.dispatch(func, args, kwargs)
        node = torch._C._current_autograd_node()  # pylint: disable=protected-access
        if node is not None and node.name() == "torch::autograd::AccumulateGrad":
            # The engine owns .grad initialization and accumulation. Export
            # managed inputs to independent native storage, just as for FSDP.
            return dispatch_framework_op(func, args, kwargs or {})
        if inside_fsdp_runtime():
            kwargs = kwargs or {}
            # Native redispatch may report Tensor itself (notably for detach).
            # Neither that case nor an empty set can contain a ShadowTensor.
            native_inputs = (
                all(tensor_type is torch.Tensor for tensor_type in types)
                or not has_managed_inputs(args, kwargs)
            )
            if native_inputs:
                return func(*args, **kwargs)
            return dispatch_framework_read(self._executor, func, args, kwargs, native_inputs=native_inputs)
        return self._executor.dispatch(func, args, kwargs)


class OffloadSession:
    """Manage warmup and replay for activation residency control.

    Holds lifecycle state and a single active executor (:class:`WarmupExecutor`
    or :class:`ReplayExecutor`). The executor is switched during the
    warmup → replay transition in :meth:`__exit__`.
    """

    def __init__(self, config: OffloadConfig) -> None:
        """Initialize warmup execution and the configured residency planner."""
        self.mode: str = "warmup"

        self.planner = config.planner if config.planner is not None else PeakResidencyPlanner()
        self.residency_manager = ResidencyManager(
            max_host_bytes=config.max_offload_activation_mb * 1024**2,
        )
        self.executor: WarmupExecutor | ReplayExecutor = WarmupExecutor(
            residency_manager=self.residency_manager,
            memory_limit_bytes=config.max_resident_activation_mb * 1024**2,
        )

        self._dispatch_context = None
        self._session_token = None
        self._native_replay = False
        self._saved_recorder = None
        self._saved_replay = None
        self._saved_context = None
        self._graph_context = None
        self._memory_limit_bytes = config.max_resident_activation_mb * 1024**2

    # ------------------------------------------------------------------
    # Active session lookup (used by skip_offload decorator)
    # ------------------------------------------------------------------

    @staticmethod
    def get_active() -> OffloadSession | None:
        """Return the currently active OffloadSession, or ``None``."""
        session = _active_session.get()
        if session is not None:
            return session
        # Autograd carries dispatch modes into worker threads, but Python
        # context variables are not inherited by checkpoint recomputation.
        for mode in reversed(_get_current_dispatch_mode_stack()):
            if isinstance(mode, ActivationDispatchMode):
                return mode.session
        return None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> OffloadSession:
        """Enter the runtime context."""
        if self._session_token is not None:
            raise RuntimeError("cannot re-enter an active OffloadSession")
        # Cached device tensors must belong to the current pass. A cache hit
        # against a previous pass can return a ShadowTensor from its guide.
        for cache in (_attention_metadata, _tnd_attention_metadata, _device_lengths,
                      _bsnd_indexer_metadata, _tnd_indexer_metadata, _kl_metadata, _tnd_kl_metadata):
            cache.cache_clear()
        self.executor.reset()

        self._session_token = _active_session.set(self)
        if self._saved_replay is not None:
            self._saved_replay.reset()
            self.executor.native_saved_replay = True
            self._saved_context = torch.autograd.graph.saved_tensors_hooks(
                self._saved_replay.pack, self._saved_replay.unpack,
            )
            self._saved_context.__enter__()
            return self
        self._native_replay = self.mode == "replay" and not self.executor.requires_dispatch
        if self._native_replay:
            return self
        if torch.autograd.is_multithreading_enabled():
            self._graph_context = GraphLanes()
            self.executor.execution_lane = self._graph_context.lane
            self.executor.graph_opaque = self._graph_context.opaque
            self._graph_context.__enter__()
        self._dispatch_context = ActivationDispatchMode(self, record_framework_ops=True)
        self._dispatch_context.__enter__()
        if self.mode == "warmup":
            self._saved_recorder = SavedTensorRecorder(self.executor)
            pack, unpack = self._saved_recorder.pack, self._saved_recorder.unpack
        else:
            pack, unpack = _pack_native, _unpack_native
        self._saved_context = torch.autograd.graph.saved_tensors_hooks(pack, unpack)
        self._saved_context.__enter__()
        return self

    def close(self) -> None:
        """Validate that the session is idle before closing; it may be reused."""
        if self._session_token is not None:
            raise RuntimeError("cannot close an active OffloadSession")

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc_val: BaseException | None, exc_tb: TracebackType | None,
    ) -> bool:
        """Exit the runtime context."""
        if self._saved_context is not None:
            self._saved_context.__exit__(exc_type, exc_val, exc_tb)
            self._saved_context = None
        if self._dispatch_context is not None:
            self._dispatch_context.__exit__(exc_type, exc_val, exc_tb)
            self._dispatch_context = None
        if self._graph_context is not None:
            self._graph_context.__exit__(exc_type, exc_val, exc_tb)
            self._graph_context.close()
            self._graph_context = None
        if self._session_token is not None:
            _active_session.reset(self._session_token)
            self._session_token = None

        if self._saved_replay is not None:
            self.executor.native_saved_replay = False
            if exc_type is not None:
                self.residency_manager.sync_all_transfers()
                self.executor.reset()
                self._saved_replay.reset()
            else:
                try:
                    self._saved_replay.finish()
                    self.residency_manager.wait_for_transfers()
                except BaseException:
                    self.residency_manager.sync_all_transfers()
                    self.executor.reset()
                    self._saved_replay.reset()
                    raise
            return False

        if self._native_replay:
            return False

        if exc_type is not None:
            self.residency_manager.sync_all_transfers()
            self.executor.reset()
            return False

        self.residency_manager.wait_for_transfers()

        if self.mode == "warmup":
            self._finish_warmup()
        else:
            self.executor.finish()

        return False

    def _finish_warmup(self) -> None:
        """Compile the warmup trace and install the executor for subsequent steps."""
        trace, guide = self.executor.finish()
        if self._saved_recorder is not None:
            SavedTensorReplay.add_planning_hints(self._saved_recorder, trace)
        schedule = self.planner.build(trace)
        if self._saved_recorder is not None:
            self._saved_replay = SavedTensorReplay.from_trace(
                self.residency_manager, self._saved_recorder, trace, schedule,
            )
        if self._saved_replay is not None:
            # Native autograd save hooks preserve the caller's concurrent
            # engine and avoid per-operator Python dispatch during replay.
            self.executor = ReplayExecutor(self.residency_manager, schedule, [])
        else:
            graph_guide = bool(guide) and all(op.execution_lane is not None for op in guide)
            if graph_guide:
                self.executor = GraphReplayExecutor(
                    self.residency_manager, schedule, guide, self._memory_limit_bytes,
                )
            else:
                self.executor = ReplayExecutor(self.residency_manager, schedule, guide)
        self._log_replay_plan(trace, schedule, len(guide))
        self._saved_recorder = None
        self.mode = "replay"
        if not self.executor.requires_dispatch:
            logger.info("HyperOffload plan has no transfers; subsequent steps use native execution")

    def _log_replay_plan(self, trace: ActivationTrace, schedule: ResidencySchedule, trace_ops: int) -> None:
        """Report the selected executor and its transfer and saved-tensor eligibility."""
        copies = copy_actions(schedule)
        logger.info(
            "HyperOffload replay plan: executor=%s native_saved_replay=%s trace_ops=%d "
            "transfer_actions=%d unpack_workers=%d fallback_reason=%s source=%s",
            type(self.executor).__name__, self._saved_replay is not None, trace_ops, len(copies),
            len(self._saved_recorder.unpack_workers) if self._saved_recorder is not None else 0,
            SavedTensorReplay.rejection_reason(
                copies, {action.storage_id for action in copies}, self._saved_recorder, trace,
            ) if self._saved_recorder is not None else "no_saved_tensor_recorder", __file__,
        )
        if self._saved_recorder is not None and self._saved_recorder.unpacks:
            self._log_saved_eligibility(self._saved_recorder, trace, copies)

    @staticmethod
    def _log_saved_eligibility(
        recorder: SavedTensorRecorder, trace: ActivationTrace, copies: list[ResidencyAction],
    ) -> None:
        """Report which transfers fall outside the forward-save/backward-read interval."""
        backward = recorder.unpacks[0][1]
        first_save = {}
        for slot in recorder.slots:
            first_save.setdefault(slot.storage_id, slot.op_id)
        selected = {action.storage_id for action in copies}
        missing = selected - first_save.keys()
        late = {sid for sid, op_id in first_save.items() if sid in selected and op_id >= backward}
        late_d2h = [a for a in copies if a.kind.name == "COPY_D2H" and a.op_id >= backward]
        early_h2d = [a for a in copies if a.kind.name == "COPY_H2D" and a.op_id < backward]
        logger.info(
            "HyperOffload saved eligibility: backward_op=%d missing_saves=%d late_saves=%d "
            "backward_d2h=%d forward_h2d=%d selected_bytes=%d "
            "examples_missing=%s examples_late=%s examples_d2h=%s examples_h2d=%s",
            backward, len(missing), len(late), len(late_d2h), len(early_h2d),
            sum(trace.storage_sizes.get(sid, 0) for sid in selected),
            sorted(missing)[:8], sorted(late)[:8],
            [(a.storage_id, a.op_id, trace.storage_sizes.get(a.storage_id, 0)) for a in late_d2h[:8]],
            [(a.storage_id, a.op_id, trace.storage_sizes.get(a.storage_id, 0)) for a in early_h2d[:8]],
        )
