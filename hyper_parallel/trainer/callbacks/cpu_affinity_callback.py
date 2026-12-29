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
"""Repair worker CPU affinity on completed optimizer steps."""

from __future__ import annotations

import logging
import os
from typing import Any

from hyper_parallel.core.host_affinity import NativeCpuAffinityRepair
from hyper_parallel.core.host_affinity.host_affinity_configuration import CPU_MODES, REPAIR_MODES
from hyper_parallel.core.host_affinity.cpu_affinity_initialization import autonomous, initialize_affinity
from hyper_parallel.core.host_affinity.manual_cpu_affinity import load_manual
from hyper_parallel.trainer.state import TrainerState
from .base import Callback


class CpuAffinityCallback(Callback):
    """Own one affinity repair session per training run, independent of checkpoint step."""

    def __init__(self, trainer: Any, mode: str = "repair_numa") -> None:
        """Attach to the rank session created during Trainer setup."""
        super().__init__(trainer)
        if mode not in (*REPAIR_MODES, *CPU_MODES):
            raise ValueError(f"Unsupported CPU repair mode: {mode}")
        self._mode = mode
        self._placement: NativeCpuAffinityRepair | None = getattr(trainer, "_cpu_session", None)
        self._first_start = True
        self._pending_native = False

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Reset samples even on in-process worker recovery.

        Args:
            state: Current training state.
            **kwargs: Additional callback arguments.
        """
        if autonomous(self._mode):
            if not self._first_start:
                self.close()
                self._placement = initialize_affinity(self._mode)
            self._first_start = False
            if self._mode == "manual":
                self._placement.step()
            return
        self.close()
        if not NativeCpuAffinityRepair.supported(os.getenv("CPU_AFFINITY_CONF", "")):
            logging.getLogger(__name__).warning("Skipping CPU affinity repair: requires CPU_AFFINITY_CONF=1")
            return
        self._placement = NativeCpuAffinityRepair(
            os.getpid(), active_only=self._mode == "repair_active", numa=self._mode in ("repair_numa", *CPU_MODES),
            l3=self._mode == "repair_l3",
        )
        # TorchNPU may create acl_thread lazily during the first forward.
        # All local ranks must exchange their snapshots at the same point.
        self._pending_native = self._mode in ("repair_numa", "repair_l3", *CPU_MODES)

    def on_step_end(
        self, state: TrainerState, loss: float | None = None, loss_dict: dict[str, Any] | None = None,
        grad_norm: float | None = None, **kwargs: Any,
    ) -> None:
        """Audit threads in the current training process.

        Args:
            state: Current training state.
            loss: Optional scalar loss.
            loss_dict: Optional component losses.
            grad_norm: Optional gradient norm.
            **kwargs: Additional callback arguments.
        """
        if self._placement is None:
            return
        if self._pending_native:
            self._pending_native = False
            try:
                manual = load_manual(os.environ) if self._mode == "manual" else None
                self._placement.start_native(manual)
            except (OSError, ValueError, RuntimeError) as error:
                self.close()
                if self._mode == "manual":
                    raise
                logging.getLogger(__name__).warning("Skipping CPU affinity repair: %s", error)
                return
        self._placement.step()

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Release the assignment before worker teardown."""
        self.close()

    def close(self) -> None:
        """Restore masks on normal completion and exception cleanup."""
        if self._placement is not None:
            self._placement.close()
            self._placement = None
