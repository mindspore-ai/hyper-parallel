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
"""Repair TorchNPU CPU affinity on completed optimizer steps."""

import logging
import os
from typing import Any

from hyper_parallel.components.host_affinity import NativeCpuAffinityRepair
from hyper_parallel.components.host_affinity.config import REPAIR_MODES
from hyper_parallel.trainer.state import TrainerState
from .base import Callback


class CpuAffinityCallback(Callback):
    """Own one native affinity repair session per training run, independent of checkpoint step."""

    def __init__(self, trainer: Any, mode: str = "repair_numa") -> None:
        super().__init__(trainer)
        if mode not in REPAIR_MODES:
            raise ValueError(f"Unsupported CPU repair mode: {mode}")
        self._mode = mode
        self._placement: NativeCpuAffinityRepair | None = None

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Reset samples even on in-process worker recovery."""
        self.close()
        if not NativeCpuAffinityRepair.supported(os.getenv("CPU_AFFINITY_CONF", "")):
            logging.getLogger(__name__).warning("Skipping CPU affinity repair: requires CPU_AFFINITY_CONF=1")
            return
        self._placement = NativeCpuAffinityRepair(
            os.getpid(), active_only=self._mode == "repair_active", numa=self._mode == "repair_numa",
            l3=self._mode == "repair_l3",
        )

    def on_step_end(
        self, state: TrainerState, loss: float | None = None, loss_dict: dict[str, Any] | None = None,
        grad_norm: float | None = None, **kwargs: Any,
    ) -> None:
        """Audit threads in the current training process."""
        if self._placement is not None:
            self._placement.step()

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Release the assignment before worker teardown."""
        self.close()

    def close(self) -> None:
        """Restore masks on normal completion and exception cleanup."""
        if self._placement is not None:
            self._placement.close()
            self._placement = None
