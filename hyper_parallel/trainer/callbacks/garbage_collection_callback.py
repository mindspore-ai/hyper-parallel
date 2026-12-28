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
"""Periodic Python and accelerator garbage collection callback."""

import gc
from contextlib import ExitStack
from functools import wraps
from multiprocessing.util import register_after_fork
from typing import Any, Callable, Optional

from hyper_parallel.trainer.runtime.device import empty_cache, get_device_type

from .base import Callback, TrainerState


class GarbageCollectionCallback(Callback):
    """Run Python GC and device cache cleanup on independent step cadences."""

    def __init__(self, trainer: Any) -> None:
        """Read cleanup intervals from the Trainer configuration.

        Args:
            trainer: Trainer that owns the callback lifecycle.
        """
        super().__init__(trainer)
        training_config = trainer.config.training
        self.manual_gc = training_config.manual_gc
        self.gc_steps = training_config.gc_steps
        self.minor_gc_steps = training_config.minor_gc_steps
        self.empty_cache_steps = training_config.empty_cache_steps

    @staticmethod
    def manage_gc(train: Callable) -> Callable:
        """Suspend automatic GC for one training attempt when manual GC is enabled.

        Args:
            train: Training loop on BaseTrainer or a task trainer that owns a base.

        Returns:
            A loop that restores the caller's GC state before returning or retrying.
        """
        @wraps(train)
        def _run(trainer: Any) -> Any:
            base = vars(trainer).get("base", trainer)
            callback = vars(base).get("garbage_collection_callback")
            if callback is None or not callback.manual_gc:
                return train(trainer)

            with ExitStack() as scope:
                was_enabled = gc.isenabled()
                scope.callback(gc.enable if was_enabled else gc.disable)
                if was_enabled:
                    # Forked DataLoader workers inherit the switch but never run step callbacks.
                    # Closing the child's copy leaves the parent scope intact.
                    register_after_fork(scope, ExitStack.close)
                    gc.disable()
                gc.collect()
                return train(trainer)

        return _run

    def on_step_end(
        self,
        state: TrainerState,
        loss: Optional[float] = None,
        loss_dict: Optional[dict[str, float]] = None,
        grad_norm: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Run configured cleanup operations after an optimizer step."""
        del loss, loss_dict, grad_norm, kwargs
        if self.gc_steps > 0 and state.global_step % self.gc_steps == 0:
            gc.collect()
        elif self.minor_gc_steps > 0 and state.global_step % self.minor_gc_steps == 0:
            gc.collect(0)
        if (
            self.empty_cache_steps > 0
            and state.global_step % self.empty_cache_steps == 0
            and get_device_type() != "cpu"
        ):
            empty_cache()
