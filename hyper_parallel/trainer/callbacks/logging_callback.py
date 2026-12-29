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
"""Per-step structured terminal logging callback."""

from __future__ import annotations

import logging
import time
from typing import Any

# Progress formatting is optional; scalar logging works without tqdm.
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from .base import Callback, TrainerState


logger = logging.getLogger(__name__)


class LoggingCallback(Callback):
    """Print progress on the reporting rank and local diagnostics on each rank."""

    def __init__(self, trainer: Any) -> None:
        """Initialize the configured logging cadence.

        Args:
            trainer: Trainer that owns the callback lifecycle.
        """
        super().__init__(trainer)
        self.logging_steps = trainer.config.training.logging_steps
        self._last_logged_step: int | None = None
        self._start_time: float | None = None
        self._initial_step = 0

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Estimate remaining time and dump the model structure once per training run."""
        self._start_time = time.monotonic()
        self._initial_step = state.global_step
        self._last_logged_step = None
        self._log_model_structure()

    def _report_rank(self) -> int:
        """Return the rank that owns console logging for this trainer."""
        monitor = getattr(self.trainer, "monitor", None)
        if monitor is not None and monitor.enabled:
            return monitor.report_rank
        return int(getattr(self.trainer, "world_size", 1)) - 1

    def _log_model_structure(self) -> None:
        """Log the model structure on the reporting rank before the first step.

        Prints per-top-level-module parameter counts plus the full module tree
        (``repr``) so each run log records exactly which modules were built and
        wrapped -- the submit-tree counterpart of the LlamaFactory duplex
        launcher's ``_print_model_structure`` dump. The counts are whatever
        this rank's parameters report at train start (full sizes before the
        first shard, or global numel under HSDP); the world size is printed
        alongside for context. Best-effort by design: any failure logs a
        warning and never blocks the training start.
        """
        model = getattr(self.trainer, "model", None)
        if model is None:
            return
        if int(getattr(self.trainer, "global_rank", 0)) != self._report_rank():
            return
        try:
            world_size = int(getattr(self.trainer, "world_size", 1))
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            bases = [base.__name__ for base in type(model).__bases__]
            logger.info(
                "[Model structure] %s (bases=%s): %s params total, %s trainable "
                "(world_size=%d; counts are what this rank sees at train start)",
                type(model).__name__, bases, f"{total:,}", f"{trainable:,}", world_size,
            )
            for name, child in model.named_children():
                child_total = sum(p.numel() for p in child.parameters())
                child_train = sum(p.numel() for p in child.parameters() if p.requires_grad)
                logger.info(
                    "[Model structure]   %-24s %18s params, %s trainable",
                    name, f"{child_total:,}", f"{child_train:,}",
                )
            logger.info("[Model structure]\n%s", model)
        except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            logger.warning("[Model structure] dump failed: %s: %s", type(error).__name__, error)

    @staticmethod
    def _format_value(value: Any) -> str:
        """Format a scalar metric compactly for one terminal line."""
        item = getattr(value, "item", None)
        if callable(item):
            value = item()
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return str(value)

    def _format_message(self, state: TrainerState, metrics: dict[str, Any]) -> str:
        """Build a deterministic, complete metric line for one optimizer step."""
        fields = [f"step={state.global_step}", f"epoch={state.epoch}"]
        fields.extend(
            f"{name}={self._format_value(value)}"
            for name, value in sorted(metrics.items())
        )
        message = " ".join(fields)
        total = getattr(self.trainer, "train_iters", None)
        if tqdm is not None and total is not None and total > 0:
            completed = max(0, state.global_step - self._initial_step)
            elapsed = max(0.0, time.monotonic() - self._start_time) if self._start_time is not None else 0.0
            rate = completed / elapsed if completed > 0 and elapsed > 0 else None
            progress = tqdm.format_meter(
                n=state.global_step, total=total, elapsed=elapsed if completed > 0 else 0,
                rate=rate, prefix="Training",
                bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [ETA {remaining}]",
                ascii=True,
            )
            message = f"{progress} | {message}"
        return message

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: dict[str, float],
        grad_norm: float,
        **kwargs: Any,
    ) -> None:
        """Log all shared environment metrics at the configured cadence."""
        del loss, grad_norm, kwargs
        if self.logging_steps <= 0:
            return
        if state.global_step % self.logging_steps != 0:
            return
        if self._last_logged_step == state.global_step:
            return

        monitor = getattr(self.trainer, "monitor", None)
        report_rank = self._report_rank()
        metrics = {}
        if getattr(self.trainer, "global_rank", 0) == report_rank:
            metrics = dict(getattr(self.trainer, "step_env_metrics", {}))
            if "training/router_aux_loss" not in metrics:
                # Without the meter, callers supply their own step aggregation.
                # The logger does not normalize local values across micro-batches or ranks.
                aux_loss = loss_dict.get("router_aux_loss") if loss_dict is not None else None
                if aux_loss is None:
                    moe_monitor = getattr(self.trainer, "moe_monitor", None)
                    if moe_monitor is not None:
                        aux_loss = moe_monitor.last_mean_aux_loss
                if aux_loss is not None:
                    metrics["training/router_aux_loss"] = float(aux_loss)
            if metrics and (monitor is None or not monitor.enabled or "console" in monitor.config.report_to):
                logger.info("%s", self._format_message(state, metrics))
        if monitor is not None and monitor.enabled:
            monitor.log_step(state, metrics)
        self._last_logged_step = state.global_step
