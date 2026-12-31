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


def _format_quantity(count: float, unit: str) -> str:
    """Scale model work, throughput and parameter counts using decimal prefixes."""
    for scale, prefix in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")):
        if count >= scale:
            if unit == "" and prefix == "G":
                prefix = "B"
            return f"{count / scale:.2f} {prefix}{unit}"
    return f"{count:.2f} {unit}".rstrip()


def _parameter_counts(trainer: Any) -> tuple[str, str]:
    """Estimate per-token active weights from the logical shapes of equal-sized routed experts."""
    model = getattr(trainer, "model", None)
    if model is None or getattr(getattr(trainer, "mesh", None), "pp_size", 1) > 1:
        return "Unavailable", "Unavailable"
    config = getattr(trainer, "model_config", None)
    config = getattr(config, "text_config", config)
    top_k = getattr(config, "num_experts_per_tok", None)
    total = sum(param.numel() for param in model.parameters())
    active = total
    routed = set()
    for module in model.modules():
        experts = getattr(module, "monitor_expert_count", None)
        if not experts:
            continue
        if not top_k or not 0 < top_k <= experts:
            return _format_quantity(total, ""), "Unavailable"
        for param in module.parameters():
            if id(param) not in routed:
                routed.add(id(param))
                active -= param.numel() * (experts - top_k) // experts
    if not routed and (top_k or getattr(config, "num_experts", None)):
        return _format_quantity(total, ""), "Unavailable"
    return _format_quantity(total, ""), _format_quantity(active, "")


class LoggingCallback(Callback):
    """Print progress on every rank while preserving the configured SDK writer."""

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
        self._summary_logged = False

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Estimate remaining time using only steps executed since this start or restore."""
        self._start_time = time.monotonic()
        self._initial_step = state.global_step
        self._last_logged_step = None
        self._summary_logged = False

    @staticmethod
    def _format_value(value: Any, spec: str, scale: float = 1.0) -> str:
        """Render a host scalar, preserving missing pipeline-stage values."""
        return "None" if value is None else format(float(value) * scale, spec)

    def _log_computation_summary(self, state: TrainerState, metrics: dict[str, Any]) -> None:
        """Recover the first logged step's model work from the meter without another estimate or collective."""
        rate = metrics.get("performance/tflops_per_device")
        duration = metrics.get("performance/step_time")
        tokens = metrics.get("data/step_input_tokens")
        if rate is None or not duration or not tokens:
            return
        devices = self.trainer.world_size
        per_device = rate * 1e12 * duration
        total, active = _parameter_counts(self.trainer)
        rule = "=" * 70
        logger.info(
            "Model computation summary (step %s)\n%s\n"
            "  Total Parameters       : %s\n"
            "  Active Params / Token  : %s (estimate)\n"
            "  Input Tokens / Step    : %s\n"
            "  Global FLOPs / Step    : %s\n"
            "  FLOPs / Device / Step  : %s\n"
            "  World Size             : %s\n"
            "  Recomputation FLOPs    : Excluded\n%s",
            state.global_step, rule, total, active, int(tokens), _format_quantity(per_device * devices, "FLOPs"),
            _format_quantity(per_device, "FLOPs"), devices, rule,
        )
        self._summary_logged = True

    def _format_message(self, state: TrainerState, metrics: dict[str, Any]) -> str:
        """Show a fixed set of core metrics independent of diagnostic sampling."""
        value = self._format_value
        fields = [
            f"Rank {getattr(self.trainer, 'global_rank', 0)}",
            f"Epoch {state.epoch}",
            f"Loss {value(metrics.get('training/total_loss'), '.5f')}",
            f"Grad Norm {value(metrics.get('training/grad_norm'), '.5f')}",
            f"LR {value(metrics.get('training/lr'), '.4e')}",
        ]
        if "training/router_aux_loss" in metrics:
            fields.append(f"Aux Loss {value(metrics['training/router_aux_loss'], '.5g')}")
        fields.append(f"Step Tokens {value(metrics.get('data/step_tokens'), '.0f')}")
        if "data/step_input_tokens" in metrics:
            fields.append(f"Input Tokens {value(metrics['data/step_input_tokens'], '.0f')}")
        fields.extend([
            f"{value(metrics.get('performance/step_time'), '.2f', 1000)} ms/step",
            f"{value(metrics.get('performance/tokens_per_second'), '.2f')} tokens/s",
        ])
        if "performance/tflops_per_device" in metrics:
            rate = metrics["performance/tflops_per_device"]
            fields.append(_format_quantity(rate * 1e12, "FLOPS/device") if rate is not None else "TFLOPS/device None")
        fields.extend([
            f"Peak Allocated {value(metrics.get('memory/device_max_allocated_gb'), '.2f')} GiB",
            f"Peak Reserved {value(metrics.get('memory/device_max_reserved_gb'), '.2f')} GiB",
        ])
        progress = f"Training: Step {state.global_step}"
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
        return " | ".join([progress, *fields])

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: dict[str, float],
        grad_norm: float,
        **kwargs: Any,
    ) -> None:
        """Print progress and forward the full metrics at the configured cadence."""
        del loss, grad_norm, kwargs
        if self._last_logged_step == state.global_step:
            return
        monitor = getattr(self.trainer, "monitor", None)
        if self.logging_steps <= 0 or state.global_step % self.logging_steps:
            if monitor is not None and monitor.enabled and "jsonl" in monitor.config.report_to and monitor.diagnostics:
                monitor.write_diagnostics(state, getattr(self.trainer, "step_env_metrics", {}))
                self._last_logged_step = state.global_step
            return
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
        if monitor is None or not monitor.enabled or "console" in monitor.config.report_to:
            if not self._summary_logged:
                self._log_computation_summary(state, metrics)
            logger.info("%s", self._format_message(state, metrics))
        if monitor is not None and monitor.enabled:
            monitor.log_step(state, metrics)
        self._last_logged_step = state.global_step
