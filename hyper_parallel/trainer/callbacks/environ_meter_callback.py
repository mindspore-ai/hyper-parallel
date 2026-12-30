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
"""Training and environment metric collection callback."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from hyper_parallel.trainer.runtime.distributed import get_world_size_safe
from hyper_parallel.trainer.runtime.distributed import all_reduce
from hyper_parallel.trainer.runtime.monitor.flops import model_blocks
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.trainer.runtime.device import (
    get_device_type,
    get_torch_device,
    is_device_runtime_simulated,
)

from .base import Callback, TrainerState


class EnvironMeterCallback(Callback):
    """Collect structured training, throughput, and memory metrics.

    The callback is the single producer of ``trainer.step_train_metrics`` and
    ``trainer.step_env_metrics``. Presentation and remote logging callbacks
    consume those dictionaries without recalculating or reducing metrics.
    """

    def __init__(
        self,
        trainer: Any,
        *,
        microbatch_mean_metrics: Sequence[str] = (),
        microbatch_sum_metrics: Sequence[str] = (),
    ) -> None:
        """Initialize per-step and cumulative counters.

        Args:
            trainer: Trainer that owns the callback lifecycle.
            microbatch_mean_metrics: Explicit names to average over observed
                micro-batches. With Trainer-provided objective names, all
                non-objective metrics are averaged as well.
            microbatch_sum_metrics: Diagnostic names that keep the Trainer's
                accumulated sum.
        """
        super().__init__(trainer)
        self._step_start_time = 0.0
        self._local_step_tokens: Any = None
        self._local_step_input_tokens: Any = None
        self._local_step_seq_len_sq: Any = None
        self._local_step_samples = 0
        self._microbatch_mean_metrics = tuple(microbatch_mean_metrics)
        self._microbatch_sum_metrics = tuple(microbatch_sum_metrics)
        self._local_mean_metrics: dict[str, tuple[Any, int]] = {}
        self._consumed_tokens = 0
        self._consumed_samples = 0
        monitor_config = getattr(getattr(trainer, "config", None), "monitor", None)
        self._flops_estimator = (
            model_blocks(trainer.model, trainer.model_config)
            if getattr(monitor_config, "enabled", False) and getattr(monitor_config, "log_tflops", False)
            else None
        )
        self.trainer.step_train_metrics = {}
        self.trainer.step_env_metrics = {}

    @staticmethod
    def _scalar(value: Any, name: str) -> float:
        """Convert a scalar or scalar tensor-like value to ``float``.

        Args:
            value: Scalar value to convert.
            name: Metric name used in validation errors.

        Returns:
            Converted floating-point value.

        Raises:
            ValueError: If the value cannot be converted to a scalar float.
        """
        item = getattr(value, "item", None)
        if callable(item):
            value = item()
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Metric {name!r} must be scalar, but got {value!r}") from exc

    @staticmethod
    def _tensor_numel(value: Any) -> int | None:
        """Return ``value.numel()`` when it exposes a tensor-like interface."""
        numel = getattr(value, "numel", None)
        if not callable(numel):
            return None
        return int(numel())

    @classmethod
    def _batch_tokens(cls, batch: Mapping[str, Any]) -> Any:
        """Count text tokens without synchronizing a device scalar to the host."""
        token_count = batch.get("token_count")
        if token_count is not None:
            return token_count

        labels = batch.get("labels")
        if labels is not None and callable(getattr(labels, "sum", None)):
            return (labels != IGNORE_INDEX).sum()

        attention_mask = batch.get("attention_mask")
        attention_mask_shape = getattr(attention_mask, "shape", ())
        if (
            len(attention_mask_shape) <= 2
            and attention_mask is not None
            and callable(getattr(attention_mask, "sum", None))
        ):
            return attention_mask.sum()

        input_ids = batch.get("input_ids")
        input_numel = cls._tensor_numel(input_ids)
        if input_numel is not None:
            return input_numel
        return 0

    @classmethod
    def _batch_input_geometry(cls, batch: Mapping[str, Any], cp_size: int = 1) -> tuple[Any, Any] | None:
        """Return model-input tokens and the sum of squared sequence lengths.

        The loss token count drops masked prompt tokens, but the model still
        runs attention and the FFN over them, so FLOPs need their own count:
        the tokens that reach attention plus ``sum(S ** 2)`` over the real
        attention boundaries.

        Every returned quantity is local to this rank, because
        :meth:`on_step_end` reduces them over DP+CP itself.

        Args:
            batch: One micro-batch mapping.
            cp_size: Number of ranks sharing the global packed boundaries.

        Returns:
            ``(input_tokens, sum_seq_len_sq)`` for the sequences that reach
            attention, or ``None`` when the batch exposes no input geometry.
        """
        cu_seq_lens = batch.get("cu_seq_lens")
        if cu_seq_lens is not None and callable(getattr(cu_seq_lens, "diff", None)):
            local_tokens = cls._tensor_numel(batch.get("input_ids"))
            lengths = cu_seq_lens.diff()
            covered = int(lengths.sum())
            # Global packed boundaries are replicated across CP. Normalize their
            # square sum for the later DP+CP sum and cp_size correction.
            if cp_size > 1 and local_tokens is not None and covered == local_tokens * cp_size:
                return local_tokens, (lengths * lengths).sum() / (cp_size * cp_size)
            if covered > 0 and (local_tokens is None or covered == local_tokens):
                return lengths.sum(), (lengths * lengths).sum()

        attention_mask = batch.get("attention_mask")
        if (
            attention_mask is not None
            and len(getattr(attention_mask, "shape", ())) == 2
            and callable(getattr(attention_mask, "sum", None))
        ):
            lengths = attention_mask.sum(dim=-1)
            return lengths.sum(), (lengths * lengths).sum()

        shape = getattr(batch.get("input_ids"), "shape", None)
        if shape is None or len(shape) < 2:
            return None
        rows = int(shape[0])
        seq_length = int(shape[-1])
        if rows <= 0 or seq_length <= 0:
            return None
        return rows * seq_length, rows * seq_length * seq_length

    @staticmethod
    def _batch_samples(batch: Mapping[str, Any]) -> int:
        """Count logical samples even when packed rows share one physical token axis."""
        if "logical_batch_size" in batch:
            return int(batch["logical_batch_size"])
        value = batch.get("input_ids")
        if value is None:
            value = batch.get("labels")
        shape = getattr(value, "shape", None)
        if shape is None or len(shape) == 0:
            return 0
        if len(shape) == 1:
            return 1
        return int(shape[0])

    @staticmethod
    def _batch_mapping(value: Any) -> Mapping[str, Any] | None:
        """Return metric inputs for a mapping or prepared runtime batch."""
        if isinstance(value, Mapping):
            return value
        loss_count_inputs = getattr(value, "loss_count_inputs", None)
        if not callable(loss_count_inputs):
            return None
        metric_inputs = loss_count_inputs()
        return metric_inputs if isinstance(metric_inputs, Mapping) else None

    @classmethod
    def _micro_batches(cls, value: Any) -> list[Mapping[str, Any]]:
        """Normalize callback input into a list of mapping micro-batches."""
        if value is None:
            return []
        batch = cls._batch_mapping(value)
        if batch is not None:
            return [batch]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            batches = []
            for item in value:
                batch = cls._batch_mapping(item)
                if batch is not None:
                    batches.append(batch)
            return batches
        return []

    def _metric_group(self) -> Any:
        """Return the DP+CP process group used by loss normalization."""
        dp_cp_mesh = getattr(self.trainer.mesh, "dp_cp_mesh", None)
        if dp_cp_mesh is None:
            return None
        return dp_cp_mesh.get_group()

    def _reduce(self, value: Any, op: str) -> float:
        """Reduce one scalar metric, with a single-process no-op fallback."""
        if get_world_size_safe() <= 1:
            return float(value)
        reduced = all_reduce(value, op=op, group=self._metric_group())
        return float(reduced)

    def _pipeline_max(self, value: float) -> float:
        """Extend a DP+CP maximum across physical pipeline stages."""
        mesh = getattr(self.trainer, "mesh", None)
        pp_mesh = getattr(mesh, "pp_mesh", None)
        if get_world_size_safe() <= 1 or int(getattr(mesh, "pp_size", 1)) <= 1 or pp_mesh is None:
            return float(value)
        return float(all_reduce(value, op="max", group=pp_mesh.get_group()))

    @staticmethod
    def _accumulate_scalar(current: Any, value: Any) -> Any:
        """Add one batch scalar to a running per-step total.

        Args:
            current: Running total, or ``None`` before the first batch.
            value: Batch value to add; may be a device scalar.

        Returns:
            Updated running total that never aliases the batch tensor.
        """
        detached = value.detach() if callable(getattr(value, "detach", None)) else value
        if current is None:
            return detached.clone() if callable(getattr(detached, "clone", None)) else detached
        return current + detached

    def _accumulate_batches(self, value: Any) -> None:
        """Accumulate batch metrics without retaining input tensor references."""
        for batch in self._micro_batches(value):
            self._local_step_tokens = self._accumulate_scalar(
                self._local_step_tokens, self._batch_tokens(batch)
            )
            geometry = self._batch_input_geometry(batch, self._cp_size())
            if geometry is not None:
                input_tokens, seq_len_sq = geometry
                self._local_step_input_tokens = self._accumulate_scalar(
                    self._local_step_input_tokens, input_tokens
                )
                self._local_step_seq_len_sq = self._accumulate_scalar(
                    self._local_step_seq_len_sq, seq_len_sq
                )
            self._local_step_samples += self._batch_samples(batch)

    def _cp_size(self) -> int:
        """Return the validated context-parallel size of the trainer mesh."""
        cp_size = int(getattr(self.trainer.mesh, "cp_size", 1))
        if cp_size < 1:
            raise ValueError(f"mesh.cp_size must be positive, but got {cp_size}")
        return cp_size

    def _global_samples(self) -> int:
        """Reduce samples across DP+CP while removing CP replicas."""
        cp_size = self._cp_size()
        reduced_samples = self._reduce(self._local_step_samples, op="sum")
        global_samples = reduced_samples / cp_size
        if not global_samples.is_integer():
            raise ValueError(
                "Reduced sample count must be divisible by cp_size, "
                f"but got reduced_samples={reduced_samples} and cp_size={cp_size}"
            )
        return int(global_samples)

    def _current_lr(self) -> float:
        """Return the maximum learning rate across scheduler or optimizer groups."""
        schedulers = self.trainer.lr_scheduler
        if schedulers is not None:
            scheduler_list = schedulers if isinstance(schedulers, list) else [schedulers]
            learning_rates = []
            for scheduler in scheduler_list:
                for learning_rate in scheduler.get_last_lr():
                    learning_rates.append(float(learning_rate))
            if learning_rates:
                return max(learning_rates)

        optimizers = self.trainer.optimizer
        optimizer_list = optimizers if isinstance(optimizers, list) else [optimizers]
        learning_rates = []
        for optimizer in optimizer_list:
            if optimizer is None:
                continue
            for param_group in optimizer.param_groups:
                learning_rates.append(float(param_group["lr"]))
        return max(learning_rates, default=0.0)

    def _memory_metrics(self) -> dict[str, float]:
        """Collect maximum accelerator memory metrics, if available."""
        if get_device_type() == "cpu" or is_device_runtime_simulated():
            # Logical simulation never touches the accelerator runtime;
            # querying allocator statistics would initialize it.
            return {}
        device = get_torch_device()
        allocated = self._pipeline_max(self._reduce(device.max_memory_allocated(), op="max"))
        reserved = self._pipeline_max(self._reduce(device.max_memory_reserved(), op="max"))
        gibibyte = 1024 ** 3
        return {
            "memory/device_max_allocated_gb": allocated / gibibyte,
            "memory/device_max_reserved_gb": reserved / gibibyte,
        }

    def state_dict(self) -> dict[str, int]:
        """Return cumulative data metrics saved alongside training progress."""
        return {
            "consumed_tokens": self._consumed_tokens,
            "consumed_samples": self._consumed_samples,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        """Restore cumulative metric state.

        Args:
            state_dict: Mapping produced by :meth:`state_dict`.

        Raises:
            ValueError: If required counters are missing or negative.
        """
        try:
            consumed_tokens = int(state_dict["consumed_tokens"])
            consumed_samples = int(state_dict["consumed_samples"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "EnvironMeterCallback state must contain integer consumed_tokens and consumed_samples"
            ) from exc
        if consumed_tokens < 0 or consumed_samples < 0:
            raise ValueError("EnvironMeterCallback cumulative counters must be non-negative")
        self._consumed_tokens = consumed_tokens
        self._consumed_samples = consumed_samples

    def on_step_begin(
        self,
        state: TrainerState,
        micro_batches: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Start timing and count local input tokens and samples.

        Args:
            state: Current training progress.
            micro_batches: Batches available before the step starts.
            **kwargs: Unused callback context.
        """
        del state, kwargs
        self._local_step_tokens = None
        self._local_step_input_tokens = None
        self._local_step_seq_len_sq = None
        self._local_step_samples = 0
        self._step_start_time = time.perf_counter()
        self._local_mean_metrics.clear()
        self._accumulate_batches(micro_batches)

    def on_micro_step_begin(
        self,
        state: TrainerState,
        micro_batch: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Accumulate metrics for one prepared micro-batch.

        Args:
            state: Current training progress.
            micro_batch: Prepared inputs and lightweight metric metadata.
            **kwargs: Unused callback context.
        """
        del state, kwargs
        self._accumulate_batches(micro_batch)

    def on_micro_step_end(self, state: TrainerState, loss_dict: dict[str, Any], **kwargs: Any) -> None:
        """Accumulate diagnostic means over observed micro-batches without host reads."""
        del state, kwargs
        metric_names = set(self._microbatch_mean_metrics)
        loss_names = getattr(self.trainer, "loss_names", None)
        if loss_names is not None:
            metric_names.update(loss_dict.keys() - loss_names)
        metric_names.difference_update(self._microbatch_sum_metrics)
        for name in metric_names:
            value = loss_dict.get(name)
            if value is not None:
                total, count = self._local_mean_metrics.get(name, (None, 0))
                self._local_mean_metrics[name] = (self._accumulate_scalar(total, value), count + 1)

    def _synchronize_pipeline_step(self) -> None:
        """Wait for asynchronous work only when eager PP requires aligned timing."""
        mesh = getattr(self.trainer, "mesh", None)
        pp_active = int(getattr(mesh, "pp_size", 1)) > 1 and getattr(mesh, "pp_mesh", None) is not None
        if get_device_type() == "cpu" or not pp_active:
            return
        synchronize = getattr(get_torch_device(), "synchronize", None)
        if callable(synchronize):
            synchronize()

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: dict[str, float] | None,
        grad_norm: float,
        **kwargs: Any,
    ) -> None:
        """Reduce and publish metrics for one completed optimizer step.

        Args:
            state: Current training progress.
            loss: Aggregated loss for the optimizer step.
            loss_dict: Named loss values for the optimizer step.
            grad_norm: Gradient norm measured before the optimizer update.
            **kwargs: Unused callback context.
        """
        del state, kwargs
        self._synchronize_pipeline_step()
        step_time = max(time.perf_counter() - self._step_start_time, 0.0)
        global_step_time = self._pipeline_max(self._reduce(step_time, op="max"))
        local_step_tokens = 0 if self._local_step_tokens is None else self._local_step_tokens
        global_tokens = int(self._reduce(local_step_tokens, op="sum"))
        global_samples = self._global_samples()
        cp_size = self._cp_size()
        local_input_tokens = (
            0 if self._local_step_input_tokens is None else self._local_step_input_tokens
        )
        local_seq_len_sq = (
            0 if self._local_step_seq_len_sq is None else self._local_step_seq_len_sq
        )
        # Context parallelism slices a sequence along its length, so each rank
        # only sees ``(S / cp) ** 2`` while the real attention cost is ``S ** 2``.
        # Summing over DP+CP therefore needs one factor of ``cp_size`` to
        # restore the per-sequence square. Input tokens need no correction
        # because the slices add back up to ``S``.
        global_input_tokens = self._reduce(local_input_tokens, op="sum")
        global_seq_len_sq = self._reduce(local_seq_len_sq, op="sum") * cp_size
        self._local_step_tokens = None
        self._local_step_input_tokens = None
        self._local_step_seq_len_sq = None
        self._local_step_samples = 0
        self._consumed_tokens += global_tokens
        self._consumed_samples += global_samples

        train_metrics = {
            "training/total_loss": self._reduce(self._scalar(loss, "total_loss"), op="mean"),
            "training/grad_norm": self._reduce(self._scalar(grad_norm, "grad_norm"), op="mean"),
            "training/lr": self._current_lr(),
        }
        for name, value in sorted((loss_dict or {}).items()):
            if name in self._local_mean_metrics:
                total, count = self._local_mean_metrics[name]
                value = total / count
            metric_name = name if name.startswith("training/") else f"training/{name}"
            train_metrics[metric_name] = self._reduce(self._scalar(value, name), op="mean")
        self._local_mean_metrics.clear()
        # These values already have the optimizer step's denominator and reduction domain.
        train_metrics.update(getattr(self.trainer, "step_global_metrics", {}))

        tokens_per_second = global_tokens / global_step_time if global_step_time > 0 else 0.0
        env_metrics = {
            **train_metrics,
            "performance/step_time": global_step_time,
            "performance/tokens_per_second": tokens_per_second,
            "data/step_tokens": float(global_tokens),
            "data/consumed_tokens": float(self._consumed_tokens),
            "data/step_samples": float(global_samples),
            "data/consumed_samples": float(self._consumed_samples),
            **self._memory_metrics(),
        }

        monitor = getattr(self.trainer, "monitor", None)
        if self._flops_estimator is not None and global_input_tokens > 0:
            work = self._flops_estimator.estimate(global_input_tokens, global_seq_len_sq)
            if work and global_step_time > 0:
                env_metrics["performance/tflops_per_device"] = (
                    sum(work.values()) / (global_step_time * get_world_size_safe()) / 1e12
                )
            if monitor is not None and monitor.enabled:
                monitor.record_flops(work, self._flops_estimator.missing)

        if monitor is not None and monitor.enabled:
            env_metrics["data/step_input_tokens"] = global_input_tokens
            env_metrics["performance/input_tokens_per_second"] = (
                global_input_tokens / global_step_time if global_step_time > 0 else 0.0
            )
            env_metrics.update(monitor.end_step())
        self.trainer.step_train_metrics = train_metrics
        self.trainer.step_env_metrics = env_metrics
