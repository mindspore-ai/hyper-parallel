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
"""Measure native SuperFlickr VLM optimizer steps and an optional separate profiler window."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch_npu

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import EPMegaGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.runtime import close_module_runtimes
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


class BenchmarkTrainer(VLMTrainer):
    """Keep the native model, loader, gradient accumulation and optimizer path."""

    def on_train_begin(self) -> None:
        """Record environment and validate the actual wrapped expert count."""
        super().on_train_begin()
        self.output = Path(os.environ["MOONEP_RESULT_DIR"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.rank = dist.get_rank()
        self.profile_step = int(os.environ.get("MOONEP_PROFILE_STEP", "-1"))
        self.profile_micro = int(os.environ.get("MOONEP_PROFILE_MICRO", "1"))
        if not 1 <= self.profile_micro <= self.base.num_micro_batches:
            raise ValueError("MOONEP_PROFILE_MICRO must name a microbatch starting from 1")
        self.measure_phases = self.profile_step < 0 or os.getenv("MOONEP_MEASURE_PHASES") == "1"
        self.current = 0
        self.samples = []
        self.experts = [module for module in self.base.model.modules()
                        if isinstance(module, (MoonEPGroupedExperts, EPMegaGroupedExperts))]
        if not self.experts or self.base.num_micro_batches < 1:
            raise RuntimeError(f"Unexpected geometry {len(self.experts)} experts, {self.base.num_micro_batches} batches")
        if not self.rank:
            print("VLM experts", type(self.experts[0]).__name__, self.experts[0].config, flush=True)

    def _record_boundary(self) -> None:
        if self.measure_phases:
            event = torch.npu.Event(enable_timing=True)
            event.record(torch.npu.current_stream())
            self.boundaries.append(event)

    def on_micro_step_end(self, loss_dict: dict[str, torch.Tensor]) -> None:
        """Mark completion on the current stream without synchronizing the host."""
        self._record_boundary()
        super().on_micro_step_end(loss_dict)

    def on_micro_step_begin(self, micro_batch: dict[str, Any]) -> None:
        """Observe batch readiness without introducing additional device fences."""
        self.wait_ms += (time.perf_counter() - self.fetch_start) * 1000
        if self.current == 1 and not self.rank:
            print("VLM batch", {k: list(v.shape) for k, v in micro_batch.items()
                                if isinstance(v, torch.Tensor)}, flush=True)
        super().on_micro_step_begin(micro_batch)
        self._record_boundary()

    @contextmanager
    def _time_backward(self, original):
        with original:
            self._record_boundary()
            try:
                yield
            finally:
                self._record_boundary()

    def forward_backward_step(self, data_iterator: Any) -> tuple:
        """Time the existing backward context without globally patching autograd."""
        previous = self.base.model_bwd_context
        if self.measure_phases:
            self.base.model_bwd_context = self._time_backward(previous)
        try:
            return self._profile_microbatch(data_iterator)
        finally:
            self.base.model_bwd_context = previous

    def _profile_microbatch(self, data_iterator: Any) -> tuple:
        """Profile exactly one complete microbatch including recomputation."""
        profile = self.current == self.profile_step and self.micro + 1 == self.profile_micro
        self.micro += 1
        self.fetch_start = time.perf_counter()
        if not profile:
            return super().forward_backward_step(data_iterator)
        directory = self.output / "profile"
        directory.mkdir(exist_ok=True)
        prof = torch_npu.profiler
        activity = [prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]
        adapter = prof.profile(activities=activity,
                               experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1),
                               on_trace_ready=prof.tensorboard_trace_handler(str(directory)))
        joint = os.environ.get("MOONEP_INTERNAL", "1") == "1" and any(
            isinstance(module, EPMegaGroupedExperts) or module.execution_backend == "megamoe_managed"
            for module in self.experts
        )
        diagnostic = nullcontext()
        if joint:
            from hyper_multicore.diagnostics import profiler as internal

            diagnostic = internal.profile(detailed_task_names=True, max_pending_calls=64,
                                          capture_mode="task_unfenced")
        with adapter as outer:
            with diagnostic as capture:
                result = super().forward_backward_step(data_iterator)
                torch.npu.synchronize()
            outer.step()
        if joint and (os.getenv("MOONEP_INTERNAL_ALL_RANKS") == "1" or self.rank in (0, 4)):
            capture.export_chrome_trace(directory / f"internal{self.rank}.json")
        dist.barrier()
        return result

    def train_step(self, data_iterator: Any) -> dict:
        """Record completed steps on every rank, including input transfer and optimizer."""
        self.current += 1
        self.micro = 0
        self.wait_ms = 0.
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        self.boundaries = []
        start = time.perf_counter()
        self._record_boundary()
        metrics = super().train_step(data_iterator)
        self._record_boundary()
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        row = dict(step=self.current, ms=elapsed, fetch_ms=self.wait_ms, profiled=self.current == self.profile_step,
                   peak_bytes=torch.npu.max_memory_allocated(), **metrics)
        if self.measure_phases:
            # Intervals include host submission gaps and stream dependencies.
            elapsed_ms = [left.elapsed_time(right) for left, right in zip(self.boundaries, self.boundaries[1:])]
            if len(elapsed_ms) != 4 * self.micro + 1:
                raise RuntimeError("Per-microbatch timing needs one eager backward context per microbatch")
            phases = [dict(input_or_gap_ms=gap, forward_ms=fwd, backward_ms=bwd, post_backward_ms=post)
                      for gap, fwd, bwd, post in (elapsed_ms[i:i+4] for i in range(0, len(elapsed_ms)-1, 4))]
            row.update(input_and_gap_ms=sum(elapsed_ms[:-1:4]),
                       forward_backward_ms=sum(elapsed_ms[:-1]) - sum(elapsed_ms[:-1:4]),
                       tail_ms=elapsed_ms[-1], microbatches=phases)
        self.samples.append(row)
        if not self.rank:
            print("FULL_STEP", json.dumps(row), flush=True)
        return metrics

    def on_train_end(self) -> None:
        """Persist rank-local timings before the trainer destroys process groups."""
        super().on_train_end()
        (self.output / f"rank{self.rank}.json").write_text(json.dumps(self.samples, indent=2))
        close_module_runtimes(self.base.model)


if __name__ == "__main__":
    BenchmarkTrainer(parse_training_args()).train()
