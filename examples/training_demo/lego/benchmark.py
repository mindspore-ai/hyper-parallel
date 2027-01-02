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
"""Measure a VLM recipe on Ascend with either LEGO or the same encoder layout without staging."""

import argparse
import json
import math
import os
import statistics
import time
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.mesh import ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


def _sweep_order(widths: list[int], warmup: int, steps: int) -> list[int]:
    """Give each candidate warmup and balance early/late positions in each measured block."""
    if not widths or len(set(widths)) != len(widths) or any(width <= 0 for width in widths):
        raise ValueError("Vision group sizes must be distinct positive integers")
    if warmup < len(widths) or steps <= warmup or (steps - warmup) % (2 * len(widths)):
        raise ValueError("Warm each width at least once and measure a multiple of twice the candidate count")
    order = [widths[index % len(widths)] for index in range(warmup)]
    for block in range((steps - warmup) // (2 * len(widths))):
        start = block % len(widths)
        forward = widths[start:] + widths[:start]
        order.extend(forward + forward[::-1])
    return order


class TimedTrainer(VLMTrainer):
    """Keep trainer behavior and measure synchronized optimizer updates including data loading."""

    def __init__(self, config: TrainerConfig, warmup: int) -> None:
        """Record step timing and optional per-group memory peaks after warmup."""
        self.warmup = warmup
        self.peak_gib = 0.0
        self.durations: list[float] = []
        self.order: list[int] = []
        self.candidates: dict[int, LegoConfig] = {}
        self.peaks: dict[int, float] = {}
        super().__init__(config)

    def sweep_vision(self, widths: list[int]) -> None:
        """Validate all plans before the first collective and keep the audio grouping unchanged."""
        runtime = self.lego_runtime
        self.order = _sweep_order(widths, self.warmup, self.base.config.training.max_steps)
        initial = runtime.config
        try:
            for width in widths:
                candidate = replace(initial, group_size={**initial.group_size, "vision": width})
                runtime.config = candidate
                runtime.plan(self.base.num_micro_batches)
                self.candidates[width] = candidate
        finally:
            runtime.config = initial

    def sweep_results(self) -> list[dict]:
        """Rank measured settings by mean step time with peak allocated memory as tie breaker."""
        results = []
        for width in self.candidates:
            times = [seconds for size, seconds in zip(self.order[self.warmup:], self.durations, strict=True)
                     if size == width]
            results.append({
                "vision": width,
                "mean_ms": statistics.mean(times) * 1000,
                "median_ms": statistics.median(times) * 1000,
                "peak_allocated_gib": self.peaks[width],
            })
        return sorted(results, key=lambda item: (item["mean_ms"], item["peak_allocated_gib"]))

    def train_step(self, data_iterator: Any) -> dict[str, float]:
        """Record the slowest rank's time and peak allocated bytes across ranks."""
        step = self.base.state.global_step
        if self.order:
            width = self.order[step]
            self.lego_runtime.config = self.candidates[width]
        if self.order or step == self.warmup:
            torch.npu.reset_peak_memory_stats()
        torch.npu.synchronize()
        dist.barrier()
        start = time.perf_counter()
        metrics = super().train_step(data_iterator)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.npu.max_memory_allocated() / 2**30
        invalid = any(not math.isfinite(float(metrics[key])) for key in ("loss", "grad_norm"))
        sample = torch.tensor([elapsed, peak, float(invalid)], device=self.base.device)
        dist.all_reduce(sample, op=dist.ReduceOp.MAX)
        seconds, self.peak_gib, invalid = sample.tolist()
        if invalid:
            raise RuntimeError(f"Non-finite training metrics at step {step + 1}")
        if step >= self.warmup:
            self.durations.append(seconds)
            if self.order:
                self.peaks[width] = max(self.peaks.get(width, 0.0), self.peak_gib)
        if self.base.global_rank == 0:
            sample_info = {"step": step + 1, "seconds": seconds, **metrics}
            if self.order:
                sample_info["vision"] = width
            print("LEGO_STEP", json.dumps(sample_info), flush=True)
        return metrics


def main() -> None:
    """Run one benchmark arm per torchrun so model, data and optimizer start afresh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vision-groups", nargs="+", type=int, help="Alternate candidate vision widths, e.g. 1 2 4.")
    mode.add_argument("--baseline", action="store_true", help="Keep Encoder Parallel and disable LEGO.")
    parser.add_argument("--warmup", type=int, default=4)
    args, overrides = parser.parse_known_args()
    config = load_training_config(args.recipe, overrides)
    if "WORLD_SIZE" not in os.environ:
        parser.error("Start the benchmark with torchrun on Ascend devices")
    world_size = int(os.environ["WORLD_SIZE"])
    resolve_parallel_layout(ParallelTopologySpec.from_config(config), world_size)
    if not config.accelerator.encoder_parallel.enabled or not config.lego or config.lego.schedule == "monolithic":
        parser.error("Expected a staged LEGO recipe with Encoder Parallel")
    if not config.training.max_steps or not 0 <= args.warmup < config.training.max_steps:
        parser.error("Warmup must leave at least one measured update")
    if args.baseline:
        config = replace(config, lego=None)
    trainer = TimedTrainer(config, args.warmup)
    if args.vision_groups:
        trainer.sweep_vision(args.vision_groups)
    trainer.train()
    samples = trainer.durations
    if len(samples) != config.training.max_steps - args.warmup:
        raise RuntimeError("Incomplete run. Supply enough data for all configured steps.")
    if trainer.base.global_rank == 0:
        if args.vision_groups:
            results = trainer.sweep_results()
            print("LEGO_SWEEP", json.dumps({
                "recipe": args.recipe,
                "candidates": results,
                "recommended_vision": results[0]["vision"],
            }), flush=True)
            return
        print("LEGO_RESULT", json.dumps({
            "recipe": args.recipe,
            "schedule": "monolithic" if args.baseline else config.lego.schedule,
            "group_size": {} if args.baseline else config.lego.group_size,
            "world_size": world_size,
            "warmup": args.warmup,
            "steps": len(samples),
            "global_batch_size": config.training.global_batch_size,
            "mean_ms": statistics.mean(samples) * 1000,
            "median_ms": statistics.median(samples) * 1000,
            "samples_per_second": config.training.global_batch_size / statistics.mean(samples),
            "peak_allocated_gib": trainer.peak_gib,
        }), flush=True)


if __name__ == "__main__":
    main()
