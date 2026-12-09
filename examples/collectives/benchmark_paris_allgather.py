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
"""Measure the HCCL AllGather paths used by HyperParallel FSDP."""
import argparse
import csv
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import torch
import torch.distributed as dist
from torch_npu import npu

from hyper_parallel.core.fully_shard.paris_allgather import all_gather_into_tensor


_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def _gather(output: torch.Tensor, input_tensor: torch.Tensor, async_op: bool) -> None:
    work = all_gather_into_tensor(output, input_tensor, async_op=async_op)
    if work is not None:
        work.wait()


def _verify(output: torch.Tensor, positions: torch.Tensor) -> None:
    rows = output.view(-1, positions.numel())
    failure = torch.zeros(1, dtype=torch.int32, device=output.device)
    # Check every element while keeping the reference to at most four rank rows.
    for start in range(0, rows.size(0), 4):
        stop = min(start + 4, rows.size(0))
        ranks = torch.arange(start, stop, device=output.device, dtype=torch.float32)
        expected = (ranks[:, None] * 256 + positions).to(output.dtype)
        failure |= (rows[start:stop] != expected).any().to(torch.int32)
    dist.all_reduce(failure, op=dist.ReduceOp.MAX)
    if failure.item():
        raise ValueError("AllGather output differs from the expected rank-ordered shards.")


def _measure(size_kib: int, args: argparse.Namespace, device: torch.device) -> list[float]:
    dtype = _DTYPES[args.dtype]
    numel = size_kib * 1024 // (torch.finfo(dtype).bits // 8)
    positions = torch.arange(numel, dtype=torch.int32, device=device).remainder_(128).to(torch.float32)
    input_tensor = (positions + 256 * dist.get_rank()).to(dtype)
    output = torch.empty(dist.get_world_size() * numel, device=device, dtype=dtype)

    for _ in range(args.warmup):
        _gather(output, input_tensor, async_op=not args.sync)
    _verify(output, positions)

    samples = []
    for _ in range(args.iters):
        dist.barrier()
        npu.synchronize()
        start = perf_counter_ns()
        _gather(output, input_tensor, async_op=not args.sync)
        npu.synchronize()
        samples.append((perf_counter_ns() - start) / 1e6)

    worst_rank_ms = torch.tensor(samples, device=device, dtype=torch.float32)
    dist.reduce(worst_rank_ms, dst=0, op=dist.ReduceOp.MAX)
    return worst_rank_ms.tolist() if dist.get_rank() == 0 else []


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes-kib", nargs="+", type=int, default=[256, 1024, 4096], help="Input KiB per rank.")
    parser.add_argument("--dtype", choices=_DTYPES, default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--sync", action="store_true", help="Use synchronous collectives (default: async and wait).")
    parser.add_argument("--output", type=Path, default=Path("paris_allgather.csv"))
    args = parser.parse_args()
    if min(*args.sizes_kib, args.warmup, args.iters) <= 0:
        parser.error("Sizes, warmup and iterations must be positive.")
    return args


def main() -> None:
    """Run the benchmark under torchrun and write one CSV on rank zero."""
    args = _parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    ranks_per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    npu.set_device(local_rank)
    device = torch.device("npu", local_rank)
    dist.init_process_group("hccl")
    try:
        world_size = dist.get_world_size()
        if args.dtype == "bfloat16" and world_size > 256:
            raise ValueError("Use --dtype float32 above 256 ranks so rank identifiers remain distinct.")
        results = []
        for size_kib in args.sizes_kib:
            samples = _measure(size_kib, args, device)
            if samples:
                results.append([world_size, ranks_per_node, args.dtype, not args.sync, size_kib,
                                mean(samples), median(samples)])

        if dist.get_rank() == 0:
            with args.output.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["world_size", "ranks_per_node", "dtype", "async_op", "size_kib",
                                 "mean_max_ms", "median_max_ms"])
                writer.writerows(results)
            print(f"Wrote {args.output}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
