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
"""Local Gloo process replacement with a live donor and a separate uninterrupted reference."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hyper_parallel.core.optimizer.sinkhorn import Sinkhorn
from hyper_parallel.high_availability.recovery_state import ModelOptimizerState, TrainState
from hyper_parallel.high_availability.replica_transport import DeviceMetadataBank, ReplicaTransport
from tests.ut.high_availability.test_host_engram_recovery import _build_host_model, _step


class Cursor:
    """Provide a distinct consumed index on each input rank."""

    def __init__(self, index: int) -> None:
        self.index = index

    def state_dict(self) -> dict:
        """Record the next index."""
        return dict(index=self.index)

    def load_state_dict(self, state: dict) -> None:
        """Restore the mirrored index."""
        self.index = state["index"]


class TinyRun:
    """Exercise Host Engram, SparseAdam, AdamW, Sinkhorn and rank-owned metadata."""

    def __init__(self, rank: int, fresh: bool = False) -> None:
        torch.manual_seed(2026 if not fresh else 998)
        self.model, self.external, self.optimizer = _build_host_model(fp32_main=True)
        self.model.matrix = torch.nn.Parameter(torch.randn(3, 4))
        self.model.register_buffer("local_value", torch.tensor([rank if not fresh else -1]))
        self.sink = Sinkhorn([self.model.matrix])
        self.codec = ModelOptimizerState(self.model, [self.optimizer, self.sink])
        self.cursor = Cursor(100 * rank if not fresh else -100)
        self.progress = Cursor(0)
        self.train = TrainState(self.cursor, {"progress": self.progress})
        torch.manual_seed(rank + (41 if not fresh else 914))

    def update(self) -> None:
        """Advance all optimizers and the local input index."""
        self.loss = _step(self.model, self.external, self.optimizer)
        self.model.matrix.grad = torch.arange(12, dtype=torch.float32).reshape(3, 4) + self.progress.index
        self.matrix_grad = self.model.matrix.grad.detach().clone()
        self.sink.step()
        self.sink.zero_grad()
        self.model.local_value.add_(torch.randint(1, 100, (1,)))
        self.cursor.index += 1
        self.progress.index += 1

    def snapshot(self) -> dict:
        """Collect tensors and metadata for comparison with the uninterrupted run."""
        return {**{k: v.detach().clone() for k, v in self.codec.tensor_items()},
                "loss": self.loss.clone(), "matrix_grad": self.matrix_grad.clone(),
                "buffer": self.model.local_value.clone(), "rng": torch.get_rng_state(),
                "cursor": self.cursor.index, "step": self.progress.index,
                "sink_step": self.sink.param_groups[0]["step"]}


def connect(root: Path, stage: str, rank: int) -> None:
    """Create a fresh local rendezvous for each process generation."""
    dist.init_process_group("gloo", init_method=(root / stage).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))


def worker(root: Path, rank: int, replacement: bool, split: int, steps: int) -> None:
    """Mirror committed steps, discard the first process and repair its replacement."""
    device = torch.device("cpu")
    bank = DeviceMetadataBank(rank, device)
    if not replacement:
        connect(root, "before", rank)
        run = TinyRun(rank)
        channel = ReplicaTransport(dist.group.WORLD, bank, run.codec, device)
        for step in range(1, split + 1):
            run.update()
            train = run.train.capture()
            bank.put_snapshot(step, dict(rank_state=train["rank_state"], **run.codec.rank_state()),
                              train["replica_state"])
            channel.mirror_metadata(step)
        print("committed", rank, os.getpid(), run.progress.index, flush=True)
        dist.barrier()
        dist.destroy_process_group()
        if rank == 0:
            return
    connect(root, "after", rank)
    if replacement:
        run = TinyRun(rank, fresh=True)
    channel = ReplicaTransport(dist.group.WORLD, bank, run.codec, device)
    with torch.no_grad():
        if rank == 1:
            channel.send(0, split)
        else:
            channel.receive(1, split)
    run.external.reset_after_recovery()
    saved = bank.get_rank_metadata(rank, split)
    run.codec.restore_model_state(saved["buffers"], saved["extra"])
    run.train.restore(saved["rank_state"], bank.get_replica_state(split))
    run.train.restore_pending_rng()
    # This CPU fixture is deliberately small. Retain each resumed step so a
    # transient mismatch cannot be hidden by equal terminal snapshots.
    resumed = []
    for _ in range(split, steps):
        run.update()
        resumed.append(run.snapshot())
    dist.destroy_process_group()
    ref = TinyRun(rank)
    for _ in range(split):
        ref.update()
    for index, result in enumerate(resumed, start=split + 1):
        ref.update()
        expected = ref.snapshot()
        if result.keys() != expected.keys():
            raise AssertionError(f"Different state keys at step {index} on rank {rank}")
        for key, value in result.items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=f"rank={rank} step={index} {key}")
    print("PASS", rank, os.getpid(), "steps", split + 1, steps, "exact", len(resumed[0]), "entries", flush=True)


def main() -> None:
    """Start the replacement only after the original receiver has exited."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if not 0 < args.split < args.steps or args.timeout <= 0:
        parser.error("Require 0 < split < steps and a positive timeout")
    ctx = mp.get_context("fork")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        donor = ctx.Process(target=worker, args=(root, 1, False, args.split, args.steps))
        old = ctx.Process(target=worker, args=(root, 0, False, args.split, args.steps))
        new = ctx.Process(target=worker, args=(root, 0, True, args.split, args.steps))
        donor.start()
        old.start()
        old.join(args.timeout)
        assert old.exitcode == 0 and donor.is_alive()
        new.start()
        assert new.pid != old.pid
        for process in (donor, new):
            process.join(args.timeout)
            assert process.exitcode == 0


if __name__ == "__main__":
    main()
