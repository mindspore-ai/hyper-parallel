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
"""Distributed CPU/Gloo coverage for external producer-defined steps."""

from contextlib import closing
from datetime import timedelta
from itertools import product
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from hyper_parallel.data.distributed import (
    DistributedDatasetConfig, SampleMetadata, VisionBalanceConfig, VisionStep, WorkloadCost,
    build_distributed_dataloader,
    build_local_balancing_dataloader,
)


def _gather(value):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def _run_local_steps(source_api: str, broadcast_plan: bool, use_data_process: bool = True) -> list:
    """Exercise the shared codec through locality-scoped moved and retained steps."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",))
    steps = [
        [[{"id": step * world_size * 2 + rank * 2 + ordinal,
           "cost": 9 if step == 0 and rank in (0, 2) else 1} for ordinal in range(2)]]
        for step in range(2)
    ]
    config = DistributedDatasetConfig(
        seq_len=10, local_batch_size=1, communication_backend="gloo", balance_group_size=2,
        broadcast_plan=broadcast_plan, use_data_process=use_data_process,
    )

    def metadata_fn(sample: dict) -> SampleMetadata:
        """Return a fixed footprint with deliberately skewed per-sample costs.

        Args:
            sample: Raw sample carrying its synthetic cost.
        """
        return SampleMetadata(5, cost=WorkloadCost(llm=sample["cost"]))

    options = {"cost_model": lambda metadata: metadata.cost, "device": "cpu"}
    if source_api == "source":
        loader = build_distributed_dataloader(
            None, mesh, config, external_step_source=steps, metadata_fn=metadata_fn,
            pack_fn=lambda samples, _seq_len: tuple(samples), collate_fn=tuple, **options,
        )
    else:
        loader = build_local_balancing_dataloader(
            steps, mesh, config, metadata_fn=metadata_fn,
            pack_fn=lambda samples, _seq_len: tuple(samples), collate_fn=tuple, **options,
        )
    try:
        expected_group = (0, 1) if rank < 2 else (2, 3)
        assert loader.group_ranks == expected_group, (rank, loader.group_ranks)
        delivered = []
        for step, batch in enumerate(loader):
            outputs = _gather(batch)
            actual = sorted(sample["id"] for output in outputs for packing_bin in output for sample in packing_bin)
            expected = list(range(step * world_size * 2, (step + 1) * world_size * 2))
            assert actual == expected, f"Local balancing changed membership: {actual} != {expected}"
            assert all(len(output) == 1 and len(output[0]) == 2 for output in outputs), outputs
            stats = dict(loader.last_balance_stats)
            all_stats = _gather(stats)
            assert all_stats[0] == all_stats[1] and all_stats[2] == all_stats[3], (
                f"Group statistics differ: stats={all_stats}"
            )
            moved = stats["moved_samples"]
            assert (moved > 0) == (step == 0), f"Unexpected movement at step {step}: {moved}"
            delivered.append((batch, stats))
        assert len(delivered) == 2, f"Expected both source steps before exhaustion, got {len(delivered)}"
    finally:
        loader.close()
    return delivered


def test_dynamic_packing_dp4_gloo() -> None:
    """Run producer-defined steps through all node-local source entry points."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        for source_api in ("source", "local"):
            baseline = _run_local_steps(source_api, broadcast_plan=True)
            independent = _run_local_steps(source_api, broadcast_plan=False)
            assert independent == baseline, (
                f"Broadcast mode changed batches/stats: actual={independent}, expected={baseline}"
            )
            inline = _run_local_steps(source_api, broadcast_plan=True, use_data_process=False)
            assert inline == baseline, f"In-process batches/stats differ: actual={inline}, expected={baseline}"
    finally:
        dist.destroy_process_group()


def _sample(index: int) -> dict:
    """Keep four real images on one reader and none on its peer."""
    tags = ((1, 2, 3), (4,), (), ())[index]
    sample = {"id": index, "tokens": torch.tensor([index]), "tags": tags}
    if tags:
        grids = torch.tensor([[1, 2, 4 if tag % 2 else 2] for tag in tags])
        pixels = torch.tensor(tags, dtype=torch.float32).repeat_interleave(grids.prod(1))
        sample["pixel_values"] = pixels.view(-1, 1)
        sample["image_grid_thw"] = grids
    return sample


def _metadata(sample: dict) -> SampleMetadata:
    """The two expensive decoder samples begin on rank zero."""
    return SampleMetadata(1, cost=WorkloadCost(llm=9 if sample["id"] < 2 else 1))


def _check_features(step: VisionStep, rank: int) -> None:
    """Verify item order and autograd against per-image reference values."""
    vision, = step.vision
    rows = vision.pixel_values.reshape(-1, 4).mean(1, keepdim=True).requires_grad_()
    assert rows.shape == (3, 1), f"expected three merged rows per encoder, got {rows.shape}"
    expected = [tag for sample in step.batch[0] for tag in sample["tags"] for _ in range(1 + tag % 2)]
    restored = vision.route.restore(rows, dist.group.WORLD)
    torch.testing.assert_close(restored, torch.tensor(expected, dtype=rows.dtype).view(-1, 1))
    # Even a decoder with no images participates in backward via its empty output.
    restored.square().sum().backward()
    torch.testing.assert_close(rows.grad, 2 * rows.detach())
    assert vision.route.rank == rank, f"route rank {vision.route.rank} differs from {rank}"


def _run_vision_step(mesh, llm: bool, vision: bool, background: bool) -> None:
    """Test independent controls, direct routing and the original return type."""
    rank = dist.get_rank()
    samples = [_sample(rank * 2 + i) for i in range(2)]
    config = DistributedDatasetConfig(
        seq_len=2, local_batch_size=1, balance_group_size=2, communication_backend="gloo",
        use_data_process=background, balance_llm=llm, vision_balance=VisionBalanceConfig() if vision else None,
    )
    with closing(build_distributed_dataloader(
            None, mesh, config, external_step_source=[[samples]], metadata_fn=_metadata, device="cpu",
            cost_model=(lambda metadata: metadata.cost) if llm else None,
    )) as loader:
        with patch.object(loader._transport, "prepare_exchange", wraps=loader._transport.prepare_exchange) as exchange:
            step = next(loader)
            if not background:
                expected = int(llm or vision)
                assert exchange.call_count == expected, f"expected {expected} exchanges, got {exchange.call_count}"
        batch = step.batch if vision else step
        ids = [sample["id"] for sample in batch[0]]
        actual = _gather(ids)
        assert sorted(actual[0] + actual[1]) == [0, 1, 2, 3], f"wrong membership {actual}"
        expected_expensive = [1, 1] if llm else [2, 0]
        counts = [sum(index < 2 for index in group) for group in actual]
        assert counts == expected_expensive, f"expected {expected_expensive}, got {counts}"
        if vision:
            _check_features(step, rank)
            for sample in batch[0]:
                assert "pixel_values" not in sample, f"decoder received duplicate pixels for {sample['id']}"
        else:
            for sample in batch[0]:
                if sample["tags"]:
                    torch.testing.assert_close(sample["pixel_values"], _sample(sample["id"])["pixel_values"])


def test_independent_vision_gloo() -> None:
    """Return features to post-planning decoder owners in a pure DP training group."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        for llm, vision in product((False, True), repeat=2):
            _run_vision_step(mesh, llm, vision, background=False)
        _run_vision_step(mesh, True, True, background=True)
    finally:
        dist.destroy_process_group()
