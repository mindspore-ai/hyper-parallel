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
"""CPU-only TP workers for TextTrainer epoch boundaries."""

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

# Transformers probes torch_npu even on CPU runners without the HCCL runtime.
try:
    import torch_npu  # noqa: F401  # pylint: disable=unused-import
except ImportError:
    sys.modules["torch_npu"] = None

from hyper_parallel.data.batching.build_dataloader import FixedBatchDataLoader
from hyper_parallel.data.parallel import create_dataloader_parallel_context
from hyper_parallel.data.parallel.batch_parallel import TPBatchBroadcaster
from hyper_parallel.trainer.state import TrainerState
from hyper_parallel.trainer.text_trainer import TextTrainer
from tests.common.offline_trainer_plan import OfflineTrainerPlan


def _run_text_epoch(context, limit: int) -> tuple:
    """Run the native training loop with a real TP batch broadcast and a counting step."""
    loader = FixedBatchDataLoader(range(1, 5), batch_size=1) if context.build_on_rank() else None
    base = OfflineTrainerPlan.build(loader, limit, context)
    trainer = TextTrainer.__new__(TextTrainer)
    trainer.base = Mock(state=TrainerState(), train_dataloader=base.train_dataloader, train_iters=base.train_iters,
                        train_steps=base.train_steps, train_epochs=base.train_epochs,
                        train_steps_is_fallback=base.train_steps_is_fallback)
    broadcaster = TPBatchBroadcaster(context, base.device)
    samples = []

    def step(iterator):
        batch = None
        if iterator is not None:
            tokens = next(iterator).reshape(1, 1)
            batch = {"input_ids": tokens, "labels": tokens.clone()}
        samples.append(broadcaster.broadcast(batch)["input_ids"].item())
        trainer.base.state.global_step += 1

    trainer.train_step = step
    with (
        patch("hyper_parallel.trainer.text_trainer.memory_profiler"),
        patch("hyper_parallel.trainer.text_trainer.print_device_mem_info"),
        patch("hyper_parallel.trainer.text_trainer.synchronize"),
    ):
        trainer.train()
    return (samples, trainer.base.state.epoch, trainer.base.on_epoch_end.call_count,
            base.train_steps, base.train_steps_is_fallback, base.train_epochs)


def test_text_epoch_tp2_gloo() -> None:
    """Check the partial, exact and next-epoch boundaries of a source-only TP loader."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
        context = create_dataloader_parallel_context(
            SimpleNamespace(device_mesh=mesh, tp_size=2, tp_rank=dist.get_rank()), data_index_cache=False,
        )
        for limit, epoch, epochs in ((4, 1, 1), (3, 0, 1), (5, 1, 2)):
            results = [None] * dist.get_world_size()
            dist.all_gather_object(results, _run_text_epoch(context, limit))
            expected = ([1, 2, 3, 4, 1][:limit], epoch, epoch, 4, False, epochs)
            assert results == [expected, expected], f"TP progress at step {limit}: {results}"
    finally:
        dist.destroy_process_group()
