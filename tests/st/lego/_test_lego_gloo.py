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
"""Distributed producer/consumer gradients through variable sized transfers."""

import torch
import torch.distributed as dist

from hyper_parallel.distributed.ragged_collectives import ragged_all_to_all
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage


def test_routed_step():
    """Rank zero sends two rows. Rank one sends one, leaving a zero-size slice."""
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        counts = ([0, 2], [1, 0])
        incoming = [row[rank] for row in counts]
        rows = sum(counts[rank])
        x = torch.arange(rows, dtype=torch.float32).view(-1, 1).requires_grad_()
        scale = torch.tensor(3., requires_grad=True)

        def _stage(_batches, _inputs):
            output = ragged_all_to_all(x * scale, counts[rank], incoming, dist.group.WORLD)
            return [{"routed": part} for part in output.split(incoming)]

        def _decode(_index, features):
            received = features["sensor"]["routed"]
            (received.sum() * (rank + 1)).backward()
            return received.detach()

        adapter = LegoAdapter((LegoStage("sensor", _stage),), lambda batch, features: dict(batch, **features))
        runtime = LegoRuntime(adapter, LegoConfig("grouped_encoder", {"sensor": 2}))
        received = runtime.run_window([{}, {}], _decode, rank=rank)
        torch.testing.assert_close(torch.cat(received).flatten(), torch.arange(sum(incoming)) * 3.)
        torch.testing.assert_close(x.grad, torch.full_like(x, 3. * (2 - rank)))
        torch.testing.assert_close(scale.grad, x.detach().sum() * (2 - rank))
    finally:
        dist.destroy_process_group()
