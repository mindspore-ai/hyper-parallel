# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Test the full linear CE objective with different labels on every VP peer."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from hyper_parallel.components.losses.vp_head import vp_head_loss
from hyper_parallel.distributed.vocab_parallel import VocabPartition


def test_vp_head_loss_gloo() -> None:
    """Check multiple windows, arbitrary source scales, ignored rows and a padded vocabulary."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        rank = dist.get_rank()
        part = VocabPartition(31, 32, 2, rank, dist.group.WORLD)
        generator = torch.Generator().manual_seed(732)
        inputs = torch.randn(2, 2, 9, 7, generator=generator, requires_grad=True)
        weight = torch.randn(32, 7, generator=generator, requires_grad=True)
        start = part.global_row_start
        shard = slice(start, start + part.rows_per_owner)
        x = inputs[rank].detach().requires_grad_()
        w = weight[shard].detach().requires_grad_()
        for counts in ((18, 18), (13, 4), (0, 16), (0, 0)):
            labels = torch.randint(31, (2, 2, 9), generator=generator)
            for source, count in enumerate(counts):
                labels[source].flatten()[count:] = -100
            scores = inputs @ weight[:31].t()
            losses = torch.nn.functional.cross_entropy(
                scores.reshape(-1, 31), labels.flatten(), reduction="none",
            ).view(2, -1).sum(1)
            scales = torch.tensor([0.125, 0.75])
            dx, dw = torch.autograd.grad(losses @ scales, (inputs, weight))
            loss = vp_head_loss(x, w, labels[rank], part, chunk_size=7)
            gx, gw = torch.autograd.grad(loss * scales[rank], (x, w))
            torch.testing.assert_close(loss, losses[rank])
            torch.testing.assert_close(gx, dx[rank])
            torch.testing.assert_close(gw, dw[shard])

        if rank == 0:
            labels[0, 0, 0] = 31
        with pytest.raises(ValueError, match="logical vocabulary"):
            vp_head_loss(x, w, labels[rank], part)
    finally:
        dist.destroy_process_group()
