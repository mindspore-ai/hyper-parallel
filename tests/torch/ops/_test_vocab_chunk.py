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
"""End-to-end HCCL checks for vocabulary-parallel linear cross-entropy."""
import importlib.util
import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from hyper_parallel import init_device_mesh
from hyper_parallel.components.ops import CCEConfig, VocabParallel, chunked_cross_entropy, ops
from tests.torch.utils import init_dist


def _check(mesh, rank, mode, sp, sparse):
    plan = VocabParallel.from_mesh(mesh, 32769, sp)
    generator = torch.Generator().manual_seed(345)
    x = torch.randn(2, 512, 128, generator=generator).bfloat16().npu().requires_grad_()
    w = (torch.randn(plan.vocab_size, 128, generator=generator) / math.sqrt(128)).bfloat16().npu().requires_grad_()
    y = torch.randint(plan.vocab_size, (2, 512), generator=generator)
    if sparse == "first":
        y[:, 97:] = -100  # Multiple windows from the first sequence rank.
        y[:, :97] = plan.vocab_size - 1
    elif sparse == "mixed":
        y[:, 11:-17] = -100
    elif sparse:
        y[:, :-17] = -100
        y[:, -17:] = 0  # The second rank owns no labels but still contributes to the normalization.
    else:
        y[:, -1] = plan.vocab_size - 1
    y = y.npu()
    scale = x.new_tensor(-0.375, dtype=torch.float32)
    reference = F.cross_entropy(x.flatten(0, 1).float() @ w.float().t(), y.flatten(), reduction="sum")
    dx, dw = torch.autograd.grad(reference, (x, w), scale)
    span = slice(plan.start, plan.stop)
    part = slice(rank * 256, (rank + 1) * 256) if sp else slice(None)
    local_x = x[:, part].detach().contiguous().requires_grad_()
    local_w = w[span].detach().requires_grad_()
    backend = "native" if mode == "native" else "ascendc"
    ops.set_backends({"chunked_cross_entropy": backend}, cce=CCEConfig(cache=mode if mode != "native" else "recompute"))
    loss = chunked_cross_entropy(local_x, y, local_w, chunk_size=81, vocab_parallel=plan)
    replay = bool(sp and sparse and mode != "native")
    gx, gw = torch.autograd.grad(loss, (local_x, local_w), scale, retain_graph=replay)
    if replay:
        gradients = torch.autograd.grad(loss, (local_x, local_w), -scale)
        for actual, first in zip(gradients, (gx, gw), strict=True):
            torch.testing.assert_close(actual, -first, rtol=0, atol=0)
    torch.testing.assert_close(loss, reference, rtol=3e-4, atol=1e-5)
    for actual, expected in ((gx, dx[:, part]), (gw, dw[span])):
        delta = (actual.float() - expected.float()).norm()
        assert delta <= 0.015 * expected.float().norm().clamp_min(1e-8)
    assert torch.count_nonzero(gx[y[:, part] == -100]).item() == 0


def test_vocab_chunk():
    """Cover uneven vocabulary, multiple SP windows, off-rank targets and the last vocabulary ID."""
    rank, _ = init_dist()
    mesh = init_device_mesh(device_type="npu", mesh_shape=(2,), mesh_dim_names=("tp",))
    backends, config = ops.get_backends(), ops.get_cce_config()
    try:
        modes = ["native"]
        if importlib.util.find_spec("ascendc_cce") is not None:
            modes.extend(["recompute", "16MiB", "full"])
        for mode in modes:
            for sp in (False, True):
                for sparse in (False, True):
                    _check(mesh, rank, mode, sp, sparse)
            if mode != "native":
                for pattern in ("first", "mixed"):
                    _check(mesh, rank, mode, True, pattern)
    finally:
        ops.set_backends(backends, cce=config)
        dist.destroy_process_group()
