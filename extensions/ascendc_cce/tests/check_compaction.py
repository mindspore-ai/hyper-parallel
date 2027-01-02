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
"""Validate SFT row selection, cache padding and dX scatter against an explicit BF16 projection."""

import torch
from torch.nn import functional as F

from ascendc_cce import cut_cross_entropy


def check(hidden: int, active: int, compact: bool, suffix: bool = False) -> None:
    """Compare all cache policies with a signed gradient and a nondefault ignore index."""
    batch, seq, vocab = 2, 1281, 12289
    torch.manual_seed(991 + hidden + active)
    x = torch.randn(batch, seq, hidden, device="npu", dtype=torch.bfloat16).requires_grad_()
    w = torch.randn(vocab, hidden, device=x.device, dtype=x.dtype).mul_(hidden**-0.5).requires_grad_()
    y = torch.randint(vocab, (batch, seq), device=x.device)
    order = torch.arange(batch * seq, device=x.device) if suffix else torch.randperm(batch * seq, device=x.device)
    ignored = order.view_as(y) < batch * seq - active
    y.masked_fill_(ignored, -7)
    g = torch.tensor(-0.375, device=x.device)
    logits = F.linear(x, w).flatten(0, 1).float()
    reference = F.cross_entropy(logits, y.flatten(), ignore_index=-7, reduction="sum")
    expected = torch.autograd.grad(reference, (x, w), g)
    del logits

    for budget, full in ((0, False), (64 << 20, False), (0, True)):
        loss = cut_cross_entropy(x, w, y, ignore_index=-7, cache_bytes=budget, store_logits=full)
        _, _, _, maxima, _, row_map, saved = loss.grad_fn.saved_tensors
        assert (row_map is not None) == compact
        assert maxima.numel() == (active if compact else batch * seq)
        if active and (full or budget):
            assert saved is not None
            assert saved.nbytes <= budget if budget else saved.size(1) == (vocab + 127) // 128
        else:
            assert saved is None
        actual = torch.autograd.grad(loss, (x, w), g)
        torch.testing.assert_close(loss, reference, atol=0, rtol=1e-5)
        assert torch.count_nonzero(actual[0][ignored]).item() == 0
        for got, want in zip(actual, expected, strict=True):
            diff = torch.linalg.vector_norm(got.float() - want.float())
            assert diff <= 1e-2 * torch.linalg.vector_norm(want.float())


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    check(4097, 1331, True)
    check(9216, 512, True, suffix=True)
    check(16385, 1579, True)
    check(8209, 0, True)
    check(8209, 1, True)
    check(8209, 2400, False)
    check(513, 1024, False)
    print("21 compaction and cache checks passed")
