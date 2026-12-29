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
"""Compare staged CCE against a complete PyTorch projection and cross entropy on 910B."""

import torch
from ascendc_cce import cut_cross_entropy
from torch.nn import functional as F

CASES = (
    (1, 257, 2111, 12289),    # One row beyond the first tile, short UB transfers.
    (2, 129, 16401, 12031),   # A second UB piece and per-sample padding.
    (1, 977, 19696, 51007),   # Previously excluded by the token threshold.
    (2, 411, 18768, 19569),   # Repartitioned weight window.
    (1, 1985, 20129, 9817),   # Odd stride and no complete cached slab.
    (1, 1537, 32769, 13197),  # One element in the third UB piece.
    (1, 785, 17869, 17451),   # Both sequence and vocabulary tails.
    (1, 1025, 4096, 16384),   # Aligned hidden width control.
    (1, 1024, 13312, 222223),  # More than 64 column splits and a short last panel.
    (1, 1280, 8192, 196609),   # One valid column in the last panel.
)


def check_accumulation() -> None:
    """Distinguish FP32 sums from rounding each token chunk or vocabulary slab to BF16."""
    tokens, hidden, vocab = 4096, 256, 131072
    chunk, slab = 128, 5120
    x = torch.zeros(1, tokens, hidden, dtype=torch.bfloat16, device="npu")
    w = torch.zeros(vocab, hidden, dtype=x.dtype, device=x.device)
    # Disjoint input channels give zero logits and exactly representable 1/V.
    # After the large first contribution, successive BF16 adds would lose
    # the small terms and give dW=0.5 and dX=20 for the selected elements.
    x[:, :, 0] = 1
    x[:, :chunk, 0] = 512
    w[:, 1] = 1
    w[:slab, 1] = 512
    w[-1, 1] = 0
    labels = torch.full((1, tokens), vocab - 1, dtype=torch.long, device=x.device)
    x.requires_grad_()
    w.requires_grad_()
    expected_dw = torch.tensor((512 * chunk + tokens - chunk) / vocab, dtype=x.dtype).item()
    expected_dx = torch.tensor((512 * slab + vocab - slab - 1) / vocab, dtype=x.dtype).item()
    for budget, full in ((0, False), (2 * tokens * slab, False), (0, True)):
        loss = cut_cross_entropy(x, w, labels, cache_bytes=budget, store_logits=full)
        _, _, _, maxima, sums, _, cache = loss.grad_fn.saved_tensors
        assert maxima.dtype == sums.dtype == loss.dtype == torch.float32
        if full or budget:
            assert cache.dtype == torch.bfloat16
            assert cache.nbytes == (2 * tokens * vocab if full else budget)
        else:
            assert cache is None
        del cache
        dx, dw = torch.autograd.grad(loss, (x, w))
        assert dx.dtype == dw.dtype == torch.bfloat16
        assert dx[0, 0, 1].item() == expected_dx
        assert dw[0, 0].item() == expected_dw


def check_full_cache() -> None:
    """Verify cache accounting and read-only reuse with partial rows and columns."""
    torch.manual_seed(87213)
    x = torch.randn(2, 513, 1024, dtype=torch.bfloat16, device="npu").requires_grad_()
    w = torch.randn(12801, 1024, dtype=x.dtype, device=x.device).mul_(1 / 32).requires_grad_()
    labels = torch.randint(w.size(0), x.shape[:2], device=x.device)
    labels[:, -1] = w.size(0) - 1
    upstream = torch.tensor(-0.375, device=x.device)
    loss = cut_cross_entropy(x, w, labels, store_logits=True)
    cache = loss.grad_fn.saved_tensors[-1]
    assert cache.dtype == torch.bfloat16 and cache.shape == (6, 101, 256, 128)
    # Padding may contain arbitrary bit patterns, including NaNs.
    snapshot = cache.view(torch.int16).clone()
    first = torch.autograd.grad(loss, (x, w), upstream, retain_graph=True)
    assert torch.equal(cache.view(torch.int16), snapshot)
    second = torch.autograd.grad(loss, (x, w), upstream)
    assert torch.equal(cache.view(torch.int16), snapshot)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


def relative_error(grad: torch.Tensor, expected: torch.Tensor) -> float:
    """Compare every element without materializing full FP32 copies of the output head."""
    assert grad.shape == expected.shape and grad.dtype == expected.dtype
    block = 1 << 24
    delta = expected.new_zeros((), dtype=torch.float32)
    norm = torch.zeros_like(delta)
    for a, b in zip(grad.flatten().split(block), expected.flatten().split(block), strict=True):
        ref = b.float()
        delta.add_((a.float() - ref).square().sum())
        norm.add_(ref.square().sum())
    return float((delta / norm).sqrt())


def check(batch: int, sequence: int, hidden: int, vocab: int) -> list[list[float]]:
    """Exercise the first and last label of a panel with a signed upstream gradient."""
    torch.manual_seed(34717 + hidden)
    x = torch.randn(batch, sequence, hidden, dtype=torch.bfloat16, device="npu").requires_grad_()
    w = torch.randn(vocab, hidden, dtype=x.dtype, device=x.device).mul_(hidden**-0.5).requires_grad_()
    labels = torch.randint(vocab, (batch, sequence), device=x.device)
    labels[:, ::13] = -100
    labels[:, -6:] = torch.tensor([0, 127, 128, 5119, 5120, vocab - 1], device=x.device)
    upstream = torch.tensor(-0.375, device=x.device)
    logits = F.linear(x, w).float()
    ref = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
    dx, dw = torch.autograd.grad(ref, (x, w), upstream)
    del logits
    errors = []
    for budget, full in ((0, False), (64 << 20, False), (0, True)):
        loss = cut_cross_entropy(x, w, labels, cache_bytes=budget, store_logits=full)
        actual = torch.autograd.grad(loss, (x, w), upstream)
        assert torch.count_nonzero(actual[0][labels == -100]).item() == 0
        relative = [float(((loss.detach() - ref.detach()) / ref.detach()).abs())]
        relative.extend(relative_error(a, b) for a, b in zip(actual, (dx, dw), strict=True))
        assert relative[0] < 1e-5 and max(relative[1:]) < 1e-2, relative
        errors.append(relative)
        del actual
    return errors


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    check_accumulation()
    check_full_cache()
    for case in CASES:
        print(case, check(*case))
