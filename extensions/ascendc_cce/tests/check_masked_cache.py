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
"""Regression for reusing the row mask when a saved range ends after two panels."""

import torch
from ascendc_cce import _stripe_width, cut_cross_entropy


def check(hidden: int, last_label_only: bool) -> None:
    """Require ignored rows to stay exactly zero across cache transitions."""
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(839021 if last_label_only else 509319)
    # On a 20-group device, 9 tile rows x 40 panels give 18 panels per
    # group. One range starts two panels before a change of token tile.
    tokens, vocab = 2304, 18049
    x = torch.randn(1, tokens, hidden, dtype=torch.bfloat16, device="npu").requires_grad_()
    w = torch.randn(vocab, hidden, dtype=x.dtype, device=x.device).mul_(hidden ** -0.5).requires_grad_()
    if last_label_only:
        # No target in the cached slab. Target updates would otherwise
        # introduce their own Vector-to-Scalar synchronization.
        target = torch.full((1, tokens), vocab - 1, dtype=torch.long, device=x.device)
    else:
        target = torch.randint(vocab, (1, tokens), device=x.device)
        for k, label in enumerate((0, 127, 128, 255, 256, 2559, 2560, 5119, 5120, vocab - 1)):
            target[:, -1 - k] = label
    target[:, ::13] = -100
    upstream = torch.tensor(1.0 if last_label_only else -0.375, device=x.device)

    def _pair(budget: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate one cache budget with masked labels."""
        loss = cut_cross_entropy(x, w, target, cache_bytes=budget)
        if budget:
            saved = loss.grad_fn.saved_tensors[-1]
            assert saved is not None and saved.nbytes == 2 * tokens * 5120
        dx, dw = torch.autograd.grad(loss, (x, w), upstream)
        assert torch.count_nonzero(dx[target == -100]).item() == 0
        return loss.detach(), dx, dw

    # The uncached planner may reduce J to fit W in dX. Keep an
    # uncached reference with the saved slab's original reduction order
    # so the 32 comparisons below remain bitwise, including dX.
    ref = cut_cross_entropy(x, w, target)
    _, _, _, maxima, sums, row_map, cache = ref.grad_fn.saved_tensors
    assert row_map is None and cache is None
    with torch.no_grad():
        dx, dw = torch.ops.ascendc_cce.cce_grad(
            x, w, target, maxima, sums, upstream, -100, _stripe_width(hidden),
            recompute_grid=True, optimize_gemm=False,
        )
    expected = ref.detach(), dx, dw
    optimized = torch.autograd.grad(ref, (x, w), upstream)
    assert torch.count_nonzero(optimized[0][target == -100]).item() == 0
    assert torch.equal(dw, optimized[1])
    diff = torch.linalg.vector_norm(dx.float() - optimized[0].float())
    assert (diff / torch.linalg.vector_norm(dx.float())).item() < 1e-3
    del optimized
    for iteration in range(32):
        actual = _pair(32 << 20)
        for name, left, right in zip(("loss", "dX", "dW"), expected, actual, strict=True):
            assert torch.equal(left, right), f"{name} changed on repetition {iteration}"
        del actual


if __name__ == "__main__":
    check(2048, last_label_only=True)
    check(17168, last_label_only=False)
    print("64 masked projection-cache comparisons passed")
