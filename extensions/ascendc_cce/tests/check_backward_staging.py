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
"""Verify reuse of uninitialized gradient storage on an Ascend 910B."""

import torch
from ascendc_cce import _stripe_width, cut_cross_entropy


def check(
    batch: int, sequence: int, hidden: int, vocab: int, *, budget: int = 0, full: bool = False, resized: bool = False,
    mask_step: int = 17,
) -> None:
    """Reuse the exact same statistics to isolate the two backward schedules."""
    x = torch.randn(batch, sequence, hidden, dtype=torch.bfloat16, device="npu").requires_grad_()
    w = torch.randn(vocab, hidden, dtype=x.dtype, device=x.device).mul_(hidden**-0.5).requires_grad_()
    labels = torch.randint(vocab, (batch, sequence), device=x.device)
    labels[:, ::mask_step] = -100
    scale = torch.tensor(-0.375, device=x.device)
    width = _stripe_width(hidden)
    slab = min((vocab + 1) // 2, width)
    # Exercise the last target of a full slab, the first of a new one
    # and the final vocabulary column.
    labels[:, -3] = slab - 1
    labels[:, -2] = slab
    labels[:, -1] = vocab - 1
    loss = cut_cross_entropy(x, w, labels, cache_bytes=budget, store_logits=full)
    _, _, _, maxima, sums, row_map, cache = loss.grad_fn.saved_tensors
    assert row_map is None
    if full:
        assert cache is not None and cache.size(1) == (vocab + 127) // 128
    elif budget:
        rows = batch * ((sequence + 255) // 256) * 256
        cols = min(vocab // 2, budget // (2 * rows)) // width * width
        assert cache is not None and 0 < cache.nbytes == 2 * rows * cols <= budget
    else:
        assert cache is None
    with torch.no_grad():
        reference = torch.ops.ascendc_cce.cce_grad(
            x, w, labels, maxima, sums, scale, -100, width, projection_cache=cache,
            recompute_grid=True, optimize_gemm=False,
        )
    dx, dw = torch.autograd.grad(loss, (x, w), scale)
    assert torch.count_nonzero(dx[labels == -100]).item() == 0
    if resized:
        # Changing slab boundaries regroups FP32 dX partial sums before the BF16 cast.
        expected = reference[0].float()
        rel = ((dx.float() - expected).square().sum() / expected.square().sum()).sqrt()
        assert rel.item() < 1e-3, rel
    else:
        assert torch.equal(dx, reference[0]), "dX changed with staging"
    assert torch.equal(dw, reference[1]), "dW changed with staging"


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(412789)
    check(1, 256, 4624, 12307)  # One row tile cannot reuse staged W.
    check(1, 257, 4624, 12307)
    check(2, 129, 4624, 12307)  # Count all rows in a dense batch.
    check(1, 977, 19696, 51007)
    check(1, 511, 18480, 12709, budget=16 << 20)
    check(1, 513, 18480, 12709, full=True)
    check(2, 411, 18768, 19569, resized=True)  # Windowing must preserve all partial statistics.
    check(1, 1985, 20129, 9817, resized=True)  # Multi-piece row, one BF16 beyond a block.
    check(1, 1791, 4351, 13057)  # Byte-granular transfers in a single UB tile.
    check(1, 1033, 18017, 31617, budget=32 << 20)
    check(1, 1033, 18017, 31617, full=True)
    check(1, 2031, 19536, 29173, resized=True)  # Staged W covers the final slab.
    check(1, 1537, 19536, 29173, budget=32 << 20)
    check(1, 1537, 19536, 29173, full=True)
    check(2, 1087, 18576, 3481)  # X in the future FP32 accumulator, both W slabs in dX.
    check(1, 2048, 16400, 11263, resized=True)
    check(1, 4096, 25360, 9217)  # dW suffix reclamation, NZ dZ and a partial slab.
    check(1, 2048, 17424, 16383, resized=True)  # Aligned FP32 sum and W in dX.
    check(1, 3636, 22128, 6610, resized=True)
    check(1, 2814, 20560, 7011, resized=True)
    check(1, 2814, 20560, 7011, full=True)  # Seed X in the FP32 accumulator.
    check(1, 3072, 18448, 20507, budget=32 << 20)  # A saved slab followed by recomputation.
    check(1, 4096, 25360, 9217, budget=256 << 20)  # W in dX, X in a future dW slab.
    check(1, 4096, 25360, 9217, full=True)
    check(1, 4096, 24576, 98304, budget=256 << 20)  # Aligned control retains dZ prefetch.
    check(1, 4907, 16400, 12103, budget=256 << 20, resized=True)  # Two subslabs in a saved prefix.
    check(1, 2738, 29168, 5953, budget=256 << 20, resized=True)
    check(1, 2241, 16432, 10951, budget=256 << 20)  # Splitting would cost too many dX passes.
    check(1, 414, 35509, 13480)  # Short input keeps the original reduction order.
    check(1, 597, 23088, 9461, resized=True)  # No original dW slab fits.
    check(1, 2555, 8496, 9274)  # Staged W aliases the first dW writer.
    check(1, 1267, 11728, 35813)  # The final staged reader must precede dW.
    check(1, 2049, 32624, 23917, resized=True)  # Multi-part FP32 rows.
    # Keep fewer than one tile masked so the dense path consumes NZ
    # across padded samples, prefetched slabs and an ND vocabulary tail.
    check(2, 8256, 4096, 25347, mask_step=257)
    check(2, 8256, 4096, 25347, budget=256 << 20, mask_step=257)
    check(2, 8256, 4096, 25347, full=True, mask_step=257)
    # The clipped 4096-column slab only streams dW. The 5120-column
    # slabs stream both contractions and leave a partial K packet in dW.
    check(1, 16768, 6144, 8191, mask_step=257)
    check(1, 16384, 2048, 12289, budget=160 << 20, mask_step=257)
    check(1, 16384, 8192, 10369, full=True, mask_step=257)
    # Three 170 MiB saved slabs alternate dZ buffers before recomputation
    # resumes with a full streaming slab. The last ND slab has one column.
    check(1, 17408, 5120, 40961, budget=512 << 20, mask_step=257)
    print("40 backward staging checks passed")
