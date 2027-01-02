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
"""Check when the installed autograd wrapper releases saved projection references on CPU."""

from unittest.mock import patch
from weakref import ref

import torch

from ascendc_cce import cut_cross_entropy


def check() -> None:
    """Use stub kernels to isolate autograd ownership from the NPU allocator."""
    saved = []

    def _forward(
        x: torch.Tensor, _w: torch.Tensor, labels: torch.Tensor, _ignore: int, _width: int,
        budget: int, *, store_logits: bool, **_kwargs: object,
    ) -> tuple[torch.Tensor, ...]:
        """Track the cache through a weak reference."""
        keep = budget > 0 or store_logits
        cache = x.new_zeros(1 if keep else 0, 1, 256, 128)
        if keep:
            saved.append(ref(cache))
        stats = torch.ones_like(labels, dtype=torch.float32)
        return stats.sum(), stats, stats, labels.new_empty(0), cache

    def _backward(
        x: torch.Tensor, w: torch.Tensor, *_args: object,
        projection_cache: torch.Tensor | None = None, **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Require the saved cache to be live when backward runs."""
        assert projection_cache is not None and projection_cache.numel()
        return torch.zeros_like(x), torch.zeros_like(w)

    with patch.object(torch.ops.ascendc_cce, "_bounded_forward", _forward), \
            patch.object(torch.ops.ascendc_cce, "cce_grad", _backward):
        x = torch.zeros(1, 2, 16, requires_grad=True)
        w = torch.zeros(4, 16, requires_grad=True)
        labels = torch.tensor([[0, 1]])
        with torch.no_grad():
            cut_cross_entropy(x, w, labels, store_logits=True)
        assert not saved
        first = cut_cross_entropy(x, w, labels, cache_bytes=1 << 20)
        second = cut_cross_entropy(x, w, labels, store_logits=True)
        assert len(saved) == 2 and all(r() is not None for r in saved)
        torch.autograd.grad(second, (x, w), retain_graph=True)
        assert all(r() is not None for r in saved)
        torch.autograd.grad(second, (x, w))
        assert saved[0]() is not None and saved[1]() is None
        torch.autograd.grad(first, (x, w))
        assert all(r() is None for r in saved)


if __name__ == "__main__":
    check()
    print("Projection lifetime checks passed")
