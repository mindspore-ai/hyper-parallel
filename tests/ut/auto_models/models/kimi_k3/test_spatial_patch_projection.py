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
"""Grouped patch projection source identity and post-meta initialization contracts."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection


class _PostProjection(nn.Module):
    """Independent reference with the released grouped-media projection order."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 32
        self.proj = nn.Sequential(nn.Linear(32, 32, bias=False), nn.GELU(), nn.Linear(32, 12, bias=False))
        self.post_norm = nn.RMSNorm(12, eps=1e-5)

    def forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        lengths = [item.shape[0] for item in x]
        packed = torch.cat([item.reshape(item.shape[0], -1) for item in x])
        return self.post_norm(self.proj(packed)).split(lengths)


class TestSpatialPatchProjection(unittest.TestCase):
    """Verify the post-normalized projection used by K3."""

    def setUp(self) -> None:
        self.config = SimpleNamespace(
            mm_projector_type="patchmergerv2", merge_kernel_size=(2, 2), mm_hidden_size=8,
            text_hidden_size=12, projector_ln_eps=1e-5,
        )

    def test_rejects_unsupported_projection(self) -> None:
        """Fail before allocating a projector for an incompatible layout."""
        self.config.mm_projector_type = "other"
        with self.assertRaisesRegex(ValueError, "Unsupported spatial patch projector"):
            SpatialPatchProjection(config=self.config)

    def test_source_projection_values_and_gradients(self) -> None:
        """Feature: Post-normalized spatial projection.
        Description: Use variable media lengths and both floating dtypes with independent reference equations.
        Expectation: Output, input/parameter gradients, and checkpoint keys match the reference.
        """
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = _PostProjection().to(dtype)
                target = SpatialPatchProjection(config=self.config).to(dtype)
                target.load_state_dict(source.state_dict(), strict=True)
                inputs = [torch.randn(length, 4, 8, dtype=dtype, requires_grad=True) for length in (3, 2)]
                cloned = [item.detach().clone().requires_grad_() for item in inputs]
                expected, actual = source(inputs), target(cloned)
                for left, right in zip(expected, actual):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
                sum(item.float().square().sum() for item in expected).backward()
                sum(item.float().square().sum() for item in actual).backward()
                for left, right in zip(inputs, cloned):
                    torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
                for left, right in zip(source.parameters(), target.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
                with torch.no_grad():
                    target.post_norm.weight.zero_()
                target.reset_parameters()
                torch.testing.assert_close(target.post_norm.weight, torch.ones_like(target.post_norm.weight))
