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
"""Check the X3 SWA query selection and unit-gain contract without an accelerator."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.training_demo.deepseek_v41.b77_swa_rms import _matches_query, _npu_rms, swa_query_unit_rms


def test_shape_gate_without_allocating_large_activations():
    """Use meta shapes to cover the B77 local sequence and head dimensions."""
    query = torch.empty(1, 8192, 96, 512, dtype=torch.bfloat16, device="meta")
    assert _matches_query(query, 1e-5)
    assert not _matches_query(query.float(), 1e-5)
    assert not _matches_query(query, 1e-6)
    assert not _matches_query(query[:, :2048], 1e-5)
    assert not _matches_query(query[:, :, :64], 1e-5)
    assert not _matches_query(query[0], 1e-5)
    assert not _matches_query(query.view(2, 4096, 96, 512).transpose(0, 1), 1e-5)


def test_fallback_and_mocked_gain_gradient():
    """Preserve dtype, epsilon and the reduction axis on a small differentiable tensor."""
    def rms(value, weight, *, epsilon):
        assert not weight.requires_grad and weight.dtype == value.dtype
        assert weight.shape == (512,) and weight.device == value.device
        assert epsilon == 1e-5
        torch.testing.assert_close(weight, torch.ones_like(weight))
        return torch.nn.functional.rms_norm(value.float(), (512,), weight.float(), epsilon).to(value.dtype), None

    query = torch.randn(1, 2, 4, 512, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(query)
    reference = swa_query_unit_rms(query)
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_rms_norm=rms)}):
        actual = _npu_rms(query, 1e-5)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, query, grad)[0],
                               torch.autograd.grad(reference, query, grad)[0])
