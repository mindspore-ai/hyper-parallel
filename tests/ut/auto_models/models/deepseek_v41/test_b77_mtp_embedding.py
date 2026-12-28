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
"""Check B77 shared embedding gradients and the one-pair lifetime contract."""

import pytest
import torch

from examples.training_demo.deepseek_v41.b77_mtp_embedding import DeferredMTPEmbedding


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", [None, 0])
def test_paired_lookup_matches_native(dtype, padding):
    """Repeated and padded IDs retain two independent native row reductions."""
    model = DeferredMTPEmbedding(12, 5, padding_idx=padding, dtype=dtype)
    native = torch.nn.Embedding(12, 5, padding_idx=padding, dtype=dtype)
    native.load_state_dict(model.state_dict())
    ids = torch.tensor([[0, 2, 2, 4]])
    future = torch.tensor([[4, 0, 2, 4]], dtype=torch.int32)
    for _ in range(2):
        native.zero_grad()
        model.zero_grad()
        ref, aux = native(ids), native(future)
        left, right = torch.randn_like(ref), torch.randn_like(aux)
        aux.backward(right)
        ref.backward(left)
        with model.defer_mtp_gradient():
            main, mtp = model(ids), model(future)
            torch.testing.assert_close(main, ref)
            torch.testing.assert_close(mtp, aux)
            mtp.backward(right)
            assert model.weight.grad is None
            main.backward(left)
        torch.testing.assert_close(model.weight.grad, native.weight.grad, rtol=0, atol=0)


def test_combined_loss_uses_one_backward():
    """Model an MTP branch that also consumes the main hidden state."""
    model = DeferredMTPEmbedding(12, 5)
    ids = torch.tensor([1, 4, 4])
    future = torch.tensor([4, 4, 2])

    def loss():
        hidden = model(ids).square()
        return hidden.sum() + (model(future) * hidden).sum()

    loss().backward()
    reference = model.weight.grad.clone()
    model.zero_grad()
    with model.defer_mtp_gradient():
        loss().backward()
    torch.testing.assert_close(model.weight.grad, reference)


def test_pair_guards_and_recovery():
    """Fail before an update if a lookup is skipped, replayed or ordered incorrectly."""
    model = DeferredMTPEmbedding(12, 5)
    ids = torch.tensor([1, 1, 2])
    with pytest.raises(RuntimeError, match="Incomplete"), model.defer_mtp_gradient():
        model(ids)
        model(ids).sum().backward()
    with pytest.raises(RuntimeError, match="before the main"), model.defer_mtp_gradient():
        main = model(ids)
        model(ids)
        main.sum().backward()
    with pytest.raises(RuntimeError, match="exactly two"), model.defer_mtp_gradient():
        for _ in range(3):
            model(ids)
    with pytest.raises(RuntimeError, match="overlap"), model.defer_mtp_gradient(), model.defer_mtp_gradient():
        pass
    model(ids).sum().backward()
    torch.testing.assert_close(model.weight.grad[1], torch.full((5,), 2.0))
    with pytest.raises(ValueError, match="dense"), DeferredMTPEmbedding(12, 5, sparse=True).defer_mtp_gradient():
        pass
