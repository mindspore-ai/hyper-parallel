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


"""Independent HF objective and full projection gradient contracts."""

from __future__ import annotations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional
from transformers.loss.loss_utils import ForCausalLMLoss

from hyper_parallel.components.losses.logits_chunked_cross_entropy import LogitsChunkedCausalLMLoss
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pre_shifted", [False, True])
@pytest.mark.parametrize("normalizer", [None, 19])
def test_hf_native_loss_and_full_head_gradients(dtype: torch.dtype, pre_shifted: bool, normalizer: int | None) -> None:
    """Feature: logits chunk loss.
    Description: Hf native loss and full head gradients.
    Expectation: Compare to unmodified HF after one complete native output projection."""
    torch.manual_seed(42)
    hidden = torch.randn(2, 7, 8, dtype=dtype, requires_grad=True)
    weight = torch.randn(17, 8, dtype=dtype, requires_grad=True)
    candidate_hidden = hidden.detach().clone().requires_grad_(True)
    candidate_weight = weight.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 17, (2, 7))
    labels[0, 2] = -100
    shift = labels if pre_shifted else None
    reference = ForCausalLMLoss(
        functional.linear(hidden, weight), labels, 17, num_items_in_batch=normalizer, shift_labels=shift
    )
    actual = LogitsChunkedCausalLMLoss(3).causal_loss(
        functional.linear(candidate_hidden, candidate_weight),
        labels,
        17,
        num_items_in_batch=normalizer,
        shift_labels=shift,
    )
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    (reference * 0.125).backward()
    (actual * 0.125).backward()
    torch.testing.assert_close(candidate_hidden.grad, hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(candidate_weight.grad, weight.grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_ignored_only_matches_native_nan_and_zero_gradients() -> None:
    """Feature: logits chunk loss.
    Description: Ignored only matches native nan and zero gradients.
    Expectation: An empty objective preserves native HF behavior without invented tokens."""
    source = torch.randn(2, 7, 17, requires_grad=True)
    candidate = source.detach().clone().requires_grad_(True)
    labels = torch.full((2, 7), -100)
    reference = ForCausalLMLoss(source, labels, 17, shift_labels=labels)
    actual = LogitsChunkedCausalLMLoss(3).causal_loss(candidate, labels, 17, shift_labels=labels)
    assert torch.isnan(reference) and torch.isnan(actual)
    reference.backward()
    actual.backward()
    torch.testing.assert_close(candidate.grad, source.grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_rejects_extra_target_positions() -> None:
    """Feature: logits chunk loss.
    Description: Rejects extra target positions.
    Expectation: Reject surplus labels instead of silently dropping target tokens."""
    with pytest.raises(ValueError, match="every logits token"):
        LogitsChunkedCausalLMLoss(3).causal_loss(
            torch.randn(2, 7, 17),
            torch.zeros(2, 8, dtype=torch.long),
            17,
            shift_labels=torch.zeros(2, 8, dtype=torch.long),
        )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_unsupported_topology_is_rejected_before_binding() -> None:
    """Feature: logits chunk loss.
    Description: Unsupported topology is rejected before binding.
    Expectation: An unsupported parallel loss cannot silently run on local logits."""
    model = Mock()
    model.loss_function = ForCausalLMLoss
    for axis in ("tp_size", "cp_size", "pp_size"):
        setup = SimpleNamespace(mesh_context=SimpleNamespace(**{axis: 2}))
        with pytest.raises(NotImplementedError):
            LogitsChunkedCausalLMLoss().bind_model(model, setup)
        assert model.loss_function is ForCausalLMLoss
