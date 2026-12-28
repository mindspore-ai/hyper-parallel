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
"""Exercise the HP checkpoint boundary without loading an Ascend binary."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.activation_memory.recompute_state import create_recompute_contexts
from hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel import (
    _load_merged_output,
    _merge_checkpoint_experts,
)


class _FakeMergedOutput:
    """Model the backend contract for a single checkpoint record."""

    def __init__(self, output):
        self.output = output.detach()

    @classmethod
    def record(cls, output):
        """Keep a detached alias of this invocation's result."""
        return cls(output)

    def replay(self, routed, shared):
        """Run both activation producers before returning the saved value."""
        routed()
        shared()
        return self.output


def test_recompute_preserves_learned_gate_gradients():
    """Compare a real non-reentrant replay with the original two-branch computation."""
    seen = []

    def routed(x, ids, weights):
        seen.append(ids.clone())
        return x.sin() * weights

    layer = SimpleNamespace(experts=routed, shared_experts=torch.cos)

    def run(x):
        weights, indices = x.softmax(-1).max(-1, keepdim=True)
        return _merge_checkpoint_experts(layer, x, indices, weights, _FakeMergedOutput).square()

    x = torch.randn(4, 8, requires_grad=True)
    expected = run(x)
    reference = torch.autograd.grad(expected.sum(), x)[0]
    actual = checkpoint(run, x, early_stop=False)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], reference)
    assert len(seen) == 3
    torch.testing.assert_close(seen[1], seen[2])


def test_records_are_local_to_each_invocation():
    """Interleaved forwards must never share a module-global output cache."""
    layer = SimpleNamespace(experts=lambda x, ids, w: x * w, shared_experts=torch.cos)
    pairs = [create_recompute_contexts() for _ in range(2)]
    ids, weights = torch.tensor([0]), torch.ones(1)
    outputs = []
    for i, (forward, _) in enumerate(pairs):
        with forward:
            outputs.append(_merge_checkpoint_experts(layer, torch.tensor([float(i)]), ids, weights, _FakeMergedOutput))
    for i, (_, replay) in reversed(list(enumerate(pairs))):
        with replay:
            out = _merge_checkpoint_experts(layer, torch.tensor([float(i)]), ids, weights, _FakeMergedOutput)
            assert out.data_ptr() == outputs[i].data_ptr()
            with pytest.raises(RuntimeError, match="Missing"):
                _merge_checkpoint_experts(layer, out, ids, weights, _FakeMergedOutput)


def test_reject_mutated_destinations_and_unsupported_backend():
    """Reject stale records and fail at setup when the optional dependency is missing."""
    layer = SimpleNamespace(experts=lambda x, ids, w: x * w, shared_experts=torch.cos)
    forward, replay = create_recompute_contexts()
    ids, x = torch.tensor([0]), torch.ones(1)
    with forward:
        _merge_checkpoint_experts(layer, x, ids, x, _FakeMergedOutput)
    ids.add_(1)
    with replay, pytest.raises(RuntimeError, match="destinations"):
        _merge_checkpoint_experts(layer, x, ids, x, _FakeMergedOutput)
    with pytest.raises(ValueError, match="push"):
        _load_merged_output(SimpleNamespace(dispatch_mode="pull"))
    name = "hyper_multicore.modules.mega_moe.backends.bf16.selective"
    with patch.dict("sys.modules", {name: None}), pytest.raises(RuntimeError, match="MergedOutput"):
        _load_merged_output(SimpleNamespace(dispatch_mode="push", apply_probs_before_fc2=True))
