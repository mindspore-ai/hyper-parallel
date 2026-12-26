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
"""Exercise B77 master-weight lifetimes with real CPU storage and mocked NPU barriers."""
# pylint: disable=protected-access
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from examples.training_demo.deepseek_v41.b77_expert_offload import ExpertMasterOffload, _select_experts
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2


def test_tail_selection_counts_mtp_last():
    """Select 30 complete backbone pairs plus MTP independent of registration order."""
    layers = ["mtp_decoder", *(f"layers.{i}" for i in reversed(range(77)))]
    names = [(f"model.{layer}.mlp.experts.{proj}", layer) for layer in layers for proj in ("gate_up_proj", "down_proj")]
    model = SimpleNamespace(named_parameters=lambda: iter(names))
    selected = _select_experts(model, 31)
    expected = [*(f"layers.{i}" for i in range(47, 77)), "mtp_decoder"]
    assert [layer for _, layer in selected] == [layer for layer in expected for _ in range(2)]
    assert _select_experts(model, None) == names
    for invalid in (0, True, 1.5, 79):
        with pytest.raises(ValueError, match="tail_layers"):
            _select_experts(model, invalid)
    names.pop(0)
    with pytest.raises(ValueError, match="both"):
        _select_experts(model, 1)


def _plan():
    """Substitute CPU buffers for the hardware-specific constructor."""
    plan = ExpertMasterOffload.__new__(ExpertMasterOffload)
    plan._verified = False
    plan._release_after_backward_gather = False
    plan._buffers = []
    for i in range(5):
        tensor = torch.arange(16, dtype=torch.float32) / 13 + i
        owner = SimpleNamespace(uses_fsdp_extension=False, shard_world_size=2, offload_to_cpu=False, param_dtype=torch.bfloat16,
                                _assert_in_states=Mock(), _bf16_gather_shadow=None, _sharded_param_data=tensor,
                                sharded_param=SimpleNamespace(_local_tensor=tensor.view(2, 8)))
        plan._buffers.append((owner, tensor, torch.empty_like(tensor)))
    return plan


@pytest.mark.parametrize("micro,pp", [(2, 1), (1, 2)])
def test_reject_unsupported_mesh(micro, pp):
    """Enforce the single-stage, single-microbatch contract."""
    with pytest.raises(ValueError, match="MBN1"):
        ExpertMasterOffload(None, [], micro_batches=micro, pp_size=pp)


@patch.object(torch, "npu", create=True)
def test_expert_shadow_round_trip(_npu):
    """Check real gather dispatch, exception cleanup, bit equality and subsequent updates."""
    plan = _plan()
    for step in range(2):
        original = [x.clone() for _, x, _ in plan._buffers]
        with pytest.raises(RuntimeError, match="simulated"):
            with plan.forward_backward():
                for (owner, tensor, _), saved in zip(plan._buffers, original):
                    assert tensor.untyped_storage().nbytes() == 0
                    assert torch.equal(HSDPParamV2.all_gather_inputs.fget(owner)[0], saved.bfloat16())
                raise RuntimeError("simulated training failure")
        for (owner, tensor, _), saved in zip(plan._buffers, original):
            assert torch.equal(tensor, saved)
            assert owner._bf16_gather_shadow is None
            assert torch.equal(HSDPParamV2.all_gather_inputs.fget(owner)[0], saved.bfloat16())
            tensor.add_(step + 1)
    assert plan._verified


@patch.object(torch, "npu", create=True)
def test_release_shadow_after_second_completed_gather(_npu):
    """Repeated metadata reads must not consume a use or bypass the retired state."""
    plan = _plan()
    plan._release_after_backward_gather = True
    owner, tensor, _ = plan._buffers[0]
    original = tensor.clone()
    owner.init_unsharded_param = Mock()
    owner.to_unsharded = Mock()
    owner.allgather_comm_ctx = SimpleNamespace(allgather_handle=None)
    with plan.forward_backward():
        for remaining in (2, 1):
            handle = Mock()
            owner.allgather_comm_ctx.allgather_handle = handle
            for _ in range(3):
                assert torch.equal(HSDPParamV2.all_gather_inputs.fget(owner)[0], original.bfloat16())
                assert owner._shadow_gathers_left == remaining
            HSDPParamV2.wait_for_unshard(owner)
            handle.wait.assert_called_once()
        assert owner._bf16_gather_shadow is None
        with pytest.raises(RuntimeError, match="unexpected extra"):
            HSDPParamV2.all_gather_inputs.fget(owner)
    assert torch.equal(HSDPParamV2.all_gather_inputs.fget(owner)[0], original.bfloat16())
    assert all(p._shadow_gathers_left is None for p, _, _ in plan._buffers)


@patch.object(torch, "npu", create=True)
def test_partial_staging_failure(npu):
    """Restore the first batch if the second batch cannot be staged."""
    plan = _plan()
    npu.current_stream.return_value.synchronize.side_effect = [None, RuntimeError("copy failed")]
    saved = [x.clone() for _, x, _ in plan._buffers]
    with pytest.raises(RuntimeError, match="copy failed"):
        with plan.forward_backward():
            pytest.fail("unreachable")
    for (owner, tensor, _), before in zip(plan._buffers, saved):
        assert torch.equal(tensor, before)
        assert owner._bf16_gather_shadow is None
    assert not plan._verified


def test_reject_flat_storage_before_staging():
    """Refuse to shrink the storage of another parameter."""
    plan = _plan()
    plan._buffers[-1][1].untyped_storage().resize_(128)
    with pytest.raises(ValueError, match="dedicated"):
        with plan.forward_backward():
            pytest.fail("unreachable")
