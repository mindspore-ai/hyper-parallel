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
"""Two-rank FSDP, partial checkpointing and concurrent offload replay parity."""

from copy import deepcopy
import os

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import
from torch import nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel import fully_shard, hsdp_sync_stream, init_device_mesh
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.auto_parallel.hyper_offload import OffloadConfig, OffloadSession
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(64, 128)
        self.second = nn.Linear(128, 64)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.second(self.first(value).sin())


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(4)])

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for index, block in enumerate(self.blocks):
            value = block(value) if index == 1 else checkpoint(block, value, use_reentrant=False)
        return value.square().mean()


def test_two_rank_partial_checkpoint_offload_parity() -> None:
    """Preserve all parameter gradients over warmup and three planned replays."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        torch.manual_seed(29)
        model = _Model().npu()
        reference = deepcopy(model)
        mesh = init_device_mesh("npu", (2,), mesh_dim_names=("dp",))
        policy = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32,
            output_dtype=torch.float32, cast_forward_inputs=False,
        )
        for candidate in (reference, model):
            for block in candidate.blocks:
                fully_shard(block, mesh=mesh, mp_policy=policy)
            fully_shard(candidate, mesh=mesh, mp_policy=policy)
        session = OffloadSession(OffloadConfig(max_resident_activation_mb=2))
        torch.manual_seed(37)
        data = torch.randn(1024, 64, device="npu")
        for step in range(4):
            reference.zero_grad(set_to_none=True)
            expected = reference(data)
            expected.backward()
            hsdp_sync_stream()
            torch.npu.synchronize()
            model.zero_grad(set_to_none=True)
            with session:
                actual = model(data)
                actual.backward()
            hsdp_sync_stream()
            torch.npu.synchronize()
            actual_loss_bytes = actual.detach().cpu().reshape(-1).view(torch.uint8)
            expected_loss_bytes = expected.detach().cpu().reshape(-1).view(torch.uint8)
            assert torch.equal(actual_loss_bytes, expected_loss_bytes), (
                f"rank={rank}, step={step}, loss differs in binary"
            )
            for (name, parameter), (_, original) in zip(
                    model.named_parameters(), reference.named_parameters(), strict=True):
                gradient = getattr(parameter, "main_grad", None)
                if gradient is None:
                    gradient = parameter.grad
                assert gradient is not None, f"rank={rank}, step={step}, parameter={name}, gradient={gradient}"
                full = gradient.full_tensor() if hasattr(gradient, "full_tensor") else gradient
                expected_gradient = getattr(original, "main_grad", None)
                if expected_gradient is None:
                    expected_gradient = original.grad
                expected_full = (expected_gradient.full_tensor()
                                 if hasattr(expected_gradient, "full_tensor") else expected_gradient)
                actual_bytes = full.detach().cpu().contiguous().view(torch.uint8)
                expected_bytes = expected_full.detach().cpu().contiguous().view(torch.uint8)
                assert torch.equal(actual_bytes, expected_bytes), (
                    f"rank={rank}, step={step}, parameter={name}, gradient differs in binary"
                )
            copies = [action for actions in session.executor._schedule.post.values() for action in actions
                      if action.kind == ResidencyActionType.COPY_D2H]
            assert copies, f"rank={rank}, step={step}, copies={copies}"
            assert session.executor.requires_dispatch, (
                f"rank={rank}, step={step}, requires_dispatch={session.executor.requires_dispatch}"
            )
            assert torch.autograd.is_multithreading_enabled(), (
                f"rank={rank}, step={step}, multithreading={torch.autograd.is_multithreading_enabled()}"
            )
    finally:
        dist.destroy_process_group()
