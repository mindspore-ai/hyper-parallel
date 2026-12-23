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
"""Exercise graph usage and replay guards with real CPU process groups."""
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from hyper_parallel.compile import GraphCompiler, PassConfig


def test_graph_usage() -> None:
    """Check shard participation, replica gradients and coordinated replay failures."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        model = torch.nn.Linear(2, 2)
        model.extra = torch.nn.Parameter(torch.ones(2))
        model.absent = torch.nn.Parameter(torch.ones(2))
        model.cancel = torch.nn.Parameter(torch.ones(2))

        def objective(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
            """Use extra on only one replica and cancel opposite replica contributions."""
            loss = module(x).sum()
            if rank >= 2:
                return loss + module.extra.sum() * 2 - module.cancel.sum()
            return loss + module.cancel.sum()

        config = PassConfig(dp_mode="hsdp", fsdp_degree=2, dp_replicate_degree=2)
        compiler = GraphCompiler(model, objective, config, device=torch.device("cpu"))
        x = torch.ones(1, 2)
        compiler.set_requires_replica_sync(False)
        compiler.forward_backward(x=x)
        assert model.extra.grad is None
        compiler.set_requires_replica_sync(True)
        compiler.forward_backward(x=x)
        assert model.absent.grad is None
        torch.testing.assert_close(model.cancel.grad, torch.zeros_like(model.cancel))
        torch.testing.assert_close(model.extra.grad, torch.full_like(model.extra, 2.0))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
        optimizer.step()
        assert model.absent not in optimizer.state
        torch.testing.assert_close(model.absent, torch.ones_like(model.absent))
        torch.testing.assert_close(model.cancel, torch.full_like(model.cancel, 0.99))
        broken = patch.object(compiler.joint_graph.model_guard, "validate", side_effect=KeyError("broken guard"))
        with broken if rank == 0 else nullcontext():
            with pytest.raises(KeyError if rank == 0 else ValueError, match="broken guard|another rank"):
                compiler.forward_backward(x=x)
        if rank == 0:
            model.eval()
        with pytest.raises(ValueError, match="training|another rank"):
            compiler.forward_backward(x=x)

        model.train()
        with pytest.raises(ValueError, match="pytree|another rank"):
            compiler.forward_backward(**({"other": x} if rank == 0 else {"x": x}))
        if rank == 0:
            model.weight.requires_grad_(False)
        with pytest.raises(ValueError, match="Trainable parameter names|another rank"):
            compiler.forward_backward(x=x)
        model.weight.requires_grad_(True)
        if rank == 0:
            model.register_buffer("late", torch.zeros(1))
        with pytest.raises(ValueError, match="parameter/buffer names|another rank"):
            compiler.forward_backward(x=x)

        lookup = patch("hyper_parallel.compile.passes.parallel.fsdp_pass._resolve_process_group",
                       side_effect=KeyError("missing group"))
        with lookup if rank == 0 else nullcontext():
            failed = GraphCompiler(torch.nn.Linear(4, 4), lambda m, x: m(x).sum(), PassConfig(fsdp_degree=4),
                                   device=torch.device("cpu"))
            with pytest.raises(KeyError if rank == 0 else ValueError, match="missing group|planning failed on rank 0"):
                failed.compile(x=torch.ones(1, 4))

        other = torch.nn.Linear(4, 4)
        if rank == 0:
            other.requires_grad_(False)
        guard = GraphCompiler(other, lambda m, x: m(x).sum(), PassConfig(fsdp_degree=4), device=torch.device("cpu"))
        with pytest.raises(ValueError, match="parameter schedule"):
            guard.compile(x=torch.ones(1, 4))
    finally:
        dist.destroy_process_group()
