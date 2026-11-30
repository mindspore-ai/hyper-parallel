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
"""Weight-tied MoE recurrence and an explicit ordinary-autograd reference."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import (
    checkpoint_route_ids,
    wrap_moonep_checkpoint,
)
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext


class ReferenceExperts(nn.Module):
    """Compute each selected expert using linear/SwiGLU/index_add autograd."""

    def __init__(self, gate: torch.Tensor, down: torch.Tensor) -> None:
        """Keep one pair of global expert Parameter leaves for the mathematical oracle."""
        super().__init__()
        self.gate_up_proj = nn.Parameter(gate.clone())
        self.down_proj = nn.Parameter(down.clone())

    def forward(self, hidden: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Preserve each selection and apply scores at the expert output."""
        output = torch.zeros_like(hidden, dtype=torch.float32)
        for expert in range(self.gate_up_proj.shape[0]):
            rows, columns = torch.where(ids == expert)
            selected = hidden.index_select(0, rows)
            gate, up = (selected @ self.gate_up_proj[expert].mT).chunk(2, dim=-1)
            # Match the fused activation and output-combine rounding boundaries.
            activated = (functional.silu(gate.float()) * up.float()).to(hidden.dtype)
            values = activated @ self.down_proj[expert].mT
            weighted = values.float() * scores[rows, columns, None]
            output = output.index_add(0, rows, weighted)
        return output.to(hidden.dtype)


class SharedMoEBlock(nn.Module):
    """Reuse this exact router and experts object on every recurrent iteration."""

    def __init__(self, experts: nn.Module, router: torch.Tensor) -> None:
        """Bind an experts holder and a router leaf to the residual block."""
        super().__init__()
        self.experts = experts
        self.router = nn.Parameter(router.clone())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Route differentiably and retain a residual across iterations."""
        probabilities = (hidden.float() @ self.router.float().mT).softmax(-1)
        ids = checkpoint_route_ids(self, probabilities, 2)
        scores = probabilities.gather(-1, ids)
        return hidden + self.experts(hidden, ids, scores)


class LoopMoEModel(nn.Module):
    """Minimal loop-transformer MoE topology, with three calls before one backward."""

    def __init__(self, block: SharedMoEBlock, backend: str | None, replay: bool = False) -> None:
        """Wrap one repeated block, with one replay tape per iteration when requested."""
        super().__init__()
        self.backend, self.replay = backend, replay
        self.block = wrap_moonep_checkpoint(block) if replay and backend == "collective_managed" else block

    @property
    def experts(self) -> nn.Module:
        """Return the single holder without registering a second module alias."""
        return self.block.experts

    @property
    def router(self) -> nn.Parameter:
        """Return the shared router through an optional checkpoint wrapper."""
        return self.block.router

    def forward(self, hidden: torch.Tensor, repeats: int = 3) -> torch.Tensor:
        """Repeat one shared block; never clone expert parameters for the loop."""
        for _ in range(repeats):
            if self.replay and self.backend == "collective_autograd":
                hidden = checkpoint(self.block, hidden, use_reentrant=False)
            else:
                hidden = self.block(hidden)
        return hidden


def make_loop_models(
    backend: str,
    *,
    replay: bool = False,
    hidden: int = 8,
    intermediate: int = 8,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    mesh: object = None,
) -> tuple:
    """Build shared candidate/reference weights without changing RNG between runs."""
    generator = torch.Generator().manual_seed(271)
    experts = 4
    gate = (torch.randn(experts, 2 * intermediate, hidden, generator=generator) * 0.08).to(device=device, dtype=dtype)
    down = (torch.randn(experts, hidden, intermediate, generator=generator) * 0.08).to(device=device, dtype=dtype)
    router = (torch.randn(experts, hidden, generator=generator) * 0.2).to(device=device)
    if mesh is None:
        mesh = SimpleNamespace(ndim=1, size=lambda: 1, get_local_rank=lambda: 0, get_group=lambda: None)
    size, rank = mesh.size(), mesh.get_local_rank()
    config = GroupedExpertsConfig(experts, hidden, intermediate, num_layers=1, top_k=2, routing_weight_mode="output")
    options = {"prefetch_depth": 0} if backend == "collective_managed" else {}
    member = MoonEPGroupedExperts(
        config=config, execution_backend=backend, execution_options=options, overlap_shared_expert=False
    )
    home = experts // size
    member.gate_up_proj = nn.Parameter(gate[rank * home : (rank + 1) * home].clone())
    member.down_proj = nn.Parameter(down[rank * home : (rank + 1) * home].clone())
    member.ep_context = MoonEPContext(mesh, num_experts=experts, overlap_shared_expert=False)
    actual = LoopMoEModel(SharedMoEBlock(member, router), backend, replay)
    reference = LoopMoEModel(SharedMoEBlock(ReferenceExperts(gate, down), router), None)
    return actual, reference
