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
"""Bind one ordinary EP group to a standalone model before creating its optimizer."""
from types import SimpleNamespace

from torch import nn

from hyper_parallel import DeviceMesh, Shard, distribute_tensor
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.shared_expert_overlap import bind_shared_expert_overlap
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding


def apply_expert_parallel(moe: nn.Module, mesh: DeviceMesh, *, overlap_shared_expert: bool = True) -> None:
    """Shard the two packed expert tables and bind an ordinary EP context.

    Args:
        moe: Standalone common or DeepSeek-V3 MoE with local grouped experts.
        mesh: One-dimensional expert ownership mesh.
        overlap_shared_expert: Permit the shared FC1/FC2 communication windows.
    """
    if mesh.size() == 1:
        return
    experts = EPGroupedExperts(module=moe.experts, overlap_shared_expert=overlap_shared_expert)
    context = EPContext(mesh, num_experts=experts.config.num_experts, overlap_shared_expert=overlap_shared_expert)
    for name, parameter in list(experts.named_parameters(recurse=False)):
        shard = distribute_tensor(parameter.detach(), mesh, [Shard(0)])
        setattr(experts, name, nn.Parameter(shard, requires_grad=parameter.requires_grad))
    topology = MeshBinding(SimpleNamespace(fsdp_moe_mesh=mesh))
    experts.bind_parallel(ParallelBinding(topology, ep_context=context))
    moe.experts = experts
    bind_shared_expert_overlap(moe, "experts", context)
