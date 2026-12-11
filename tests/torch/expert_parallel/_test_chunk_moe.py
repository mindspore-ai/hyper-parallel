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
"""Distributed DeepSeek-V4.1 parity for pair-scheduled Chunk MoE."""

from copy import deepcopy
from types import MethodType
import os

import torch
import torch.distributed as dist
from torch import nn
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4SparseMoeBlock

from hyper_parallel import init_device_mesh
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel import (
    deepseek_v41_ep_compute_fn,
)
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41TopKRouter,
    _v41_sparse_moe_forward,
    bind_shared_expert_forward,
)


def _build_module(config, device, dtype):
    """Build the real V4.1 MoE block with its native router and activation."""
    module = DeepseekV4SparseMoeBlock(config, 0)
    module.gate = DeepseekV41TopKRouter(config)
    module.forward = MethodType(_v41_sparse_moe_forward, module)
    bind_shared_expert_forward(module.shared_experts)
    for parameter in module.parameters():
        if parameter.requires_grad:
            nn.init.normal_(parameter, std=0.1)
    return module.to(device=device, dtype=dtype)


def _assert_parity(actual, expected, label, dtype):
    """Compare production-dtype outputs or gradients on the host."""
    tolerance = {"rtol": 2e-2, "atol": 2e-3} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(
        actual.detach().float().cpu(), expected.detach().float().cpu(), **tolerance,
        msg=f"{label}: actual={actual.detach().float().cpu()}, expected={expected.detach().float().cpu()}",
    )


def _run_case(module, mesh, hidden, upstream, chunk_options):
    """Run the model adapter and return output plus all relevant gradients."""
    factory_options = dict(chunk_options)
    if os.environ.get("HP_TEST_GROUPED_GEMM") == "1":
        factory_options["use_grouped_gemm"] = True
    compute = deepseek_v41_ep_compute_fn(
        module=module, mesh=None, tp_mesh=None, cp_mesh=None, ep_mesh=mesh, **factory_options,
    )
    output = compute(module, hidden)
    output.backward(upstream)
    gradients = [hidden.grad, module.gate.weight.grad, module.experts.gate_up_proj.grad,
                 module.experts.down_proj.grad]
    gradients.extend(parameter.grad for parameter in module.shared_experts.parameters())
    return output, gradients


def test_deepseek_v41_chunk_moe_forward_backward() -> None:
    """Match whole-batch EP for fixed-count and fixed-size V4.1 token chunks."""
    device_type = os.environ.get("HP_TEST_DEVICE", "cpu")
    if device_type == "npu":
        import torch_npu  # noqa: F401  # pylint: disable=import-outside-toplevel,unused-import
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        raise ValueError(f"Chunk MoE ST requires two ranks, got world_size={world_size}")
    device = torch.device(device_type, local_rank) if device_type == "npu" else torch.device("cpu")
    if device_type == "npu":
        torch.npu.set_device(device)
    dist.init_process_group("hccl" if device_type == "npu" else "gloo")
    mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("ep",))
    try:
        config = DeepseekV4Config.from_dict({
            "hidden_size": 8, "moe_intermediate_size": 6, "num_hidden_layers": 1,
            "num_local_experts": 4, "num_experts_per_tok": 2, "mlp_layer_types": ["moe"],
            "swiglu_limit": 10.0, "scoring_func": "sigmoid", "routed_scaling_factor": 1.0,
            "router_aux_loss_coef": 0.0, "router_bias_update_rate": 0.0,
        })
        config.v41_vision_enabled = False
        dtype = torch.bfloat16 if os.environ.get("HP_TEST_DTYPE") == "bfloat16" else torch.float32
        torch.manual_seed(20261203)
        initial = _build_module(config, device, dtype)
        rank = dist.get_rank()
        local_experts = config.num_local_experts // world_size
        start = rank * local_experts
        end = start + local_experts
        generator = torch.Generator().manual_seed(20261204 + rank)
        hidden = torch.randn(1, 7, config.hidden_size, generator=generator).to(device=device, dtype=dtype)
        upstream = torch.randn(1, 7, config.hidden_size, generator=generator).to(device=device, dtype=dtype)

        reference = deepcopy(initial)
        for module in (reference, initial):
            module.experts.gate_up_proj = nn.Parameter(module.experts.gate_up_proj[start:end].clone())
            module.experts.down_proj = nn.Parameter(module.experts.down_proj[start:end].clone())
        reference_hidden = hidden.clone().requires_grad_()
        expected, expected_grads = _run_case(reference, mesh, reference_hidden, upstream, {})

        for options in ({"moe_num_chunks": 1}, {"moe_num_chunks": 2},
                        {"moe_num_chunks": 4}, {"moe_chunk_size": 3},
                        {"moe_num_chunks": 2, "chunk_moe_recompute": True},
                        {"moe_num_chunks": 4, "chunk_moe_recompute": True}):
            candidate = deepcopy(initial)
            candidate_hidden = hidden.clone().requires_grad_()
            actual, actual_grads = _run_case(candidate, mesh, candidate_hidden, upstream, options)
            _assert_parity(actual, expected, f"output with {options}", dtype)
            for index, (actual_grad, expected_grad) in enumerate(zip(actual_grads, expected_grads)):
                _assert_parity(actual_grad, expected_grad, f"gradient {index} with {options}", dtype)
            dist.barrier()
    finally:
        clear_device_mesh_cache()
        dist.destroy_process_group()
