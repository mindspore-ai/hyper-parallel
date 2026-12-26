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
"""Compare PIK to PyTorch rowwise tensor parallelism using two CPU ranks."""
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import RowwiseParallel, parallelize_module

from hyper_parallel.components.parallelism_invariant.row_parallel_linear import (
    PikContext, PikPlan, linear, pik_linear, reduction,
)


def _add_rank_roots(partials: torch.Tensor) -> torch.Tensor:
    """Only the two-leaf Triton kernel is device-specific. Both roots are FP32."""
    left, right = partials.unbind()
    return left + right


def _check_projection(mesh: DeviceMesh, sequence_parallel: bool) -> None:
    """Compare local shards with the same logical loss on the replicated PyTorch output."""
    rank = dist.get_rank()
    torch.manual_seed(314)
    projection = torch.nn.Linear(16, 8).bfloat16().float()
    inputs = (torch.randn(2, 6, 16) / 4).bfloat16()
    local_input = inputs.chunk(2, dim=-1)[rank].contiguous().requires_grad_()
    parameters = projection.state_dict()
    local_weight = parameters["weight"].chunk(2, dim=1)[rank].bfloat16().requires_grad_()
    bias = parameters["bias"].clone().requires_grad_()

    # Replicated PyTorch outputs expect a complete dY. PIK consumers contribute
    # either different partial derivatives or disjoint sequence slices.
    contributions = (torch.randn(2, 2, 6, 8) / 4).bfloat16()
    full_gradient = contributions.sum(dim=0)
    local_gradient = full_gradient.chunk(2, dim=1)[rank] if sequence_parallel else contributions[rank]
    original_gradient = local_gradient.clone()

    reference = parallelize_module(projection, mesh, RowwiseParallel())
    reference_input = local_input.detach().float().requires_grad_()
    expected = reference(reference_input)
    expected.backward(full_gradient.float())
    if sequence_parallel:
        expected = expected.chunk(2, dim=1)[rank]

    # The CPU reference bypasses the NPU input check and replaces the Triton tree.
    # Public PIK sharding checks, BF16 BMM and distributed autograd still run.
    context = PikContext(PikPlan(num_leaves=2), 16, 8, mesh.get_group(), 2, rank, 0,
                         sequence_parallel=sequence_parallel, sequence_dim=1)
    with patch.object(linear, "_validate_input_tensors"), patch.object(reduction, "_run_tree", _add_rank_roots):
        actual = pik_linear(local_input, local_weight, bias, context=context)
    actual.backward(local_gradient)

    torch.testing.assert_close(local_gradient, original_gradient, rtol=0, atol=0)
    # BF16 rounds each partial GEMM, the tree root and the bias addition.
    # An absolute floor covers cancellation near zero.
    for result, target in (
        (actual, expected),
        (local_input.grad, reference_input.grad),
        (local_weight.grad, reference.weight.grad.to_local()),
        (bias.grad, reference.bias.grad.full_tensor()),
    ):
        torch.testing.assert_close(result.float(), target, rtol=0.016, atol=0.004)


def test_pik_gradients() -> None:
    """Use the same group for replicated outputs and disjoint sequence slices."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (2,))
        _check_projection(mesh, sequence_parallel=False)
        _check_projection(mesh, sequence_parallel=True)
    finally:
        dist.destroy_process_group()
