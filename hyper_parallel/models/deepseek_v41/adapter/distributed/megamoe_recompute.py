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
"""FX-visible MegaMoe operators using the native executor for both phases."""

from itertools import count
from weakref import WeakValueDictionary

import torch
from torch.fx.node import _side_effectful_functions


_EXECUTORS: WeakValueDictionary[int, torch.nn.Module] = WeakValueDictionary()
_EXECUTOR_IDS = count()
# Nested autograd in the backward custom op needs PyTorch's internal dispatch keys.
_DEVICE_AUTOGRAD_KEYS = {
    "cpu": torch._C.DispatchKey.AutogradCPU,  # pylint: disable=protected-access
    "npu": torch._C.DispatchKey.AutogradPrivateUse1,  # pylint: disable=protected-access
}
_AUTOGRAD_OTHER = torch._C.DispatchKeySet(torch._C.DispatchKey.AutogradOther)  # pylint: disable=protected-access


def register_executor(executor: torch.nn.Module) -> int:
    """Return a process-local graph ID without owning the executor's lifetime."""
    executor_id = next(_EXECUTOR_IDS)
    _EXECUTORS[executor_id] = executor
    return executor_id


@torch.library.custom_op("hyper_parallel::megamoe_recompute_forward", mutates_args=())
def megamoe_recompute_forward(
    hidden: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor,
    gate_up: torch.Tensor, down: torch.Tensor, executor_id: int,
) -> torch.Tensor:
    """Return an owned result even when native no-grad execution reuses buffers."""
    with torch.no_grad():
        result = _EXECUTORS[executor_id](hidden, ids, probabilities, expert_weights=(gate_up, down))
        return result.clone(memory_format=torch.contiguous_format)


@megamoe_recompute_forward.register_fake
def _fake_forward(hidden, ids, probabilities, gate_up, down, executor_id):
    del ids, probabilities, gate_up, down, executor_id
    return torch.empty_like(hidden, memory_format=torch.contiguous_format)


@torch.library.custom_op("hyper_parallel::megamoe_recompute_backward", mutates_args=())
def _recompute_backward(
    grad_output: torch.Tensor, hidden: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor,
    gate_up: torch.Tensor, down: torch.Tensor, forward_output: torch.Tensor, executor_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay native MoE with the weights made available by the backward graph."""
    # Keep the EP submissions ordered, even if grad_output is independent of the forward result.
    del forward_output
    executor = _EXECUTORS[executor_id]
    device_key = torch._C.DispatchKeySet(_DEVICE_AUTOGRAD_KEYS[hidden.device.type])  # pylint: disable=protected-access
    # Custom-op kernels run below autograd dispatch. Restore it for the nested native
    # forward and VJP, while keeping the caller's other dispatch settings.
    include = torch._C._dispatch_tls_local_include_set()  # pylint: disable=protected-access
    # pylint: disable-next=protected-access
    exclude = torch._C._dispatch_tls_local_exclude_set() - (_AUTOGRAD_OTHER | device_key)
    with torch._C._ForceDispatchKeyGuard(include, exclude), torch.enable_grad():  # pylint: disable=protected-access
        inputs = tuple(t.detach().requires_grad_() for t in (hidden, probabilities, gate_up, down))
        tokens, probs, weight1, weight2 = inputs
        result = executor(tokens, ids, probs, expert_weights=(weight1, weight2))
        dh, dp, dw1, dw2 = torch.autograd.grad(
            result, inputs, grad_output, allow_unused=True, materialize_grads=True,
        )
    return dh.contiguous(), dp.contiguous(), dw1.contiguous(), dw2.contiguous()


@_recompute_backward.register_fake
def _fake_backward(grad_output, hidden, ids, probabilities, gate_up, down, forward_output, executor_id):
    del grad_output, ids, forward_output, executor_id
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format)
                 for t in (hidden, probabilities, gate_up, down))


def _save_inputs(ctx, inputs, output):
    hidden, ids, probabilities, gate_up, down, ctx.executor_id = inputs
    ctx.save_for_backward(hidden, ids, probabilities, gate_up, down, output)


def _backward_formula(ctx, grad_output):
    dh, dp, dw1, dw2 = _recompute_backward(grad_output, *ctx.saved_tensors, ctx.executor_id)
    return dh, None, dp, dw1, dw2, None


megamoe_recompute_forward.register_autograd(_backward_formula, setup_context=_save_inputs)

# The buffers and EP effects live in the executor rather than in tensor arguments.
_side_effectful_functions.update((
    torch.ops.hyper_parallel.megamoe_recompute_forward.default,
    torch.ops.hyper_parallel.megamoe_recompute_backward.default,
))
