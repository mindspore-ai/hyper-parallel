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
"""Shared FSDP regression for gradients that alias one gathered parameter."""

from typing import Any

import torch


class SavedSiblingLoss(torch.autograd.Function):
    """Return an early view as the gradient after writing through its sibling."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, read_weight: bool) -> torch.Tensor:
        """Mutate the gathered copy before saving the first view."""
        saved = torch.ops.aten._unsafe_view.default(weight, [2])
        torch.ops.aten._unsafe_view.default(weight, [2]).add_(1.0)
        ctx.save_for_backward(saved)
        return (weight if read_weight else saved).square().sum() / 2

    @staticmethod
    def backward(ctx: Any, _cotangent: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the written value for the unit cotangent."""
        return ctx.saved_tensors[0], None


class _SaveAfterLoss(torch.autograd.Function):
    """Save a parameter slice after the last forward computation."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor) -> torch.Tensor:
        """Construct the saved alias only after computing the loss."""
        loss = weight.square().sum() / 2
        ctx.save_for_backward(weight[:])
        return loss

    @staticmethod
    def backward(ctx: Any, _cotangent: torch.Tensor) -> torch.Tensor:
        """Return the saved slice for the unit cotangent."""
        return ctx.saved_tensors[0]


class LateSliceLoss(torch.nn.Module):
    """Keep the late slice in a traced forward module scope."""

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Compute the sole scalar loss."""
        return _SaveAfterLoss.apply(weight)


def check_late_slices(module: torch.fx.GraphModule) -> None:
    """Ensure even an unused forward slice executes before its storage is freed."""
    nodes = list(module.graph.nodes)
    loss = nodes[-1].args[0][0]
    forward, backward = [n for n in nodes if n.target == torch.ops.aten.slice.Tensor]
    assert loss < forward
    for view, suffix in ((forward, ""), (backward, "_backward")):
        wait = view.args[0]
        assert wait.target == torch.ops._c10d_functional.wait_tensor
        assert wait.args[0].meta["comm_type"] == "fsdp_all_gather" + suffix
        assert bool(view.meta.get("autograd_backward")) == bool(suffix)
        free, = [n for n in wait.users if n.meta.get("comm_type") == "fsdp_reshard_free" + suffix]
        assert wait < view < free
        if view is forward:
            assert free < backward.args[0]
        else:
            assert view.users and all(view < user < free for user in view.users)


class _CrossProduct(torch.autograd.Function):
    """Return two saved views as gradients in reverse creation order."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Save both operands of each product without copying."""
        ctx.save_for_backward(a, b, x, y)
        return (a * y + b * x).sum()

    @staticmethod
    def backward(ctx: Any, _cotangent: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The sole scalar root receives a unit cotangent."""
        return ctx.saved_tensors[::-1]


def shared_view_loss(model: torch.nn.Module) -> torch.Tensor:
    """Use two independent aliases of w as the gradients of a and b."""
    x = torch.ops.aten._unsafe_view.default(model.w, [2])
    y = torch.ops.aten._unsafe_view.default(model.w, [2])
    return _CrossProduct.apply(model.a, model.b, x, y)


def rebound_view_loss(model: torch.nn.Module) -> torch.Tensor:
    """Bind a temporary to the parameter without differentiating through set_."""
    with torch.no_grad():
        temporary = torch.empty_like(model.w).set_(model.w)
    return (temporary * model.w).sum()


def functional_set_loss(model: torch.nn.Module) -> torch.Tensor:
    """Bind a temporary or a separate parameter to the gathered source."""
    with torch.no_grad():
        base = model.other if hasattr(model, "other") else torch.empty_like(model.w)
        bound = torch.ops.aten.set.source_Tensor(base, model.w)
    result = (bound * model.w).sum()
    return result + model.other.sum() if hasattr(model, "other") else result


def bind_input_loss(model: torch.nn.Module, source: torch.Tensor) -> torch.Tensor:
    """Expose the gathered storage through a caller-owned tensor."""
    with torch.no_grad():
        source.set_(model.w)
    return (source + model.w).sum()


def check_bound_input(module: torch.fx.GraphModule) -> None:
    """The caller still owns the rebound input after the last FX reader."""
    binding, = [n for n in module.graph.nodes if n.target == torch.ops.aten.set_.source_Tensor]
    target, wait = binding.args
    assert target.op == "placeholder"
    assert wait.target == torch.ops._c10d_functional.wait_tensor
    assert wait.args[0].meta["comm_type"] == "fsdp_all_gather"
    assert any(n.target == torch.ops.aten.add.Tensor for n in binding.users)
    assert not any(n.meta.get("comm_type", "").startswith("fsdp_reshard_free") for n in module.graph.nodes)


def rebound_parameter_loss(model: torch.nn.Module, source: torch.Tensor | None = None) -> torch.Tensor:
    """Read a gathered object after rebinding it to a clone or caller input."""
    with torch.no_grad():
        model.w.set_(model.w.clone() if source is None else source)
    return model.w.sum()


def check_rebound_parameter(module: torch.fx.GraphModule) -> None:
    """The gathered object no longer owns the storage after set_."""
    binding, = [n for n in module.graph.nodes if n.target == torch.ops.aten.set_.source_Tensor]
    wait = binding.args[0]
    assert wait.target == torch.ops._c10d_functional.wait_tensor
    assert wait.args[0].meta["comm_type"] == "fsdp_all_gather"
    assert any(n.target == torch.ops.aten.sum.default for n in binding.users)
    assert not any(n.meta.get("comm_type", "").startswith("fsdp_reshard_free") for n in wait.users)


def check_rebound_readers(module: torch.fx.GraphModule, functional: bool = False) -> None:
    """Reject repeated set_ or premature release before executing either multiply."""
    target = torch.ops.aten.set.source_Tensor if functional else torch.ops.aten.set_.source_Tensor
    binding, = [n for n in module.graph.nodes if n.target == target]
    for operand in binding.all_input_nodes:
        for user in operand.users:
            if user.meta.get("comm_type", "").startswith("fsdp_reshard_free"):
                assert binding < user
    wait = binding.args[1]
    assert wait.target == torch.ops._c10d_functional.wait_tensor
    assert wait.args[0].meta["comm_type"] == "fsdp_all_gather"
    forward, backward = [n for n in module.graph.nodes if n in binding.users and n.target == torch.ops.aten.mul.Tensor]
    assert wait in forward.args and not forward.meta.get("autograd_backward")
    assert backward.meta.get("autograd_backward")
    assert wait < binding < forward < backward
    for user in wait.users:
        if user.meta.get("comm_type") in ("fsdp_reshard_free", "fsdp_reshard_free_backward"):
            assert backward < user


def lifted_view_loss(model: torch.nn.Module) -> torch.Tensor:
    """Square a lifted alias of the gathered parameter."""
    view = torch.ops.aten._unsafe_view.default(model.w, [2])
    return torch.ops.aten.lift.default(view).square().sum() / 2


def dequantized_view_loss(model: torch.nn.Module) -> torch.Tensor:
    """Use the FP32 conversion as a detached backward operand."""
    view = torch.ops.aten._unsafe_view.default(model.w, [2])
    return (view.detach().dequantize() * model.w).sum()


def _dequantize_view(value: torch.fx.Node) -> torch.fx.Node:
    """Trace either FX lowering of detach back to the original view."""
    aten = torch.ops.aten
    aliases = (aten.detach.default, aten.alias.default)
    view = value.args[0]
    assert view.target in aliases
    while view.target in aliases:
        view = view.args[0]
    assert view.target == aten._unsafe_view.default
    return view


def check_identity_readers(
    module: torch.fx.GraphModule, dequantize: bool = False, independent: bool = False
) -> None:
    """Verify both reads use live gathered storage before executing the graph."""
    nodes = list(module.graph.nodes)
    aten = torch.ops.aten
    target = aten.dequantize.self if dequantize else aten.lift.default
    values = [n for n in nodes if n.target == target]
    if dequantize and independent and len(values) < 2:
        # A backend may lower the conversion to a copy. Only an independent
        # result can serve both multiplications across the forward release.
        first, last = [n for n in nodes if n.target == aten.mul.Tensor]
        value, = set(first.all_input_nodes).intersection(last.all_input_nodes)
        assert value.target in (target, aten._to_copy.default, aten.clone.default)
        view = _dequantize_view(value)
        wait = view.args[0]
        assert wait.target == torch.ops._c10d_functional.wait_tensor
        assert wait.args[0].meta["comm_type"] == "fsdp_all_gather"
        free, = [n for n in wait.users if n.meta.get("comm_type") == "fsdp_reshard_free"]
        assert wait in first.all_input_nodes and wait < view < value < first < free < last
        assert not first.meta.get("autograd_backward") and last.meta["autograd_backward"]
        return
    forward, backward = values
    for identity, suffix in ((forward, ""), (backward, "_backward")):
        view = _dequantize_view(identity) if dequantize else identity.args[0]
        assert view.target == torch.ops.aten._unsafe_view.default
        wait = view.args[0]
        assert wait.target == torch.ops._c10d_functional.wait_tensor
        assert wait.args[0].meta["comm_type"] == "fsdp_all_gather" + suffix
        free, = [n for n in wait.users if n.meta.get("comm_type") == "fsdp_reshard_free" + suffix]
        reader, = identity.users
        assert reader.target == (aten.mul.Tensor if dequantize else aten.pow.Tensor_Scalar)
        assert bool(reader.meta.get("autograd_backward")) == bool(suffix)
        assert wait < view < identity < reader < free
        if identity is forward:
            if dequantize:
                assert wait in reader.all_input_nodes
            backward_view = _dequantize_view(backward) if dequantize else backward.args[0]
            assert free < backward_view.args[0]


def unsafe_split_loss(model: torch.nn.Module, with_sizes: bool = False) -> torch.Tensor:
    """Read both unannotated split views in forward and backward."""
    view = torch.ops.aten._unsafe_view.default(model.w, [2])
    if with_sizes:
        left, right = torch.ops.aten.unsafe_split_with_sizes.default(view, [1, 1])
    else:
        left, right = torch.ops.aten.unsafe_split.Tensor(view, 1)
    return (left.square().sum() + right.square().sum()) / 2


def output_view_loss(model: torch.nn.Module, swap: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return a gathered parameter view as the loss or a named metric."""
    view = model.w[0]
    independent = torch.ones(2, device=model.w.device).add_(model.w)[1]
    return (independent, {"aux": view}) if swap else (view, {"aux": independent})
