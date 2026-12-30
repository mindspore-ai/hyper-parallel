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
"""DTensor adapters for the opt-in Ascend global RNG."""

import math
from typing import TYPE_CHECKING, Callable, Optional

import torch

from hyper_parallel.core.dtensor.layout import Layout, infer_slice_area_by_layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.ops.ascendc.philox import PhiloxRegion

if TYPE_CHECKING:
    from hyper_parallel.core.dtensor.random import OffsetBasedRNGTracker


GLOBAL_OPS = frozenset({
    "uniform_", "normal_", "kaiming_uniform_", "rand_like", "randn_like", "randint_like", "dropout",
})


def layout_slice(layout: Layout, shape: tuple) -> PhiloxRegion:
    """Resolve the same nested, possibly uneven slice used by distribute_tensor.

    Args:
        layout: Placement of the distributed tensor.
        shape: Global tensor shape.
    """
    if any(not isinstance(p, (Shard, Replicate)) for p in layout.placements):
        raise NotImplementedError("Global Philox requires rectangular Shard or Replicate placements")
    rank = layout.rank_list.index(layout.mesh.rank)
    bounds = infer_slice_area_by_layout(layout, rank, shape)
    return PhiloxRegion(tuple(shape), tuple(lo for lo, _ in bounds), tuple(hi - lo for lo, hi in bounds))


def enabled(tracker: Optional["OffsetBasedRNGTracker"]) -> bool:
    """Check whether the active tracker uses the single-device RNG mapping.

    Args:
        tracker: Process-wide DTensor tracker.
    """
    return tracker is not None and tracker.global_rng is True and tracker.distribute_region_enabled


def supports(tracker: Optional["OffsetBasedRNGTracker"], name: str, tensor: torch.Tensor) -> bool:
    """Check whether a random operator should use the Ascend implementation.

    Args:
        tracker: Process-wide DTensor tracker.
        name: Canonical operator name.
        tensor: Distributed input tensor.
    """
    return name in GLOBAL_OPS and enabled(tracker) and tensor.to_local().device.type == "npu"


def factory(op: Callable, layout: Layout, shape: tuple, options: dict) -> torch.Tensor:
    """Allocate a local output and reserve exactly one global draw.

    Args:
        op: Uniform or normal tensor factory.
        layout: Placement of the requested tensor.
        shape: Global tensor shape.
        options: Factory keyword arguments.
    """
    region = layout_slice(layout, shape)
    kwargs = dict(options)
    generator = kwargs.pop("generator", None)
    if kwargs.get("device") is None:
        kwargs["device"] = "npu"
    result = torch.empty(region.local_shape, **kwargs)
    if result.is_meta:
        return result
    return region.fill(result, "uniform" if op is torch.rand else "normal", (0., 1.), generator)


def _dropout(local, region, p=0.5, training=True, inplace=False):
    if not 0 <= p <= 1:
        raise ValueError(f"Invalid dropout probability {p}")
    if not training or p in (0, 1):
        return torch.nn.functional.dropout(local, p, training, inplace)
    if local.dtype not in (torch.float32, torch.float16, torch.bfloat16) or not local.is_contiguous():
        raise ValueError("Global dropout requires a contiguous floating point NPU tensor")
    vector_size = math.gcd(math.prod(region.shape), 16 // local.element_size())
    # Keep scaling in float32 until the final cast, just like CANN DropoutV3.
    scale = torch.empty(local.shape, dtype=torch.float32, device=local.device)
    region.fill(scale, "dropout", (1. - p, 0.), vector_size=vector_size)
    if inplace:
        return local.mul_(scale)
    return (local * scale).to(local.dtype)


def _like(name, local, region, args, kwargs):
    generator = kwargs.pop("generator", None)
    if name == "randint_like":
        low = kwargs.pop("low", 0)
        high = kwargs.pop("high", None)
        if len(args) == 2:
            low, high = args
        elif args and high is None:
            high = args[0]
        elif args:
            low = args[0]
        distribution, params = "integer", (low, high)
    else:
        distribution = "uniform" if name == "rand_like" else "normal"
        params = (0., 1.)
    return region.fill(torch.empty_like(local, **kwargs), distribution, params, generator)


def _kaiming_bounds(shape, a=0, mode="fan_in", nonlinearity="leaky_relu"):
    if len(shape) < 2 or mode.lower() not in ("fan_in", "fan_out"):
        raise ValueError("Kaiming requires at least two dimensions and fan_in or fan_out")
    fan = shape[1 if mode.lower() == "fan_in" else 0] * math.prod(shape[2:])
    std = torch.nn.init.calculate_gain(nonlinearity, a) / math.sqrt(fan)
    bound = math.sqrt(3.) * std
    return -bound, bound


def _initialize(name, local, region, args, kwargs):
    generator = kwargs.pop("generator", None)
    if name == "kaiming_uniform_":
        if 0 in region.shape:
            return local
        params = _kaiming_bounds(region.shape, *args, **kwargs)
    else:
        if name == "normal_":
            defaults = (kwargs.pop("mean", 0.), kwargs.pop("std", 1.))
        else:
            defaults = (kwargs.pop("a", kwargs.pop("from", 0.)), kwargs.pop("b", kwargs.pop("to", 1.)))
        if kwargs:
            raise TypeError(f"Unexpected {name} parameters {tuple(kwargs)}")
        params = (*args, *defaults[len(args):])
    return region.fill(local, "normal" if name == "normal_" else "uniform", params, generator)


def dispatch(name: str, op: Callable, tensor: torch.Tensor, args: tuple, kwargs: dict) -> torch.Tensor:
    """Run an enabled DTensor operator using its global layout and local storage.

    Args:
        name: Canonical operator name.
        op: Original callable.
        tensor: Distributed input tensor.
        args: Original positional arguments.
        kwargs: Original keyword arguments.
    """
    local = tensor.to_local()
    region = layout_slice(tensor.layout, tensor.shape)
    options = dict(kwargs)
    options.pop("input", None)
    options.pop("tensor", None)
    if name == "dropout":
        result = _dropout(local, region, *args[1:], **options)
    elif name.endswith("_like"):
        result = _like(name, local, region, args[1:], options)
    else:
        if op in (torch.Tensor.normal_, torch.Tensor.uniform_) and torch.is_grad_enabled() and local.requires_grad:
            raise RuntimeError("Initialize trainable tensors under torch.no_grad()")
        _initialize(name, local, region, args[1:], options)
        return tensor
    if result is local:
        return tensor
    return type(tensor).from_local_with_layout(result, tensor.layout, shape=tensor.shape)
