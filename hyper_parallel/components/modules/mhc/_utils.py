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
"""Validation and layout contracts shared by mHC implementations."""
from __future__ import annotations

from math import isfinite
from collections.abc import Callable
from functools import partial
from typing import Any

from torch import nn

from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


def _required_attribute(module: nn.Module, name: str) -> Any:
    """Return a required source-module attribute."""
    if not hasattr(module, name):
        raise TypeError(f"{module.__class__.__name__} is missing required attribute '{name}'")
    return getattr(module, name)


def _required_config_value(module: nn.Module, name: str) -> Any:
    """Return a required value from the source module or its config."""
    if hasattr(module, name):
        return getattr(module, name)
    config = getattr(module, "config", None)
    if config is None or not hasattr(config, name):
        raise TypeError(f"{module.__class__.__name__} is missing required MHC setting '{name}'")
    return getattr(config, name)


def _num_stream(module: nn.Module) -> int:
    """Return and validate the source module's residual-stream count."""
    value = getattr(module, "num_stream", None)
    if value is None:
        value = _required_config_value(module, "mhc_num_stream")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"MHC num_stream must be a positive integer, but got {value}")
    return value


def _parameter(module: nn.Module, name: str) -> nn.Parameter:
    """Return a required source parameter."""
    value = _required_attribute(module, name)
    if not isinstance(value, nn.Parameter):
        raise TypeError(f"MHC attribute '{name}' must be an nn.Parameter")
    return value


def _validate_parameter_layout(phi: nn.Linear, parameters: tuple[nn.Parameter, ...]) -> None:
    """Validate that MHC parameters share the projection's device and dtype."""
    for parameter in parameters:
        if parameter.device != phi.weight.device or parameter.dtype != phi.weight.dtype:
            raise ValueError("MHC projection and branch parameters must share device and dtype")


def _validate_settings(num_stream: int, hidden_size: int | None = None, sinkhorn_iters: int = 20,
                       hc_eps: float = 1e-6, norm_eps: float = 1e-6, use_gamma: bool = False) -> None:
    """Validate logical settings independently of the caller's config class."""
    sizes = {"num_stream": num_stream}
    if hidden_size is not None:
        sizes.update(hidden_size=hidden_size, sinkhorn_iters=sinkhorn_iters)
    for name, value in sizes.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("hc_eps", hc_eps), ("norm_eps", norm_eps)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not isinstance(use_gamma, bool):
        raise TypeError("use_gamma must be bool")


def mhc_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any,
                 inputs: tuple[str, ...], outputs: tuple[str, ...], parameters: tuple[str, ...] = (),
                 parameter_modules: tuple[str, ...] = ()) -> ModuleShardingSpec:
    """Replicate declared coefficients and child parameters; preserve token-local ports."""
    del module_fqn, member
    parameter_names = set(parameters)
    for prefix in parameter_modules:
        parameter_names.update(f"{prefix}.{name}" for name, _ in module.get_submodule(prefix).named_parameters())
    unknown = set(dict(module.named_parameters())) - parameter_names
    if unknown:
        raise ValueError(f"MHC parameters have no declared sharding role: {sorted(unknown)}")
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes["tp"] > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    return ModuleShardingSpec(
        params={name: dict(replicated) for name, _ in module.named_parameters()},
        in_src={name: dict(tokens) for name in inputs}, in_dst={name: dict(tokens) for name in inputs},
        out_src={name: dict(tokens) for name in outputs}, out_dst={name: dict(tokens) for name in outputs},
        out_names=outputs, is_boundary=True,
    )


def validate_mhc_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any,
                        provider: Callable[..., ModuleShardingSpec], shifted: bool = False) -> None:
    """Reject unsupported computation layouts after explicit user overrides."""
    expected = provider(module=module, module_fqn="", member=None, context=context)
    if not sharding.is_boundary or sharding.out_names != expected.out_names:
        raise ValueError("MHC requires its declared output boundary and names")
    for field in ("params", "in_src", "in_dst", "out_src", "out_dst"):
        actual, required = getattr(sharding, field), getattr(expected, field)
        if actual is None or set(actual) != set(required):
            raise ValueError(f"MHC must declare every {field} port or parameter")
        for name, placements in required.items():
            for axis in set(actual[name]) | set(placements):
                placement = actual[name].get(axis, Replicate())
                if axis == "tp" and field in ("in_src", "out_dst"):
                    # advance bypasses forward, so all shifted state must keep
                    # the same token ownership across coefficient prediction.
                    if shifted and placement != placements.get(axis, Replicate()):
                        raise ValueError("Shifted MHC advance requires unchanged TP token layouts")
                    if placement not in (Replicate(), Shard(1)):
                        raise ValueError("MHC external TP token ports support Replicate or Shard(1)")
                elif placement != placements.get(axis, Replicate()):
                    raise ValueError(f"MHC unsupported {field} layout for {name!r} on {axis}")


def _mhc_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Validate owned layouts without introducing a communication owner."""
    del module
    return ParallelModuleSpec(f"{member.family.name}.local",
                              validate=partial(validate_mhc_layout, provider=member.sharding,
                                               shifted=member.selectors.get("shifted", False)))


def _validate_pipelined(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Reject fused execution without the matching shifted boundary protocol."""
    del config, module, context
    if member.selectors["megakernel"] and not member.selectors["shifted"]:
        raise ValueError("Native pipelined mHC requires shifted=True")
