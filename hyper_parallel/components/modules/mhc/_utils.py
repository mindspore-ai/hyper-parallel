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
from typing import Any

from torch import nn

from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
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


def _mhc_layout(module: nn.Module, context: Any, input_names: tuple[str, ...],
                output_names: tuple[str, ...], parameter_names: set[str]) -> ModuleShardingSpec:
    """Keep complete stream/coefficient features while following the local token shard."""
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes["tp"] > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    params = {}
    for name, _ in module.named_parameters():
        if name not in parameter_names:
            raise ValueError(f"MHC parameter {name!r} has no declared sharding role")
        params[name] = dict(replicated)
    return ModuleShardingSpec(
        params=params,
        in_src={name: dict(tokens) for name in input_names},
        in_dst={name: dict(tokens) for name in input_names},
        out_src={name: dict(tokens) for name in output_names},
        out_dst={name: dict(tokens) for name in output_names},
        out_names=output_names, is_boundary=True,
    )


def mhc_pre_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                     context: Any) -> ModuleShardingSpec:
    """Own pre coefficients and optional gamma; keep all four outputs token-aligned.

    Example:
        With TP=2, CP=2 and sequence parallel enabled, every existing parameter
        (``phi.weight``, ``branch_alpha``, ``branch_beta``, optional ``norm_gamma``)
        has ``{tp: Replicate(), cp: Replicate()}``. Input ``x`` and outputs
        ``hidden_states``, ``h_post``, ``h_res``, ``residual`` all have
        ``{tp: Shard(1), cp: Shard(1)}`` in both source and destination layouts.
        Without sequence parallel the TP token placement is Replicate; inactive
        CP replicates tokens. Stream and coefficient dimensions remain complete.
    """
    del module_fqn, member
    return _mhc_layout(module, context, ("x",), ("hidden_states", "h_post", "h_res", "residual"),
                       {"phi.weight", "branch_alpha", "branch_beta", "norm_gamma"})


def mhc_post_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                      context: Any) -> ModuleShardingSpec:
    """Align block output, residual and both mixing coefficients on the token shard.

    Inputs ``x``, ``residual``, ``h_post`` and ``h_res`` and output ``hidden_states``
    use the same CP/SP token placements as MHC pre. This module owns no parameters.
    """
    del module_fqn, member
    return _mhc_layout(module, context, ("x", "residual", "h_post", "h_res"), ("hidden_states",), set())


def _validate_mhc_layout(sharding: ModuleShardingSpec, expected: ModuleShardingSpec) -> None:
    """Reject feature sharding and inconsistent coefficient computation layouts."""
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
                    if placement not in (Replicate(), Shard(1)):
                        raise ValueError("MHC external TP token ports support Replicate or Shard(1)")
                elif placement != placements.get(axis, Replicate()):
                    raise ValueError(f"MHC unsupported {field} layout for {name!r} on {axis}")


def validate_mhc_pre_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Preserve pre parameter replication and coefficient token ownership after overrides."""
    _validate_mhc_layout(sharding, mhc_pre_sharding(module=module, module_fqn="", member=None, context=context))


def validate_mhc_post_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Preserve post input alignment after overrides."""
    _validate_mhc_layout(sharding, mhc_post_sharding(module=module, module_fqn="", member=None, context=context))


def pipelined_mhc_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                           context: Any) -> ModuleShardingSpec:
    """Own every coefficient matrix and keep token-local coefficient outputs aligned."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes["tp"] > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    outputs = {name: dict(tokens) for name in ("pre", "post", "residual")}
    return ModuleShardingSpec(
        params={name: dict(replicated) for name, _ in module.named_parameters()},
        in_src={"hidden_streams": dict(tokens)}, in_dst={"hidden_streams": dict(tokens)},
        out_src=outputs, out_dst={name: dict(value) for name, value in outputs.items()},
        out_names=("pre", "post", "residual"), is_boundary=True,
    )


def _validate_pipelined(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Reject fused execution without the matching shifted boundary protocol."""
    del config, module, context
    if member.selectors["use_fused_ops"] and not member.selectors["shifted"]:
        raise ValueError("Native pipelined mHC requires shifted=True")
    if member.selectors["use_fused_ops"] and any(member.axis_sizes[axis] > 1 for axis in ("tp", "cp")):
        raise NotImplementedError("Native shifted mHC requires TP=CP=1 until its advance boundary is qualified")
