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
"""mHC replacement entry points and family declarations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from hyper_parallel.components.modules.mhc._utils import (
    _mhc_parallel_spec, _num_stream, _required_attribute, _required_config_value, _validate_pipelined, mhc_sharding,
)
from hyper_parallel.components.modules.mhc.mega_mhc import MegaMhcModule
from hyper_parallel.components.modules.mhc.mhc_post import MhcPostModule
from hyper_parallel.components.modules.mhc.mhc_pre import MhcPreModule
from hyper_parallel.components.modules.mhc.pipelined_mhc import PipelinedMhcModule
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, SelectorSpec, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement


def _build_mhc_pre(member: type[MhcPreModule], *, config: Any, module: nn.Module | None,
                   context: Any) -> MhcPreModule:
    """Construct the predictor and retain its source parameters during replacement."""
    del context
    if module is None:
        return member(config)
    phi = _required_attribute(module, "phi")
    if not isinstance(phi, nn.Linear) or phi.bias is not None:
        raise TypeError("MhcPreModule requires a bias-free nn.Linear phi projection")
    num_stream = _num_stream(module)
    config = SimpleNamespace(
        num_stream=num_stream, hidden_size=phi.in_features // num_stream,
        sinkhorn_iters=int(_required_config_value(module, "mhc_recur_norm")),
        hc_eps=float(_required_attribute(module, "hc_eps")), norm_eps=float(_required_attribute(module, "norm_eps")),
        use_gamma=bool(_required_config_value(module, "mhc_use_gamma")),
    )
    with torch.device("meta"):
        result = member(config)
    result._adopt_source(module)  # pylint: disable=protected-access
    return result


def _build_mhc_post(member: type[MhcPostModule], *, config: Any, module: nn.Module | None,
                    context: Any) -> MhcPostModule:
    """Use the same stream-count constructor for fresh and replaced mixers."""
    del context
    if module is None:
        return member(config)
    result = member(SimpleNamespace(num_stream=_num_stream(module)))
    result.config = getattr(module, "config", None)
    result.train(module.training)
    return result


def _map_pipelined_mhc_options(*, optimized_modules: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    """Translate resolved settings for the pipelined mHC family."""
    return optimized_modules["pipelined_mhc"]


def _build_pipelined_mhc(
    member: type[PipelinedMhcModule], *, config: Any, module: nn.Module | None, context: Any,
    shifted: bool, megakernel: bool, token_tile: int,
) -> PipelinedMhcModule:
    """Initialize the selected boundary before installing the source coefficients."""
    del context, shifted, megakernel
    if module is None:
        config = copy(config)
        object.__setattr__(config, "token_tile", token_tile)
        return member(config)
    required = ("input_norm", "fn", "base", "scale", "hc_mult")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise TypeError(f"pipelined MHC source is missing required attributes: {missing}")
    if not all(isinstance(value, nn.Parameter) for value in (module.fn, module.base, module.scale)):
        raise TypeError("pipelined MHC fn/base/scale must be Parameters")
    if module.fn.ndim != 2:
        raise ValueError("pipelined MHC fn must be a matrix with stream-divisible input width")
    streams = int(module.hc_mult)
    if streams < 1:
        raise ValueError("num_stream must be a positive integer")
    config = SimpleNamespace(
        num_stream=streams, hidden_size=module.fn.shape[1] // streams,
        sinkhorn_iters=int(module.hc_sinkhorn_iters), hc_eps=float(module.hc_eps),
        norm_eps=1e-6, use_gamma=False,
        init_scale=getattr(module, "init_scale", 1.0), init_method_std=getattr(module, "init_method_std", 0.02),
        token_tile=token_tile,
    )
    with torch.device("meta"):
        result = member(config)
    result._adopt_source(module)  # pylint: disable=protected-access
    return result


def _build_mega_mhc(
    member: type[MegaMhcModule], *, config: Any, module: nn.Module | None, context: Any, backend: str,
) -> MegaMhcModule:
    """Construct the selected backend and reuse a loaded predictor when replacing it."""
    del context, backend
    if module is None:
        return member(config)
    config = SimpleNamespace(hidden_size=module.hidden_size, num_iters=module.num_iters, hc_eps=module.hc_eps,
                             norm_eps=module.norm_eps, token_tile=getattr(module, "token_tile", 32))
    with torch.device("meta"):
        result = member(config)
    result._adopt_source(module)  # pylint: disable=protected-access
    return result


@module_replacement
def MHCPre(  # pylint: disable=invalid-name
    config: Any = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Construct a tracked mhc_pre member without changing its execution contract."""
    return build_family(MHCPre, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mhc_pre", baseline=MHCPre,
    variants={"local": "hyper_parallel.components.modules.mhc.mhc_pre.MhcPreModule"}, default_variant="local",
    sharding=partial(mhc_sharding, inputs=("x",), outputs=("h_in", "h_post", "h_res", "residual"),
                     parameters=("phi.weight", "branch_alpha", "branch_beta", "norm_gamma")),
    parallel_spec=_mhc_parallel_spec, member_builder=_build_mhc_pre,
))


@module_replacement
def MHCPost(  # pylint: disable=invalid-name
    config: Any = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Construct a tracked mhc_post member without changing its execution contract."""
    return build_family(MHCPost, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mhc_post", baseline=MHCPost,
    variants={"local": "hyper_parallel.components.modules.mhc.mhc_post.MhcPostModule"}, default_variant="local",
    sharding=partial(mhc_sharding, inputs=("x", "residual", "h_post", "h_res"), outputs=("output",)),
    parallel_spec=_mhc_parallel_spec, member_builder=_build_mhc_post,
))


@module_replacement
def PipelinedMhc(  # pylint: disable=invalid-name
    config: Any = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Construct the pipelined member selected by the model config."""
    return build_family(PipelinedMhc, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="pipelined_mhc", baseline=PipelinedMhc,
    variants={"local": "hyper_parallel.components.modules.mhc.pipelined_mhc.PipelinedMhcModule",
              "shifted": "hyper_parallel.components.modules.mhc.pipelined_mhc.ShiftedPipelinedMhcModule",
              "shifted_npu": "hyper_parallel.components.modules.mhc.pipelined_mhc.MegaShiftedPipelinedMhcModule"},
    default_variant="local", selector_specs={
        "shifted": SelectorSpec(bool, False),
        "megakernel": SelectorSpec(bool, False),
    },
    variant_rules=(VariantRule({"shifted": True, "megakernel": False, "parallel": False}, "shifted"),
                   VariantRule({"shifted": True, "megakernel": True, "parallel": False}, "shifted_npu")),
    validate=_validate_pipelined,
    sharding=partial(mhc_sharding, inputs=("hidden_streams",), outputs=("pre", "post", "residual"),
                     parameters=("fn", "base", "scale"), parameter_modules=("input_norm",)),
    parallel_spec=_mhc_parallel_spec, member_builder=_build_pipelined_mhc,
    option_mapper=_map_pipelined_mhc_options,
))


def _map_mega_mhc_options(*, optimized_modules: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    """Translate the resolved MegaMhc backend into its family selector."""
    return {"backend": optimized_modules["mega_mhc"]["backend"]}


@module_replacement
def MegaMhc(  # pylint: disable=invalid-name
    config: Any = None, *, module: nn.Module | None = None, module_fqn: str = "",
    context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Build the shifted boundary selected by the model config."""
    return build_family(MegaMhc, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mega_mhc", baseline=MegaMhc,
    variants={"local": "hyper_parallel.components.modules.mhc.mega_mhc.MegaMhcModule",
              "fused": "hyper_parallel.components.modules.mhc.mega_mhc.FusedMegaMhcModule"},
    selector_specs={"backend": SelectorSpec(str, "torch")},
    default_variant="local",
    variant_rules=(VariantRule({"backend": "fused", "parallel": False}, "fused"),),
    sharding=partial(
        mhc_sharding,
        inputs=("previous_output", "residual", "previous_pre_mix", "previous_post_mix", "previous_residual_mix"),
        outputs=("updated", "pre", "post", "mixing", "block_input"),
        parameters=("phi", "alpha", "bias", "norm_weight"),
    ),
    parallel_spec=_mhc_parallel_spec, member_builder=_build_mega_mhc,
    option_mapper=_map_mega_mhc_options,
))
