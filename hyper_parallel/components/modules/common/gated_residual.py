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
"""Common Gated Residual (HyperConnection) module family.

The implementation follows the Gated Residual reference contract. A hyper state is
stored as ``[..., hc_count * hidden_size]`` and is interpreted as
``[..., hc_count, hidden_size]``.  ``forward`` is source-compatible with the
reference module: a mixer without injection returns ``mixed_input``; a mixer
with injection returns ``(mixed_input, hyper_input, injection_weights)``.

The model applies each block output to the residual streams using the returned
injection weights, matching the reference model's responsibility boundary.
``combine`` exposes that same residual update as an optional convenience API.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.functional import gated_residual
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read one optional field from a model configuration."""
    return getattr(config, name, default) if config is not None else default


def _positive_int(value: Any, name: str) -> int:
    """Validate a positive integer configuration field."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"GatedResidual {name} must be a positive integer")
    return value


def _positive_float(value: Any, name: str) -> float:
    """Validate a finite positive floating-point configuration field."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"GatedResidual {name} must be finite and positive")
    return float(value)


class _GroupedOffsetRMSNorm(nn.Module):
    """Zero-centered RMSNorm applied independently to each residual stream."""

    def __init__(self, hidden_size: int, group_size: int, eps: float) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError("GatedResidual hidden_size must be divisible by group_size")
        self.eps = eps
        self.group_size = group_size
        # Initialize gamma to zero and apply it as (1 + gamma).
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize each ``group_size`` slice in FP32 and restore input dtype."""
        input_dtype = hidden_states.dtype
        values = hidden_states.float().unflatten(
            -1, (hidden_states.shape[-1] // self.group_size, self.group_size)
        )
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        scaled = normalized * (
            1.0 + self.weight.float().unflatten(-1, (self.weight.numel() // self.group_size, self.group_size))
        )
        return scaled.flatten(-2).to(input_dtype)


class GatedResidualModule(nn.Module):
    """Configurable Gated Residual module family member."""

    def __init__(
        self,
        *,
        config: Any = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        use_combine: bool | None = None,
        backend: str | None = None,
    ) -> None:
        """Construct from config or adopt an existing Transformers module.

        ``use_combine`` is inferred from a source module's
        ``block_inject_weight``.  For direct construction it defaults to true;
        the final model mixer can pass ``use_combine=False``.
        """
        super().__init__()
        del module_fqn, context
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")

        source_config = config if config is not None else getattr(module, "config", None)
        self.config = source_config
        configured_backend = (backend if backend is not None
                              else _config_value(source_config, "gated_residual_backend"))
        if configured_backend is None:
            configured_backend = _config_value(source_config, "gated_res_backend")
        if configured_backend is None:
            configured_backend = _config_value(module, "backend", "eager")
        if configured_backend not in ("eager", "torch", "ascendc", "cann"):
            raise ValueError("GatedResidual backend must be eager or ascendc")
        self.backend = "eager" if configured_backend in ("eager", "torch") else "ascendc"
        if module is not None:
            self._adopt_source(module, use_combine)
            return

        self.hidden_size = _positive_int(_config_value(config, "hidden_size"), "hidden_size")
        self.hc_count = _positive_int(_config_value(config, "hc_count", 4), "hc_count")
        self.hc_lowrank = _positive_int(_config_value(config, "hc_lowrank", 320), "hc_lowrank")
        eps = _positive_float(_config_value(config, "rms_norm_eps", 1e-6), "rms_norm_eps")
        self.use_combine = True if use_combine is None else use_combine
        if not isinstance(self.use_combine, bool):
            raise TypeError("GatedResidual use_combine must be bool")
        self.hc_norm = _GroupedOffsetRMSNorm(self.hyper_hidden_size, self.hidden_size, eps)
        self.input_mix_weight_down = nn.Linear(self.hyper_hidden_size, self.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(self.hc_lowrank, self.hyper_hidden_size, bias=False)
        if self.use_combine:
            self.block_inject_weight = nn.Linear(self.hyper_hidden_size, self.hc_count, bias=False)

    @property
    def hyper_hidden_size(self) -> int:
        """Return the flattened residual-stream width."""
        return self.hc_count * self.hidden_size

    def combine(
        self,
        block_output: torch.Tensor,
        hyper_input: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a block output to all residual streams using mixer weights.

        The method is an optional convenience for model code. Callers may
        instead apply this equation themselves, as the reference decoder does.
        """
        if not self.use_combine:
            raise RuntimeError("GatedResidual combine is unavailable when use_combine=False")
        if block_output.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected block output width {self.hidden_size}, got {block_output.shape[-1]}"
            )
        if hyper_input.shape[-1] != self.hyper_hidden_size:
            raise ValueError(
                f"Expected {self.hyper_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}"
            )
        if injection_weights.shape[-1] != self.hc_count:
            raise ValueError(
                f"Expected {self.hc_count} injection weights, got {injection_weights.shape[-1]}"
            )
        leading_shape = block_output.shape[:-1]
        if hyper_input.shape[:-1] != leading_shape or injection_weights.shape[:-1] != leading_shape:
            raise ValueError("GatedResidual block output, hyper input, and injection weights must align")

        streams = hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
        injected = block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return (streams + injected).flatten(-2)

    def _adopt_source(self, module: nn.Module, use_combine: bool | None) -> None:
        """Retain source children and parameter identities during replacement."""
        required = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
        if any(not hasattr(module, name) for name in required):
            raise TypeError("GatedResidual source must expose hc_norm and input-mix projections")
        self.hc_norm = module.hc_norm
        self.input_mix_weight_down = module.input_mix_weight_down
        self.input_mix_weight_up = module.input_mix_weight_up
        source_inject = getattr(module, "block_inject_weight", None)
        inferred = source_inject is not None
        self.use_combine = inferred if use_combine is None else use_combine
        if not isinstance(self.use_combine, bool):
            raise TypeError("GatedResidual use_combine must be bool")
        if self.use_combine:
            if source_inject is None:
                raise ValueError("GatedResidual source has no block_inject_weight")
            self.block_inject_weight = source_inject

        self.hc_count = _positive_int(getattr(module, "hc_count", None), "hc_count")
        self.hidden_size = _positive_int(getattr(module, "hidden_size", None), "hidden_size")
        self.hc_lowrank = _positive_int(
            getattr(module.input_mix_weight_down, "out_features", None), "hc_lowrank"
        )
        expected = self.hyper_hidden_size
        if module.input_mix_weight_down.in_features != expected:
            raise ValueError("GatedResidual source down projection has incompatible input width")
        if (
            module.input_mix_weight_up.in_features != self.hc_lowrank
            or module.input_mix_weight_up.out_features != expected
        ):
            raise ValueError("GatedResidual source up projection has incompatible shape")
        if self.use_combine and module.block_inject_weight.out_features != self.hc_count:
            raise ValueError("GatedResidual source injection projection has incompatible shape")
        self.train(module.training)

    def forward(
        self, hyper_input: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the source-compatible mixer contract using the selected backend."""
        if hyper_input.shape[-1] != self.hyper_hidden_size:
            raise ValueError(
                f"Expected {self.hyper_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}"
            )
        weight_gate = self.block_inject_weight.weight if self.use_combine else None
        compute_input = hyper_input
        if self.backend == "ascendc" and hyper_input.dtype == torch.float32:
            # PLE and residual additions can promote activations to FP32 even
            # with BF16 FSDP weights. Only the fused mixer uses the compute dtype;
            # the residual bypass retains the original tensor and its gradient.
            device_type = hyper_input.device.type
            compute_dtype = (torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type)
                             else self.input_mix_weight_down.weight.dtype)
            compute_input = hyper_input.to(compute_dtype)
        mixed, injection = gated_residual(
            compute_input,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            weight_gate,
            channels=self.hc_count,
            gamma=self.hc_norm.weight,
            eps=self.hc_norm.eps,
            backend=self.backend,
        )
        mixed = mixed.to(hyper_input.dtype)
        if not self.use_combine:
            return mixed
        if injection is None:
            raise RuntimeError("GatedResidual combine requires injection weights")
        return mixed, hyper_input, injection.to(hyper_input.dtype)


def gated_residual_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Declare explicit replicated parameter and sequence-token layouts.

    The eager family currently keeps all projections replicated under TP.  This
    is intentional: splitting the down projection requires an all-reduce between
    the down and up projections, which is not implicit in a module boundary.
    The declaration therefore preserves correctness while leaving a future
    collective-aware TP member free to introduce the Transformers rowwise plan.
    """
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes.get("tp", 1) > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    params = {name: dict(replicated) for name, _ in module.named_parameters()}
    outputs = (
        ("mixed_input", "hyper_input", "injection_weights")
        if getattr(module, "use_combine", False)
        else ("output",)
    )
    output_layout = {name: dict(tokens) for name in outputs}
    return ModuleShardingSpec(
        params=params,
        in_src={"hyper_input": dict(tokens)},
        in_dst={"hyper_input": dict(tokens)},
        out_src=output_layout,
        out_dst=output_layout,
        out_names=outputs,
        is_boundary=True,
    )


@module_replacement
def GatedResidual(  # pylint: disable=invalid-name
    *,
    config: Any = None,
    module: nn.Module | None = None,
    module_fqn: str = "",
    context: Mapping[str, Any] | None = None,
    mesh: Any = None,
    use_combine: bool | None = None,
    backend: str | None = None,
) -> nn.Module:
    """Build the config-selected Gated Residual family member from config or source."""
    return build_family(
        GatedResidual,
        config=config,
        module=module,
        module_fqn=module_fqn,
        context=context,
        mesh=mesh,
        use_combine=use_combine,
        backend=backend,
    )


register_module_family(
    ModuleFamily(
        name="gated_residual",
        baseline=GatedResidual,
        variants={"local": "hyper_parallel.components.modules.common.gated_residual.GatedResidualModule"},
        default_variant="local",
        sharding=gated_residual_sharding,
    )
)


__all__ = ["GatedResidual", "GatedResidualModule", "gated_residual_sharding"]
