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
"""SwiGLU MLP with separate gate, up and down projections."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

# This package provides PyTorch-specific high-performance modules.
import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.checkpoint.weight_conversion import (
    WeightConverter,
    WeightRenaming,
)


def _validate_mlp_config(config: Any) -> None:
    """Validate projection settings supplied by an arbitrary model config."""
    for name in ("hidden_size", "intermediate_size"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(config.bias, bool):
        raise TypeError("bias must be bool")
    limit = getattr(config, "swiglu_limit", 0.0)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not isfinite(limit):
        raise ValueError("swiglu_limit must be finite; nonpositive values disable clamping")


def swiglu_activation(gate: torch.Tensor, up: torch.Tensor, *, limit: float = 0.0,
                       activation_dtype: str = "input") -> torch.Tensor:
    """Apply declared separate-projection activation math without changing its return dtype.

    FP32 activation remains FP32 even when clamp is disabled. The projection
    owner decides when to cast back before its down projection.

    Args:
        gate: Gate projection activations.
        up: Matching up-projection activations.
        limit: Positive clamp bound; nonpositive values disable clamping.
        activation_dtype: Compute in the input dtype or float32.
    """
    if activation_dtype not in ("input", "float32"):
        raise ValueError("activation_dtype must be input or float32")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not isfinite(limit):
        raise ValueError("SwiGLU limit must be finite")
    if activation_dtype == "float32":
        gate, up = gate.float(), up.float()
    if limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return F.silu(gate) * up


def _resolve_activation_dtype(activation_dtype: str | None, limit: float) -> str:
    """Resolve the shared input/FP32 activation policy without changing projection dtype."""
    if activation_dtype is None:
        activation_dtype = "float32" if limit > 0 else "input"
    if activation_dtype not in ("input", "float32"):
        raise ValueError("activation_dtype must be input or float32")
    return activation_dtype


def local_swiglu(x: torch.Tensor, *, limit: float = 0.0, activation_dtype: str | None = None) -> torch.Tensor:
    """Apply packed SwiGLU, retaining the historical FP32 clamp default.

    Args:
        x: Packed gate/up activations ending in twice the intermediate width.
        limit: Positive clamp bound; nonpositive values disable clamping.
        activation_dtype: Explicit compute dtype policy or the clamp-dependent default.
    """
    activation_dtype = _resolve_activation_dtype(activation_dtype, limit)
    if x.device.type == "npu" and x.numel() and limit <= 0 and activation_dtype == "input":
        # Optional NPU operators are required only by NPU execution.
        from hyper_parallel.components.functional.swiglu import swiglu  # pylint: disable=C0415
        return swiglu(x)
    gate, up = x.chunk(2, dim=-1)
    return swiglu_activation(gate, up, limit=limit, activation_dtype=activation_dtype).to(x.dtype)


def _activation_settings(source: Any, *, limit: float | None = None,
                         activation_dtype: str | None = None) -> tuple[float, str]:
    """Resolve explicit source metadata without guessing custom forward behavior."""
    config = getattr(source, "config", None)
    source_type = type(source)
    hf_source = source_type.__module__.startswith("transformers.models.")
    hf_clamped_source = (source_type.__module__.startswith("transformers.models.deepseek_v4.")
                         and source_type.__name__ == "DeepseekV4MLP")
    literal_source_limit = limit is None and hf_clamped_source
    if limit is None:
        limit = source.limit if hf_clamped_source else getattr(
            source, "swiglu_limit", 0.0 if hf_source else getattr(config, "swiglu_limit", 0.0))
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not isfinite(limit):
        raise ValueError("swiglu_limit must be finite")
    if literal_source_limit and limit <= 0:
        raise ValueError("HF DeepseekV4 literal nonpositive clamp is not a disabled-clamp source contract")
    if activation_dtype is None:
        activation_dtype = getattr(source, "activation_dtype",
                                   None if hf_source else getattr(config, "activation_dtype", None))
    if activation_dtype is None and hf_clamped_source:
        activation_dtype = "input"
    return limit, _resolve_activation_dtype(activation_dtype, limit)


class SwiGLUMLPModule(nn.Module):
    """SwiGLU retaining separate logical matrices and source parameter identities.

    Separate projections preserve optimizer matrix boundaries, tied parameters,
    checkpoint keys and independently frozen projection parameters.
    """

    projection_names = ("gate_proj", "up_proj", "down_proj")
    activation_name = "swiglu"

    @staticmethod
    def _source_projections(module: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
        """Validate and return the source Gate, Up, and Down projections."""
        required = ("gate_proj", "up_proj", "down_proj")
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            raise TypeError(f"SwiGLUMLPModule source module is missing: {missing}")
        projections = (module.gate_proj, module.up_proj, module.down_proj)
        if not all(isinstance(projection, nn.Linear) for projection in projections):
            raise TypeError("SwiGLUMLPModule requires Gate, Up, and Down projections to be nn.Linear")
        return projections

    def __init__(
        self, *, module: nn.Module | None = None, config: Any = None,
        module_fqn: str = "", context: Mapping[str, Any] | None = None,
    ) -> None:
        """Build projections and resolve activation settings from config or the source module."""
        super().__init__()
        del module_fqn, context
        if (module is None) == (config is None):
            raise ValueError("provide exactly one of config or module")
        source = module if module is not None else config
        self.swiglu_limit, self.activation_dtype = _activation_settings(source)
        self.config = config if module is None else getattr(module, "config", None)
        activation = getattr(self.config, "hidden_act", getattr(self.config, "hidden_activation", None))
        if activation is not None and activation not in ("silu", "swiglu"):
            raise ValueError(f"SwiGLU requires a SiLU activation, but got {activation}")
        if module is None:
            _validate_mlp_config(config)
            self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)
        else:
            gate, up, down = SwiGLUMLPModule._source_projections(module)
            # Independent projection freezing is valid without a packed Parameter.
            if ((gate.in_features, gate.out_features, down.in_features, down.out_features)
                    != (up.in_features, up.out_features, gate.out_features, gate.in_features)):
                raise ValueError("SwiGLU projection shapes must describe one hidden/intermediate pair")
            if len({(item.weight.device, item.weight.dtype) for item in (gate, up, down)}) != 1:
                raise ValueError("SwiGLU projections must share device and dtype")
            self.gate_proj, self.up_proj, self.down_proj = gate, up, down
            if isinstance(getattr(module, "act_fn", None), nn.Module):
                activation_type = type(module.act_fn)
                hf_silu = (activation_type.__module__ == "transformers.activations"
                           and activation_type.__name__ == "SiLUActivation")
                if not isinstance(module.act_fn, nn.SiLU) and not hf_silu:
                    raise ValueError("Registered SwiGLU activation must be a supported SiLU module")
                self.act_fn = nn.SiLU()
                self.act_fn.training = module.act_fn.training
            self.training = module.training
        self.hidden_size = self.gate_proj.in_features
        self.intermediate_size = self.gate_proj.out_features

    def forward(self, hidden_states: torch.Tensor | None = None, *, x: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate SwiGLU; ``x`` preserves HF MLP keyword calls."""
        if (hidden_states is None) == (x is None):
            raise ValueError("provide exactly one of hidden_states or x")
        hidden_states = x if hidden_states is None else hidden_states
        gate, up = self.gate_proj(hidden_states), self.up_proj(hidden_states)
        if hasattr(self, "act_fn") and self.swiglu_limit <= 0 and self.activation_dtype == "input":
            hidden = self.act_fn(gate) * up
        else:
            hidden = swiglu_activation(gate, up, limit=self.swiglu_limit, activation_dtype=self.activation_dtype)
        return self.down_proj(hidden.to(hidden_states.dtype))

    def reset_parameters(self) -> None:
        """Initialize the three projections after meta materialization."""
        for projection in (self.gate_proj, self.up_proj, self.down_proj):
            projection.reset_parameters()

    def make_transforms(self) -> list[WeightRenaming | WeightConverter]:
        """Source checkpoint names and shapes already match this member."""
        return []


__all__ = ["SwiGLUMLPModule", "local_swiglu", "swiglu_activation"]
