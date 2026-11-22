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
"""SwiGLU and SiTU MLPs with separate projections and reversible checkpoint imports."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

# This package provides PyTorch-specific high-performance modules.
import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.checkpoint import Split
from hyper_parallel.components.checkpoint.weight_conversion import (
    ConversionOps,
    WeightConverter,
    WeightRenaming,
)
from hyper_parallel.components.functional.activation_situ import situ


def _validate_mlp_dimensions(config: Any) -> None:
    """Validate the logical dimensions shared by the MLP members."""
    for name in ("hidden_size", "intermediate_size"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def _validate_mlp_config(config: Any) -> None:
    """Validate SwiGLU configuration."""
    _validate_mlp_dimensions(config)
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
    if x.device.type == "npu" and limit <= 0 and activation_dtype == "input":
        # Optional NPU operators are required only by NPU execution.
        from hyper_parallel.components.functional import swiglu  # pylint: disable=C0415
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


_PACKED_PROJECTIONS = {"linear_fc": ("linear_fc1", "linear_fc2"), "w1_w2": ("w1", "w2")}


def _packed_swiglu_transforms(
    state_layout: str, split: ConversionOps, *, prefix: str = "", gate_up_bias: bool = False, down_bias: bool = False,
) -> list[WeightRenaming | WeightConverter]:
    """Map a gate-first packed source to independent gate, up and down parameters.

    Args:
        state_layout: Packed source key convention.
        split: Operation splitting gate and up along the output rows.
        prefix: Common parameter-key prefix for model-owned checkpoint mappings.
        gate_up_bias: Whether the packed input projection has a bias.
        down_bias: Whether the down projection has a bias.

    Returns:
        Reversible checkpoint converters from the packed source keys to separate projection keys.
    """
    packed, down = _PACKED_PROJECTIONS[state_layout]
    transforms = [
        WeightConverter(
            source_patterns=f"{prefix}{packed}.{name}",
            target_patterns=[f"{prefix}gate_proj.{name}", f"{prefix}up_proj.{name}"],
            operations=[split],
        )
        for name in (("weight", "bias") if gate_up_bias else ("weight",))
    ]
    transforms.extend(
        WeightRenaming(source_patterns=f"{prefix}{down}.{name}", target_patterns=f"{prefix}down_proj.{name}")
        for name in (("weight", "bias") if down_bias else ("weight",))
    )
    return transforms


class SiTUActivation(nn.Module):
    """Evaluate the public FP32 SiTU equation on a gate-first packed activation."""

    def __init__(self, beta: float = 1.0, linear_beta: float | None = None) -> None:
        """Declare gate and optional up-projection saturation scales."""
        super().__init__()
        if beta <= 0 or (linear_beta is not None and linear_beta <= 0):
            raise ValueError("SiTU saturation scales must be positive")
        self.beta, self.linear_beta = beta, linear_beta

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        """Preserve the source activation's slicing and FP32 evaluation boundaries."""
        width = packed.shape[-1] // 2
        return situ(packed[..., :width], packed[..., width:], beta=self.beta, linear_beta=self.linear_beta)


class _SeparateGatedMLPModule(nn.Module):
    """Retain separate projection parameters and apply the selected gate activation."""

    _activation = "swiglu"
    _projections = {"gate_up_down": ("gate_proj", "up_proj", "down_proj"), "w1_w3_w2": ("w1", "w3", "w2")}

    def __init__(
        self, *, module: nn.Module | None = None, config: Any = None,
        module_fqn: str = "", context: Mapping[str, Any] | None = None,
        activation_dtype: str | None = None, swiglu_limit: float | None = None,
        state_layout: str | None = None,
    ) -> None:
        """Construct or adopt separate matrices without altering their checkpoint names."""
        super().__init__()
        del module_fqn, context
        if (module is None) == (config is None):
            raise ValueError("provide exactly one of config or module")
        self.config = config if module is None else getattr(module, "config", None)
        self._packed_source_layout = None
        if self._activation == "swiglu":
            if state_layout not in (None, "auto", "separate", *_PACKED_PROJECTIONS):
                raise ValueError(f"Unsupported SwiGLU state_layout: {state_layout!r}")
            state_layout = "gate_up_down"
        elif state_layout in (None, "auto", "separate"):
            state_layout = "gate_up_down"
        if state_layout not in self._projections:
            raise ValueError(f"Unsupported SiTU state_layout: {state_layout!r}")
        if self._activation == "situ" and module is not None:
            alternate_names = self._projections["w1_w3_w2"]
            state_layout = "w1_w3_w2" if all(hasattr(module, name) for name in alternate_names) else "gate_up_down"
        self.state_layout = state_layout
        self.projection_names = self._projections[state_layout]
        situ_activation = self._configure_activation(module, activation_dtype, swiglu_limit)
        if module is None:
            self._initialize_projections(config)
            if situ_activation is not None:
                self.act_fn = situ_activation
        else:
            self._adopt_projections(module, situ_activation)

    def _configure_activation(self, module: nn.Module | None, dtype: str | None,
                              limit: float | None) -> SiTUActivation | None:
        """Validate activation semantics independently of the projection naming convention."""
        config = self.config
        activation = getattr(config, "hidden_act", getattr(config, "hidden_activation", None))
        if self._activation == "situ":
            if activation is None and module is not None:
                activation = getattr(module, "_activation", None)
            if activation not in (None, "situ") or (module is not None and activation is None):
                raise ValueError("SiTU MLP requires a SiTU source activation contract")
            return SiTUActivation(getattr(config, "activation_situ_beta", None) or 1.0,
                                  getattr(config, "activation_situ_linear_beta", None))
        if activation is not None and activation not in ("silu", "swiglu"):
            raise ValueError(f"SwiGLU requires a SiLU activation, but got {activation}")
        self.swiglu_limit, self.activation_dtype = _activation_settings(
            module if module is not None else config, limit=limit, activation_dtype=dtype,
        )
        return None

    def _initialize_projections(self, config: Any) -> None:
        """Allocate independent projections in the source checkpoint order."""
        if self._activation == "situ":
            _validate_mlp_dimensions(config)
            bias = getattr(config, "mlp_bias", getattr(config, "bias", False))
        else:
            _validate_mlp_config(config)
            bias = config.bias
        self.hidden_size, self.intermediate_size = config.hidden_size, config.intermediate_size
        gate, up, down = self.projection_names
        order = (gate, down, up) if self.state_layout == "w1_w3_w2" else self.projection_names
        dimensions = (self.hidden_size, self.intermediate_size)
        for name in order:
            widths = dimensions[::-1] if name == down else dimensions
            self.add_module(name, nn.Linear(*widths, bias=bias))

    def _adopt_projections(self, module: nn.Module, situ_activation: SiTUActivation | None) -> None:
        """Validate projection geometry and reuse each source Linear and Parameter."""
        if situ_activation is not None:
            source_children = dict(module.named_children())
            expected = set(self.projection_names) | {"act_fn"}
            if set(source_children) != expected or list(module.named_parameters(recurse=False)):
                raise ValueError("Unsupported separate-matrix SiTU source structure")
            gate, up, down = (source_children[name] for name in self.projection_names)
            if not all(type(item) is nn.Linear for item in (gate, up, down)):  # pylint: disable=unidiomatic-typecheck
                raise ValueError("SiTU source projections must be plain Linear modules")
            self._adopt_situ_activation(situ_activation, source_children["act_fn"])
            source_children["act_fn"] = situ_activation
        else:
            if not all(isinstance(getattr(module, name, None), nn.Linear) for name in self.projection_names):
                self._adopt_packed_projections(module)
                return
            gate, up, down = (getattr(module, name) for name in self.projection_names)
            source_children = dict(zip(self.projection_names, (gate, up, down)))
        if ((gate.in_features, gate.out_features, down.in_features, down.out_features)
                != (up.in_features, up.out_features, gate.out_features, gate.in_features)):
            raise ValueError("MLP projection shapes must describe one hidden/intermediate pair")
        parameters = (p for item in (gate, up, down) for p in (
            item.parameters() if situ_activation is not None else (item.weight,)
        ))
        if len({(param.device, param.dtype) for param in parameters}) != 1:
            raise ValueError("MLP projections must share device and dtype")
        self.hidden_size, self.intermediate_size = gate.in_features, gate.out_features
        for name, projection in source_children.items():
            self.add_module(name, projection)
        if situ_activation is None and isinstance(getattr(module, "act_fn", None), nn.Module):
            self._adopt_swiglu_activation(module.act_fn)
        self.training = module.training

    def _adopt_packed_projections(self, module: nn.Module) -> None:
        """Split packed source parameters using the same converters used for checkpoint loads."""
        for layout, (packed_name, down_name) in _PACKED_PROJECTIONS.items():
            packed, down = getattr(module, packed_name, None), getattr(module, down_name, None)
            if isinstance(packed, nn.Linear) and isinstance(down, nn.Linear):
                break
        else:
            raise TypeError("SwiGLU requires separate gate/up/down or packed gate-up and down Linear projections")
        activation = getattr(self.config, "hidden_act", getattr(self.config, "hidden_activation", None))
        if not hasattr(module, "swiglu_limit") and activation not in ("silu", "swiglu"):
            raise TypeError("packed SwiGLU source must explicitly declare SwiGLU activation semantics")
        if packed.out_features != 2 * down.in_features or packed.in_features != down.out_features:
            raise ValueError("packed SwiGLU source must contain [gate, up] rows followed by a down projection")
        if (packed.weight.device, packed.weight.dtype) != (down.weight.device, down.weight.dtype):
            raise ValueError("packed SwiGLU projections must share device and dtype")
        self._packed_source_layout = layout
        self.hidden_size, self.intermediate_size = down.out_features, down.in_features
        bias = packed.bias is not None
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device="meta")
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device="meta")
        self.down_proj = down
        for transform in self.make_transforms():
            if not isinstance(transform, WeightConverter):
                continue
            source_key = transform.source_patterns[0]
            parameter = module.get_parameter(source_key)
            target_key = transform.target_patterns[0]
            transform.add_tensor(target_key, source_key, source_key, lambda parameter=parameter: parameter)
            values = transform.convert(target_key)
            for target_key, value in values.items():
                projection, name = target_key.rsplit(".", 1)
                tensor = value.detach().clone()
                setattr(self.get_submodule(projection), name, nn.Parameter(tensor, requires_grad=parameter.requires_grad))
        self.gate_proj.training = self.up_proj.training = packed.training
        self.training = module.training

    @staticmethod
    def _adopt_situ_activation(activation: SiTUActivation, source: nn.Module) -> None:
        """Check the stateless source saturation scales and keep its training mode."""
        if (getattr(source, "beta", None) != activation.beta
                or getattr(source, "linear_beta", None) != activation.linear_beta):
            raise ValueError("SiTU source activation and config disagree")
        activation.training = source.training

    def _adopt_swiglu_activation(self, source: nn.Module) -> None:
        """Keep the source's named SiLU child when it participates in forward."""
        activation_type = type(source)
        hf_silu = (activation_type.__module__ == "transformers.activations"
                   and activation_type.__name__ == "SiLUActivation")
        if not isinstance(source, nn.SiLU) and not hf_silu:
            raise ValueError("Registered SwiGLU activation must be a supported SiLU module")
        self.act_fn = nn.SiLU()
        self.act_fn.training = source.training

    def forward(self, hidden_states: torch.Tensor | None = None, *, x: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate the selected activation and project back to the original hidden width."""
        if (hidden_states is None) == (x is None):
            raise ValueError("provide exactly one of hidden_states or x")
        hidden_states = x if hidden_states is None else hidden_states
        gate_proj, up_proj, down_proj = (getattr(self, name) for name in self.projection_names)
        gate, up = gate_proj(hidden_states), up_proj(hidden_states)
        if self._activation == "situ":
            return down_proj(self.act_fn(torch.cat((gate, up), dim=-1)))
        if hasattr(self, "act_fn") and self.swiglu_limit <= 0 and self.activation_dtype == "input":
            hidden = self.act_fn(gate) * up
        else:
            hidden = swiglu_activation(gate, up, limit=self.swiglu_limit, activation_dtype=self.activation_dtype)
        return down_proj(hidden.to(hidden_states.dtype))

    def make_transforms(self) -> list[WeightRenaming | WeightConverter]:
        """Describe the checkpoint conversion when importing packed SwiGLU weights."""
        if self._packed_source_layout is None:
            return []
        return _packed_swiglu_transforms(
            self._packed_source_layout,
            Split((self.intermediate_size,) * 2),
            gate_up_bias=self.gate_proj.bias is not None,
            down_bias=self.down_proj.bias is not None,
        )


class SwiGLUMLPModule(_SeparateGatedMLPModule):
    """SwiGLU retaining separate logical matrices and source parameter identities."""

    def reset_parameters(self) -> None:
        """Initialize the three projections after meta materialization."""
        for name in self.projection_names:
            self.get_submodule(name).reset_parameters()


class SiTUMLPModule(_SeparateGatedMLPModule):
    """SiTU with independent projections in either source naming convention."""

    _activation = "situ"


__all__ = [
    "SwiGLUMLPModule",
    "SiTUMLPModule",
    "local_swiglu",
    "swiglu_activation",
]
