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
"""Low-precision grouped-expert ModuleFamily members reusing staged Local, EP, and MoonEP."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
import inspect
from typing import Any

import torch
from torch import Tensor, nn

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.components.quantization.config import (
    GROUPED_NDIM,
    GROUP_LIST_COUNTS,
    LowPrecisionDtypeScheme,
    MX_BLOCK_SIZE_32,
)
from hyper_parallel.components.quantization.functional import build_low_precision_strategy
from hyper_parallel.components.quantization.functional.base_gmm_func import (
    GroupedLinear,
    _GroupedLinearFunction,
)
from hyper_parallel.components.quantization.functional.fake_w4a8_gmm_func import FakeW4A8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_gmm_func import HiFloat8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_fused_grouped_swiglu import fused_grouped_swiglu
from hyper_parallel.components.quantization.functional.strategy_factory import _validate_tile_alignment
from hyper_parallel.components.quantization.ops.npu_mxfp8 import (
    LowPrecisionCapabilityError,
    validate_npu_gmm_runtime,
    validate_npu_swiglu_runtime,
)
from hyper_parallel.components.quantization.ops.npu_w4a8 import W4A8CapabilityError
from hyper_parallel.components.quantization.quantizers.base import Quantizer
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.core.dtensor.dtensor import DTensor

_GATE_UP_BRANCHES = 2
_LOW_PRECISION_MODES = ("w8a8", "fused_mxfp8", "w4a8", "fake_w4a8", "hif8")


def _scheme_for_mode(low_precision_mode: str, context: Mapping[str, Any]) -> LowPrecisionDtypeScheme:
    """Resolve the LowPrecisionDtypeScheme corresponding to a named family variant."""
    configured = context.get("low_precision")
    block_size = getattr(configured, "block_size", MX_BLOCK_SIZE_32)
    if low_precision_mode == "w8a8":
        if isinstance(configured, LowPrecisionDtypeScheme):
            return configured
        return LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8", block_size=block_size)
    if low_precision_mode == "w4a8":
        return LowPrecisionDtypeScheme(weight_format="mxfp4", act_format="mxfp8", block_size=block_size)
    if low_precision_mode == "fake_w4a8":
        return LowPrecisionDtypeScheme(
            weight_format="mxfp4", act_format="mxfp8", is_fake_quantize=True, block_size=block_size,
        )
    if low_precision_mode == "hif8":
        return LowPrecisionDtypeScheme(weight_format="hif8", act_format="hif8")
    if isinstance(configured, LowPrecisionDtypeScheme):
        return configured
    raise ValueError(f"Unsupported low-precision grouped-expert mode: {low_precision_mode!r}")


def _is_deepseek_v4_experts(module: nn.Module) -> bool:
    """Identify DeepSeek-V4/V4.1 packed experts without eagerly importing Transformers models."""
    cls = type(module)
    return cls.__name__ == "DeepseekV4Experts" and cls.__module__.startswith("transformers.models.deepseek_v4.")


def _validate_custom_gate_source(module: nn.Module | None, prefix: str) -> None:
    """Reject non-DeepSeek custom _apply_gate hooks before adopting source parameters."""
    if module is None or isinstance(module, GroupedExpertsModule) or _is_deepseek_v4_experts(module):
        return
    apply_gate = getattr(module, "_apply_gate", None)
    apply_gate_fn = getattr(apply_gate, "__func__", apply_gate)
    if apply_gate_fn is not None and getattr(apply_gate_fn, "__name__", "") != "_default_apply_gate":
        raise ValueError(f"{prefix}: custom _apply_gate requires a dedicated replacement")


class _ExpertExecutor(ABC):
    """Polymorphic local compute executor bound once at expert construction time."""

    @abstractmethod
    def execute(
        self,
        owner: _QuantizedExpertsMixin,
        hidden_states: Tensor,
        gate_up: Tensor,
        down: Tensor,
        counts: Tensor,
        routing_weights: Tensor | None,
    ) -> Tensor:
        """Execute quantized expert projections on canonical expert-major weights.

        Args:
            owner: Expert module owning the compute strategy and activation.
            hidden_states: Token activations packed by expert.
            gate_up: Canonical gate and up projection weights.
            down: Canonical down projection weights.
            counts: Number of tokens assigned to each expert.
            routing_weights: Optional routing weights for the second projection.
        """


class _GroupedLinearExecutor(_ExpertExecutor):
    """Two-stage (FC1 -> SwiGLU -> FC2) executor delegating format math to GroupedLinear."""

    def __init__(
        self,
        owner: _QuantizedExpertsMixin,
        *,
        low_precision_mode: str,
        context: Mapping[str, Any],
        tile_shapes: tuple[tuple[int, ...], tuple[int, ...]],
        block_size: int,
        strategy: GroupedLinear | None = None,
        **_: Any,
    ) -> None:
        if strategy is None:
            scheme = _scheme_for_mode(low_precision_mode, context)
            strategy = build_low_precision_strategy(scheme, tile_shapes=tile_shapes)
        else:
            if isinstance(strategy, nn.Module) or not isinstance(strategy, GroupedLinear):
                raise TypeError("grouped_linear must be a non-Module GroupedLinear instance")
            if not isinstance(strategy, HiFloat8GroupedLinear):
                fmt_name = "fake_w4a8" if isinstance(strategy, FakeW4A8GroupedLinear) else strategy.FORMAT_NAME
                _validate_tile_alignment(fmt_name, block_size, tile_shapes)
        owner.grouped_linear = strategy

    def execute(
        self,
        owner: _QuantizedExpertsMixin,
        hidden_states: Tensor,
        gate_up: Tensor,
        down: Tensor,
        counts: Tensor,
        routing_weights: Tensor | None,
    ) -> Tensor:
        """Execute quantized expert projections on canonical expert-major weights.

        Args:
            owner: Expert module owning the compute strategy and activation.
            hidden_states: Token activations packed by expert.
            gate_up: Canonical gate and up projection weights.
            down: Canonical down projection weights.
            counts: Number of tokens assigned to each expert.
            routing_weights: Optional routing weights for the second projection.
        """
        try:
            projected = _GroupedLinearFunction.apply(
                hidden_states, gate_up, counts, owner.grouped_linear, GROUP_LIST_COUNTS,
            )
            activated = owner._apply_swiglu(projected)  # pylint: disable=protected-access
            if owner.config.routing_weight_mode == "before_fc2":
                if routing_weights is None:
                    raise ValueError("before_fc2 requires differentiable slot routing weights")
                activated = (activated * routing_weights.unsqueeze(-1)).to(activated.dtype)
            return _GroupedLinearFunction.apply(
                activated, down, counts, owner.grouped_linear, GROUP_LIST_COUNTS,
            )
        except (LowPrecisionCapabilityError, W4A8CapabilityError) as exc:
            target = owner.fqn or "<unknown>"
            raise LowPrecisionCapabilityError(
                f"Low-precision grouped-expert target {target!r} cannot run: {exc}"
            ) from exc


class _FusedSwiGLUExecutor(_ExpertExecutor):
    """Cross-layer fused executor running FC1 + dual-axis MXFP8 SwiGLU + FC2 in one autograd node."""

    def __init__(
        self,
        owner: _QuantizedExpertsMixin,
        *,
        prefix: str,
        context: Mapping[str, Any],
        tile_shapes: tuple[tuple[int, ...], tuple[int, ...]],
        block_size: int,
        **_: Any,
    ) -> None:
        cfg = owner.config
        if cfg.activation is not None:
            raise ValueError(f"{prefix} requires standard or clamped SwiGLU activation")
        if cfg.routing_weight_mode != "output":
            raise ValueError(f"{prefix}: fused MXFP8 SwiGLU requires routing_weight_mode='output'")
        if cfg.activation_dtype != "input":
            raise ValueError(f"{prefix}: fused MXFP8 SwiGLU requires activation_dtype='input'")
        _validate_tile_alignment("mxfp8", block_size, tile_shapes)
        try:
            validate_npu_gmm_runtime()
            validate_npu_swiglu_runtime(clamp_limit=owner.clamp_limit)
        except RuntimeError as exc:
            raise RuntimeError(f"{prefix}: {exc}") from exc
        scheme = _scheme_for_mode("w8a8", context)
        owner.quantizer = MXFP8Quantizer(enable_2d_quantization=scheme.enable_2d_quantization)

    def execute(
        self,
        owner: _QuantizedExpertsMixin,
        hidden_states: Tensor,
        gate_up: Tensor,
        down: Tensor,
        counts: Tensor,
        routing_weights: Tensor | None,
    ) -> Tensor:
        """Execute quantized expert projections on canonical expert-major weights.

        Args:
            owner: Expert module owning the compute strategy and activation.
            hidden_states: Token activations packed by expert.
            gate_up: Canonical gate and up projection weights.
            down: Canonical down projection weights.
            counts: Number of tokens assigned to each expert.
            routing_weights: Optional routing weights for the second projection.
        """
        del routing_weights
        return fused_grouped_swiglu(
            hidden_states,
            gate_up,
            down,
            counts,
            owner.quantizer,
            clamp_limit=owner.clamp_limit,
        )


_EXECUTOR_CLASSES: dict[str, type[_ExpertExecutor]] = {
    "fused_mxfp8": _FusedSwiGLUExecutor,
    "w8a8": _GroupedLinearExecutor,
    "w4a8": _GroupedLinearExecutor,
    "fake_w4a8": _GroupedLinearExecutor,
    "hif8": _GroupedLinearExecutor,
    "strategy": _GroupedLinearExecutor,
}


class _QuantizedExpertsMixin:
    """Override only ``compute_experts`` via a bound executor while reusing staged Local/EP/MoonEP."""

    config: GroupedExpertsConfig
    gate_up_proj: nn.Parameter
    down_proj: nn.Parameter
    grouped_linear: GroupedLinear
    _quantizer: MXFP8Quantizer
    executor: _ExpertExecutor
    clamp_limit: float | None
    fqn: str = ""

    def quantized_parameter_specs(self) -> tuple[tuple[str, Quantizer, str], ...]:
        """Declare persistent weights in canonical expert orientation."""
        quantizer = getattr(self, "quantizer", None)
        if quantizer is None:
            quantizer = self.grouped_linear.weight_quantizer
        if isinstance(self, MoonEPGroupedExperts):
            raise ValueError("Persistent quantized weights do not yet support MoonEP replica migration")
        return (("gate_up_proj", quantizer, "row"), ("down_proj", quantizer, "row"))

    @property
    def quantizer(self) -> Any:
        """Expose the active quantizer for fused executors and single-quantizer strategies."""
        if "_quantizer" in self.__dict__:
            return self._quantizer
        grouped_linear = self.__dict__.get("grouped_linear")
        if grouped_linear is not None and hasattr(grouped_linear, "quantizer"):
            return grouped_linear.quantizer
        raise AttributeError(f"{type(self).__name__!r} has no single quantizer attribute")

    @quantizer.setter
    def quantizer(self, value: Any) -> None:
        """Replace the quantizer owned by the active compute strategy.

        Args:
            value: Quantizer used for subsequent expert computations.
        """
        if "_quantizer" in self.__dict__:
            self._quantizer = value
            return
        grouped_linear = self.__dict__.get("grouped_linear")
        if grouped_linear is not None and hasattr(grouped_linear, "quantizer"):
            grouped_linear.quantizer = value
            return
        self._quantizer = value

    def _init_low_precision_executor(
        self,
        *,
        low_precision_mode: str,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        strategy: GroupedLinear | None = None,
    ) -> None:
        """Resolve and bind the polymorphic compute executor for this expert instance."""
        effective_context = context or {}
        prefix = f"{module_fqn or '<root>'}: {type(self).__name__}"
        self.fqn = module_fqn
        self.clamp_limit = self.config.swiglu_limit
        self.activation_func = self._apply_swiglu
        executor_cls = _EXECUTOR_CLASSES.get(low_precision_mode)
        if executor_cls is None:
            raise ValueError(f"Unsupported low-precision grouped-expert mode: {low_precision_mode!r}")
        tile_shapes = (tuple(self.gate_up_proj.shape), tuple(self.down_proj.shape))
        block_size = getattr(effective_context.get("low_precision"), "block_size", MX_BLOCK_SIZE_32)
        self.executor = executor_cls(
            self,
            low_precision_mode=low_precision_mode,
            prefix=prefix,
            context=effective_context,
            tile_shapes=tile_shapes,
            block_size=block_size,
            strategy=strategy,
        )

    def _apply_swiglu(self, projected: Tensor) -> Tensor:
        """Apply canonical Family SwiGLU activation and precision rules."""
        gate, up = projected.chunk(_GATE_UP_BRANCHES, dim=-1)
        return self.apply_activation(gate, up, projected.dtype)  # type: ignore[attr-defined]

    def compute_experts(
        self,
        hidden_states: Tensor,
        tokens_per_expert: Tensor,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        routing_weights: Tensor | None = None,
    ) -> Tensor:
        """Execute quantized grouped-expert projections on owner-local or replicated slots.

        Args:
            hidden_states: Expert-major BF16/FP activations ``[R, H]``.
            tokens_per_expert: Per-expert slot counts ``[C]`` matching ``gate_up_proj``.
            gate_up_proj: Canonical ``[C, 2I, H]`` weights (unwrapped if ``DTensor``).
            down_proj: Canonical ``[C, H, I]`` weights (unwrapped if ``DTensor``).
            routing_weights: Optional differentiable ``before_fc2`` slot probabilities ``[R]``.

        Returns:
            Expert-major outputs ``[R, H]`` in ``hidden_states.dtype``.
        """
        cfg = self.config
        gate_up = gate_up_proj.to_local() if isinstance(gate_up_proj, DTensor) else gate_up_proj
        down = down_proj.to_local() if isinstance(down_proj, DTensor) else down_proj
        if (
            gate_up.ndim != GROUPED_NDIM
            or gate_up.shape[0] < 1
            or gate_up.shape[1:] != (2 * cfg.intermediate_size, cfg.hidden_size)
            or down.shape != (gate_up.shape[0], cfg.hidden_size, cfg.intermediate_size)
        ):
            raise ValueError("expert compute requires complete [C,2I,H] and [C,H,I] matrices; ETP is unsupported")
        if tokens_per_expert.ndim != 1 or tokens_per_expert.shape != (gate_up.shape[0],):
            raise ValueError(f"{self.fqn}: counts must contain one count per local expert")
        if tokens_per_expert.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{self.fqn}: counts must be integers")
        if tokens_per_expert.device.type == "cpu":
            if bool((tokens_per_expert < 0).any()) or int(tokens_per_expert.sum()) != hidden_states.shape[0]:
                raise ValueError(f"{self.fqn}: counts must be non-negative and sum to token count")
        counts = tokens_per_expert.to(device=hidden_states.device)
        return self.executor.execute(self, hidden_states, gate_up, down, counts, routing_weights)

    def forward_expert_major(
        self,
        x: Tensor,
        num_tokens_per_expert: Tensor,
        scores: Tensor | None = None,
    ) -> Tensor:
        """Delegate expert-major calls directly to ``compute_experts``."""
        return self.compute_experts(
            x, num_tokens_per_expert, self.gate_up_proj, self.down_proj, scores,
        )


class QuantizedGroupedExperts(_QuantizedExpertsMixin, GroupedExpertsModule):
    """Local (EP=1) low-precision experts member reusing staged GroupedExpertsModule."""

    def __init__(
        self,
        *,
        config: GroupedExpertsConfig | None = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        activation: Callable[[Tensor, Tensor], Tensor] | None = None,
        activation_dtype: str = "input",
        swiglu_limit: float | None = None,
        low_precision_mode: str = "w8a8",
        strategy: GroupedLinear | None = None,
    ) -> None:
        """Construct canonical local parameters and bind the low-precision compute executor."""
        _validate_custom_gate_source(module, f"{module_fqn or '<root>'}: QuantizedGroupedExperts")
        GroupedExpertsModule.__init__(
            self,
            config=config,
            module=module,
            module_fqn=module_fqn,
            context=context,
            activation=activation,
            activation_dtype=activation_dtype,
            swiglu_limit=swiglu_limit,
        )
        self._init_low_precision_executor(
            low_precision_mode="strategy" if strategy is not None else low_precision_mode,
            module_fqn=module_fqn,
            context=context,
            strategy=strategy,
        )


class EPQuantizedGroupedExperts(_QuantizedExpertsMixin, EPGroupedExperts):
    """EP>1 low-precision experts member reusing BF16 All-to-All and SharedExpert overlap."""

    def __init__(
        self,
        *,
        config: GroupedExpertsConfig | None = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        overlap_shared_expert: bool = True,
        activation_dtype: str = "input",
        swiglu_limit: float | None = None,
        low_precision_mode: str = "w8a8",
        strategy: GroupedLinear | None = None,
    ) -> None:
        """Construct EP-capable parameters and bind the local low-precision compute executor."""
        _validate_custom_gate_source(module, f"{module_fqn or '<root>'}: EPQuantizedGroupedExperts")
        EPGroupedExperts.__init__(
            self,
            config=config,
            module=module,
            module_fqn=module_fqn,
            context=context,
            overlap_shared_expert=overlap_shared_expert,
            activation_dtype=activation_dtype,
            swiglu_limit=swiglu_limit,
        )
        self._init_low_precision_executor(
            low_precision_mode="strategy" if strategy is not None else low_precision_mode,
            module_fqn=module_fqn,
            context=context,
            strategy=strategy,
        )


class MoonEPQuantizedGroupedExperts(_QuantizedExpertsMixin, MoonEPGroupedExperts):
    """MoonEP low-precision experts member reusing dynamic BF16 expert replicas and overlap."""

    def __init__(
        self,
        *,
        config: GroupedExpertsConfig | None = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Any = None,
        moonep_replica_capacity: int | None = None,
        overlap_shared_expert: bool = True,
        activation_dtype: str = "input",
        swiglu_limit: float | None = None,
        low_precision_mode: str = "w8a8",
        strategy: GroupedLinear | None = None,
    ) -> None:
        """Construct MoonEP-capable parameters and bind the local low-precision compute executor."""
        _validate_custom_gate_source(module, f"{module_fqn or '<root>'}: MoonEPQuantizedGroupedExperts")
        MoonEPGroupedExperts.__init__(
            self,
            config=config,
            module=module,
            module_fqn=module_fqn,
            context=context,
            moonep_replica_capacity=moonep_replica_capacity,
            overlap_shared_expert=overlap_shared_expert,
            activation_dtype=activation_dtype,
            swiglu_limit=swiglu_limit,
        )
        self._init_low_precision_executor(
            low_precision_mode="strategy" if strategy is not None else low_precision_mode,
            module_fqn=module_fqn,
            context=context,
            strategy=strategy,
        )


def _make_family_member_builder(
    target_cls: type[nn.Module], low_precision_mode: str,
) -> Callable[..., nn.Module]:
    """Create a signature-preserving ModuleFamily member constructor for one (topology, mode) pair."""
    init_sig = inspect.signature(target_cls.__init__)
    excluded = {"self", "low_precision_mode", "strategy"}
    allowed_params = [param for name, param in init_sig.parameters.items() if name not in excluded]

    def builder(**kwargs: Any) -> nn.Module:
        """Construct an expert member with its selected quantization mode.

        Args:
            **kwargs: Validated constructor arguments for the expert member.
        """
        return target_cls(low_precision_mode=low_precision_mode, **kwargs)

    builder.__signature__ = inspect.Signature(parameters=allowed_params)  # type: ignore[attr-defined]
    builder.__name__ = f"build_{target_cls.__name__}_{low_precision_mode}"
    builder.__qualname__ = builder.__name__
    builder.__doc__ = f"Build {target_cls.__name__} bound to low-precision mode {low_precision_mode!r}."
    return builder


for _topology_prefix, _cls in (
    ("local", QuantizedGroupedExperts),
    ("ep", EPQuantizedGroupedExperts),
    ("moonep", MoonEPQuantizedGroupedExperts),
):
    for _mode in _LOW_PRECISION_MODES:
        _fn_name = f"build_{_topology_prefix}_{_mode}_experts"
        globals()[_fn_name] = _make_family_member_builder(_cls, _mode)

__all__ = [
    "EPQuantizedGroupedExperts",
    "QuantizedGroupedExperts",
    "MoonEPQuantizedGroupedExperts",
]
