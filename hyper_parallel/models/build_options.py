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
"""Model-construction options that do not depend on the Trainer.

This module owns the single authoritative definitions of ``CompileConfig``
and the FSDP2 strategy configuration; ``trainer.config`` only re-exports
them for the YAML layer. Nothing here may import from
``hyper_parallel.trainer`` or ``hyper_parallel.models.trainer``.

It also hosts the accelerator-discovery primitives (``get_device_type`` /
``get_torch_device`` / ``get_device_id``) that model construction needs when
no explicit ``ModelBuildOptions.device`` is given — split out of the former
``components/utils/device.py`` in stage 7 (05 §10.4). The full runtime
device API (synchronize, cache/RNG management, ...) lives in
``hyper_parallel.trainer.runtime.device`` and re-uses these primitives.
"""

__all__ = [
    "CompileConfig",
    "FSDP2Config",
    "FSDP2MixedPrecisionConfig",
    "ModelBuildOptions",
    "normalize_build_options",
    "IS_CUDA_AVAILABLE",
    "IS_NPU_AVAILABLE",
    "get_device_type",
    "get_torch_device",
    "get_device_id",
]

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import torch

# Importing torch_npu registers the ``torch.npu`` namespace and HCCL backend.
# The dependency is optional on CUDA-only and CPU-only installations.
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


logger = logging.getLogger(__name__)


def _cuda_is_available() -> bool:
    """Ignore NPU shims that redirect CUDA availability without a CUDA build."""
    cuda = getattr(torch.backends, "cuda", None)
    is_built = getattr(cuda, "is_built", None)
    return callable(is_built) and is_built() and torch.cuda.is_available()


IS_CUDA_AVAILABLE = _cuda_is_available()
# ``torch_npu`` can be importable yet leave ``torch.npu`` unregistered
# (an x86 CI host with the wheel installed but no CANN runtime), so probe
# the attribute before touching it.
IS_NPU_AVAILABLE = (
    torch_npu is not None
    and getattr(torch, "npu", None) is not None
    and torch.npu.is_available()
)

if IS_NPU_AVAILABLE:
    torch.npu.config.allow_internal_format = False


def get_device_type() -> str:
    """Get device type based on current machine, currently only support CPU, CUDA, NPU."""
    if IS_CUDA_AVAILABLE:
        device = "cuda"
    elif IS_NPU_AVAILABLE:
        device = "npu"
    else:
        device = "cpu"

    return device


def get_torch_device() -> Any:
    """Get torch attribute based on device type, e.g. torch.cuda or torch.npu"""
    device_name = get_device_type()

    try:
        return getattr(torch, device_name)
    except AttributeError:
        logger.warning("Device namespace '%s' not found in torch, try to load 'torch.cuda'.", device_name)
        return torch.cuda


def get_device_id() -> int:
    """Get current device id based on device type."""
    return get_torch_device().current_device()


# NOTE: this import must stay *below* the device primitives above.
# ``quantization.config`` triggers the quantization package ``__init__``,
# whose module chain (via ``checkpoint``) reaches modules that import the
# device primitives from here; keeping the primitives defined first makes
# that circular edge resolve against already-defined names.
from hyper_parallel.components.quantization.config import (  # pylint: disable=C0413
    LowPrecisionConfig,
)
from hyper_parallel.core.fully_shard.utils import validate_reduce_comm_interval  # pylint: disable=C0413


@dataclass
class CompileConfig:
    """Decoder-layer and joint-graph compile options exposed by the Trainer.

    In joint-graph mode, ``dynamic`` enables symbolic tracing. Only dimensions
    marked with ``torch._dynamo.mark_dynamic`` can vary between batches.
    ``fsdp_allgather_prefetch`` and ``fsdp_overlap_grad_reduce`` independently
    schedule FSDP parameter gathers and gradient reductions, including wait sinking.
    ``max_in_flight_gb`` follows PyTorch's overlap scheduler naming and binary
    units; here it bounds early all-gather replicas until first use, per phase.
    ``dvm`` selects torch_npu's DVM Inductor backend for joint-graph mode. It
    requires torch >= 2.10 and ``TORCHINDUCTOR_NPU_BACKEND=dvm`` to be set
    before torch_npu is imported; the graph-mode projection enables the
    ``regional`` Inductor pass.
    Eager FSDP2 module prefetch depths do not configure these graph passes.
    ``aclgraph_mode`` optionally records NPU joint-graph regions, with static
    replay guards or coordinated dynamic recapture. It defaults to ``"off"``.
    ``aclgraph_max_capture_regions`` limits native graph resources by keeping
    the largest device regions by FX node count; zero means unlimited.
    ``aclgraph_min_capture_nodes`` leaves smaller complete device regions eager
    before applying that budget; zero disables the minimum node count.
    """

    enabled: bool = False
    use_joint_graph: bool = False
    mode: str = "default"
    fullgraph: bool = False
    dynamic: bool = False
    backend: Optional[str] = None
    options: Optional[dict[str, Any]] = None
    dynamo_cache_size_limit: int = 256
    fsdp_allgather_prefetch: bool = True
    fsdp_overlap_grad_reduce: bool = True
    max_in_flight_gb: float = 0.25
    dvm: bool = False
    aclgraph_mode: str = "off"
    aclgraph_max_capture_regions: int = 0
    aclgraph_min_capture_nodes: int = 0

    def selects_graph_compiler(self) -> bool:
        """Return whether this config selects the graph-compiler trainer path."""
        return self.enabled and self.use_joint_graph

    def __post_init__(self) -> None:
        """Validate values that the YAML resolver cannot express precisely."""
        self._validate_booleans()
        if self.dvm and not self.selects_graph_compiler():
            raise ValueError(
                "compile.dvm requires the joint-graph compiler; set "
                "compile.enabled and compile.use_joint_graph"
            )
        self._validate_max_in_flight_gb()
        self._validate_aclgraph()
        self._validate_mode_and_backend()
        self._validate_options()
        self._validate_dynamo_cache_size_limit()

    def _validate_booleans(self) -> None:
        """Validate that every flag field is a real bool."""
        boolean_fields = (
            "enabled", "use_joint_graph", "fullgraph", "dynamic", "fsdp_allgather_prefetch",
            "fsdp_overlap_grad_reduce",
            "dvm",
        )
        for name in boolean_fields:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"compile.{name} must be a bool")

    def _validate_mode_and_backend(self) -> None:
        """Validate the compile mode and backend strings."""
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("compile.mode must be a non-empty string")
        if self.backend is not None and (
            not isinstance(self.backend, str) or not self.backend.strip()
        ):
            raise ValueError("compile.backend must be None or a non-empty string")

    def _validate_options(self) -> None:
        """Validate the optional compiler options mapping."""
        if self.options is not None and not isinstance(self.options, dict):
            raise TypeError("compile.options must be a mapping or None")
        if self.options and self.mode != "default" and not self.selects_graph_compiler():
            raise ValueError(
                "compile.options cannot be combined with a non-default compile.mode"
            )

    def _validate_dynamo_cache_size_limit(self) -> None:
        """Validate the positive dynamo cache size limit."""
        if (
            isinstance(self.dynamo_cache_size_limit, bool)
            or not isinstance(self.dynamo_cache_size_limit, int)
            or self.dynamo_cache_size_limit <= 0
        ):
            raise ValueError("compile.dynamo_cache_size_limit must be a positive integer")

    def _validate_aclgraph(self) -> None:
        """Validate capture selection and its native graph resource budget."""
        if self.aclgraph_mode not in ("off", "static", "dynamic"):
            raise ValueError("compile.aclgraph_mode must be 'off', 'static', or 'dynamic'")
        if self.aclgraph_mode != "off" and not self.selects_graph_compiler():
            raise ValueError("compile.aclgraph_mode requires enabled=True and use_joint_graph=True")
        count = self.aclgraph_max_capture_regions
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("compile.aclgraph_max_capture_regions must be a non-negative integer")
        minimum = self.aclgraph_min_capture_nodes
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise ValueError("compile.aclgraph_min_capture_nodes must be a non-negative integer")

    def _validate_max_in_flight_gb(self) -> None:
        """Validate the GiB bound on speculative FSDP all-gather replicas."""
        value = self.max_in_flight_gb
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("compile.max_in_flight_gb must be a finite non-negative number")


@dataclass
class FSDP2MixedPrecisionConfig:
    """FSDP2 mixed-precision policy expressed in YAML-friendly strings.

    All dtypes default to None, which means no mixed precision at all;
    the core ``MixedPrecisionPolicy`` then falls back to framework
    defaults. Dtype strings are resolved to Torch dtypes when the FSDP2 manager
    builds the core policy. ``custom_params`` maps exact root-relative parameter
    names or case-sensitive ``fnmatch`` patterns to ``param_dtype`` and/or
    ``reduce_dtype`` overrides. Missing fields
    inherit the policy; explicit None uses the stored compute dtype or the
    gradient's reduction dtype instead of the corresponding policy field.
    Names are resolved to Parameter objects before any FSDP unit is wrapped.
    Every key must match a parameter; overlapping keys must specify identical overrides.
    """

    param_dtype: Optional[Literal["bfloat16", "float16", "float32"]] = None
    reduce_dtype: Optional[Literal["bfloat16", "float16", "float32"]] = None
    output_dtype: Optional[Literal["bfloat16", "float16", "float32"]] = None
    cast_forward_inputs: bool = True
    custom_params: dict[str, dict[str, Optional[Literal["bfloat16", "float16", "float32"]]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate YAML overrides before model construction."""
        self._check_custom_param()

    def _check_custom_param(self) -> None:
        """Validate parameter names and dtype strings without changing the configuration."""
        if not isinstance(self.custom_params, Mapping):
            raise ValueError("mix_precision.custom_params must map parameter names to dtype dictionaries")
        for parameter_name, custom_dtypes in self.custom_params.items():
            if not isinstance(parameter_name, str) or not parameter_name:
                raise ValueError("mix_precision.custom_params keys must be non-empty parameter names or patterns")
            if not isinstance(custom_dtypes, Mapping):
                raise ValueError("mix_precision.custom_params values must be dtype dictionaries")
            if custom_dtypes.keys() - {"param_dtype", "reduce_dtype"}:
                raise ValueError("mix_precision.custom_params only supports param_dtype and reduce_dtype overrides")
            for dtype_name, dtype in custom_dtypes.items():
                if dtype not in (None, "bfloat16", "float16", "float32"):
                    raise ValueError(
                        f"mix_precision.custom_params[{parameter_name!r}].{dtype_name} "
                        f"must be bfloat16, float16, float32 or None, got {dtype!r}"
                    )


def _normalize_comm_fusion_modules(selectors: list[str]) -> list[str]:
    """Return unique selectors in user-specified order."""
    error = 'comm_fusion_modules must be a list such as ["root", "SelfAttention", "fqn:layers.0"]'
    if not isinstance(selectors, list):
        raise ValueError(error)
    normalized = {}
    for selector in selectors:
        if not isinstance(selector, str):
            raise ValueError(f"{error}, got {selector!r}")
        selector = selector.strip()
        prefix, _, target = selector.partition(":")
        if not selector.isidentifier() and not (prefix == "fqn" and all(target.split("."))):
            raise ValueError(f"{error}, got {selector!r}")
        normalized[selector] = None
    return list(normalized)


@dataclass
class FSDP2Config:
    """FSDP2 strategy configuration (06 §4.1).

    ``wrapper_class`` selects child units by exact runtime class name. An empty
    list retains automatic decoder discovery; expert units are discovered in
    either mode. Explicit wrapper FQNs select disjoint child units in
    forward execution order. Root parameter FQNs assign selected dense
    parameters to the root. Root backward prefetch targets are eager FSDP
    child-unit FQNs listed in the order in which to start their prefetches.

    ``comm_fusion_modules`` enables fusion for existing units selected by
    ``root``, a bare class name or ``fqn:<path>``. Global fusion still enables
    every unit. ``reduce_comm_interval`` sets the number of subsequent
    units that can overlap reduce-scatter in eager backward. None keeps the
    root's default, and zero waits immediately after submission.

    ``reshard_after_forward`` also controls the remaining root parameters.
    """
    dp_shard_size: int = 1
    edp_shard_size: int = 1
    replicate_params: list[str] = field(default_factory=list)
    mix_precision: FSDP2MixedPrecisionConfig = field(
        default_factory=FSDP2MixedPrecisionConfig
    )
    enable_offload: bool = False
    reshard_after_forward: bool = True
    reshard_after_backward: bool = True
    requires_grad_sync: bool = True
    backward_prefetch_depth: int = 1
    forward_prefetch_depth: int = 1
    comm_fusion: bool = False
    comm_fusion_zero_copy: Optional[bool] = None
    # Exact runtime class names; empty preserves automatic decoder discovery.
    wrapper_class: list[str] = field(default_factory=list)
    wrapper_fqns: list[str] = field(default_factory=list)
    root_param_fqns: list[str] = field(default_factory=list)
    root_replicate: bool = False
    gradient_scaling_after_reduce: bool = False
    root_comm_fusion: Optional[bool] = None
    root_backward_prefetch_fqns: list[str] = field(default_factory=list)
    vdp_shard_size: int = 1
    comm_fusion_modules: list[str] = field(default_factory=list)
    reduce_comm_interval: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate topology sizes, communication selectors and wait depths."""
        self.comm_fusion_modules = _normalize_comm_fusion_modules(self.comm_fusion_modules)
        if self.reduce_comm_interval is not None:
            validate_reduce_comm_interval(self.reduce_comm_interval)
        if not isinstance(self.wrapper_class, list) or any(
            not isinstance(name, str) or not name.isidentifier() for name in self.wrapper_class
        ):
            raise ValueError("wrapper_class must be a list of module class names")
        for field_name in ("wrapper_fqns", "root_param_fqns", "root_backward_prefetch_fqns"):
            fqns = getattr(self, field_name)
            if not isinstance(fqns, list) or any(
                not isinstance(fqn, str) or not all(part.strip() for part in fqn.split(".")) for fqn in fqns
            ) or len(set(fqns)) != len(fqns):
                raise ValueError(f"{field_name} must be a list of unique nonempty FQNs")
        if self.wrapper_fqns and self.wrapper_class:
            raise ValueError("wrapper_fqns and wrapper_class are mutually exclusive")
        if not isinstance(self.gradient_scaling_after_reduce, bool):
            raise TypeError("gradient_scaling_after_reduce must be a bool")
        if not isinstance(self.root_replicate, bool):
            raise TypeError("root_replicate must be a bool")
        if self.root_comm_fusion is not None and not isinstance(self.root_comm_fusion, bool):
            raise TypeError("root_comm_fusion must be a bool or None")
        if self.root_param_fqns and not self.wrapper_fqns:
            raise ValueError("root_param_fqns requires wrapper_fqns")
        # Mesh construction requires a plain int, excluding bool and enum members.
        # pylint: disable-next=unidiomatic-typecheck
        if type(self.vdp_shard_size) is not int or self.vdp_shard_size < 1:
            raise ValueError(f"vdp_shard_size must be a positive integer, got {self.vdp_shard_size!r}")
        if self.dp_shard_size < 1:
            raise ValueError("dp_shard_size must be greater than or equal to 1")
        if self.edp_shard_size < 1:
            raise ValueError("edp_shard_size must be greater than or equal to 1")
        if self.backward_prefetch_depth < 0:
            raise ValueError("backward_prefetch_depth must be greater than or equal to 0")
        if self.forward_prefetch_depth < 0:
            raise ValueError("forward_prefetch_depth must be greater than or equal to 0")
        if not isinstance(self.reshard_after_forward, bool):
            raise TypeError("reshard_after_forward must be a bool")



_MODEL_INIT_DTYPES = ("float16", "bfloat16", "float32")
_ACTIVATION_CHECKPOINT_MODES = ("off", "full", "selective", "hybrid")


@dataclass
class ModelBuildOptions:
    """Trainer-independent options for one model build.

    Mirrors the option surface consumed by the model-construction pipeline
    (``_transformers.model_builder.apply_model_infrastructure``) so a
    programmatic caller can drive the same entry point without
    constructing Trainer DTOs.
    """

    device: Optional[torch.device] = None
    # Final floating-point dtype after weights are loaded or initialized
    # from scratch; None preserves the initialization-path dtype.
    model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    activation_checkpoint: Optional[Any] = None
    compile: CompileConfig = field(default_factory=CompileConfig)
    # Validate DTensor placements (skip compile) instead of a production build.
    validate_placement: bool = False
    low_precision: Optional[LowPrecisionConfig] = None

    def __post_init__(self) -> None:
        """Normalize dict/string inputs and validate enum-like fields."""
        if isinstance(self.device, str):
            self.device = torch.device(self.device)
        elif self.device is not None and not isinstance(self.device, torch.device):
            raise TypeError(
                "ModelBuildOptions.device must be a torch.device, a device "
                f"string, or None; got {type(self.device).__name__}"
            )
        if (
            self.model_init_dtype is not None
            and self.model_init_dtype not in _MODEL_INIT_DTYPES
        ):
            raise ValueError(
                "model_init_dtype must be one of float16, bfloat16, float32, "
                f"or null; got {self.model_init_dtype!r}"
            )
        activation_checkpoint_mode = getattr(self.activation_checkpoint, "mode", None)
        if self.activation_checkpoint is not None and (
            activation_checkpoint_mode not in _ACTIVATION_CHECKPOINT_MODES
        ):
            raise ValueError(
                "activation_checkpoint must be a normalized configuration with mode "
                "off, full, selective, or hybrid; "
                f"got {self.activation_checkpoint!r}"
            )
        for name in ("validate_placement",):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"ModelBuildOptions.{name} must be a bool")
        if isinstance(self.compile, Mapping):
            self.compile = CompileConfig(**dict(self.compile))
        elif not isinstance(self.compile, CompileConfig):
            raise TypeError(
                "ModelBuildOptions.compile must be a CompileConfig or a "
                f"mapping; got {type(self.compile).__name__}"
            )
        if isinstance(self.low_precision, Mapping):
            self.low_precision = LowPrecisionConfig(**dict(self.low_precision))
        elif self.low_precision is not None and not isinstance(
            self.low_precision, LowPrecisionConfig
        ):
            raise TypeError(
                "ModelBuildOptions.low_precision must be a LowPrecisionConfig, "
                f"a mapping, or None; got {type(self.low_precision).__name__}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelBuildOptions":
        """Normalize a plain mapping (e.g. programmatic kwargs) into options."""
        if not isinstance(data, Mapping):
            raise TypeError(
                "ModelBuildOptions.from_dict requires a mapping; "
                f"got {type(data).__name__}"
            )
        return cls(**dict(data))


def normalize_build_options(
    value: Optional[Any],
) -> ModelBuildOptions:
    """Normalize None / mapping / ModelBuildOptions into ModelBuildOptions.

    This is the AutoModels-side normalization boundary: callers may pass a
    plain dict and receive this package's own options object, never a
    Trainer DTO.
    """
    if value is None:
        return ModelBuildOptions()
    if isinstance(value, ModelBuildOptions):
        return value
    if isinstance(value, Mapping):
        return ModelBuildOptions.from_dict(value)
    raise TypeError(
        "build options must be a ModelBuildOptions, a mapping, or None; "
        f"got {type(value).__name__}"
    )
