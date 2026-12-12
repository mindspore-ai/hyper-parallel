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
"""Compatibility for pinned Kimi remote source using moved Transformers output descriptors."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
import inspect
import sys
from threading import RLock
from types import ModuleType
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils import generic

from hyper_parallel.components.functional.attention_residuals import block_attention_residuals
from hyper_parallel.components.modules import KimiRMSNormGated
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import infer_slice_area_by_layout


_FLA_IMPORT_LOCK = RLock()
_MISSING = object()


class _KimiShortConvolution(nn.Conv1d):
    """Torch state-compatible constructor for the source KDA module."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        bias: bool = False,
        activation: str | None = "silu",
        backend: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> None:
        del backend, kwargs
        super().__init__(
            hidden_size,
            hidden_size,
            kernel_size,
            padding=kernel_size - 1,
            groups=hidden_size,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Unsupported Kimi source convolution activation {activation!r}")
        self.hidden_size = hidden_size
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Provide dense Torch semantics for source-only construction and diagnostics."""
        if cache is not None or output_final_state or cu_seqlens is not None:
            raise NotImplementedError(
                "Kimi source ShortConvolution cache/packed mode requires its model-family replacement"
            )
        if x.ndim != 3:
            raise ValueError("Kimi source ShortConvolution expects [batch, sequence, channels]")
        result = super().forward(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        if self.activation is not None:
            result = F.silu(result)
        return result, None


def _identity_tensor_cache(function: Callable[..., Any]) -> Callable[..., Any]:
    """Retain the source decorator interface without adding process-global caching."""
    return function


def _prepare_lens_from_mask(mask: torch.Tensor) -> torch.Tensor:
    return mask.sum(dim=-1, dtype=torch.int32)


def _prepare_cu_seqlens_from_mask(mask: torch.Tensor, dtype: torch.dtype | None = torch.int32) -> torch.Tensor:
    lens = _prepare_lens_from_mask(mask)
    return F.pad(lens.cumsum(dim=0, dtype=dtype), (1, 0))


def _unavailable_kda(*args: Any, **kwargs: Any) -> Any:
    del args, kwargs
    raise RuntimeError("Kimi KDA must be replaced by HyperParallel's KimiDeltaAttention model family before forward")


def _fla_source_modules() -> dict[str, ModuleType]:
    """Build import-only FLA shims; KDA execution belongs to the registered model family."""
    modules = {
        "fla": ModuleType("fla"),
        "fla.modules": ModuleType("fla.modules"),
        "fla.ops": ModuleType("fla.ops"),
        "fla.ops.kda": ModuleType("fla.ops.kda"),
        "fla.ops.utils": ModuleType("fla.ops.utils"),
        "fla.ops.utils.index": ModuleType("fla.ops.utils.index"),
        "fla.utils": ModuleType("fla.utils"),
    }
    for package_name in ("fla", "fla.ops", "fla.ops.utils"):
        modules[package_name].__path__ = []
    # The pinned text model requests hidden_size, eps and activation explicitly.
    modules["fla.modules"].FusedRMSNormGated = KimiRMSNormGated
    modules["fla.modules"].ShortConvolution = _KimiShortConvolution
    modules["fla.ops.kda"].chunk_kda = _unavailable_kda
    modules["fla.ops.kda"].fused_recurrent_kda = _unavailable_kda
    modules["fla.ops.utils.index"].prepare_cu_seqlens_from_mask = _prepare_cu_seqlens_from_mask
    modules["fla.ops.utils.index"].prepare_lens_from_mask = _prepare_lens_from_mask
    modules["fla.utils"].tensor_cache = _identity_tensor_cache
    return modules


@contextmanager
def kimi_fla_source_import_compat() -> Iterator[None]:
    """Load Kimi's pinned source without importing FLA's optional Triton kernels.

    The source KDA modules are replaced by HyperParallel before training forward;
    this scoped shim supplies only their constructor/state contracts. Restoring
    ``sys.modules`` immediately prevents the compatibility layer from changing
    FLA imports elsewhere in the process.
    """
    replacements = _fla_source_modules()
    with _FLA_IMPORT_LOCK:
        previous = {name: sys.modules.get(name, _MISSING) for name in replacements}
        sys.modules.update(replacements)
        try:
            yield
        finally:
            for name, module in previous.items():
                if module is _MISSING:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


def prepare_model_import() -> None:
    """Expose the real Transformers descriptor under its historical import location.

    This runs before remote modeling import. It preserves the native output
    capture isinstance protocol and all descriptor fields; it never replaces
    output-capture decorators or model forward methods.
    """
    if hasattr(generic, "OutputRecorder"):
        return
    # This version-dependent module is optional on older supported Transformers installations.
    from transformers.utils.output_capturing import OutputRecorder  # pylint: disable=import-outside-toplevel

    generic.OutputRecorder = OutputRecorder


def initialize_sharded_embedding(module: nn.Module, std: float) -> bool:
    """Apply the source initializer to a sharded embedding and clear its owned padding row."""
    if not isinstance(module, nn.Embedding) or not isinstance(module.weight, DTensor):
        return False
    weight = module.weight
    nn.init.normal_(weight, mean=0.0, std=std)
    padding = getattr(module, "_hp_global_padding_idx", module.padding_idx)
    if padding is None:
        return True
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    local_rank = weight.layout.rank_list.index(rank)
    start, end = infer_slice_area_by_layout(weight.layout, local_rank, weight.shape)[0]
    if start <= padding < end:
        with torch.no_grad():
            weight.to_local()[padding - start].zero_()
    return True


def prepare_training_initialization(source_class: type[nn.Module]) -> None:
    """Adapt text initialization and weight-tying metadata to the training runtime."""
    source_init = getattr(source_class.__init__, "__globals__", {})
    language_class = source_init.get("KimiLinearForCausalLM")
    if language_class is None:
        return
    # The pinned text class uses the list form expected by Transformers 4.
    if getattr(language_class, "_tied_weights_keys", None) == ["lm_head.weight"]:
        language_class._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    base_class = language_class.__init__.__globals__["KimiPreTrainedModel"]
    native = base_class._init_weights
    if getattr(native, "k3_shard_safe", False):
        return

    @wraps(native)
    def initialize(self: nn.Module, module: nn.Module) -> None:
        if not initialize_sharded_embedding(module, self.config.initializer_range):
            native(self, module)

    initialize.k3_shard_safe = True
    base_class._init_weights = initialize


def prepare_training_mask_protocol(source_class: type[nn.Module]) -> None:
    """Bind the pinned language source's legacy keyword names to the installed HF mask API.

    This compatibility binding is local to the imported model source. It only
    supports cache-free training, where cache_position is redundant with the
    full input span; cached inference must retain a matching native source API.
    """
    language_namespace = _language_model_namespace(source_class)
    native = language_namespace["create_causal_mask"]
    if getattr(native, "k3_training_protocol", False):
        return
    legacy = "input_embeds" in inspect.signature(native).parameters

    def training_mask(*, input_embeds: Any, cache_position: Any = None, **kwargs: Any) -> Any:
        """Forward explicit masks and leave implicit causality to the attention families."""
        if (getattr(kwargs.get("config"), "_hp_k3_training", False)
                and kwargs.get("past_key_values") is None and kwargs.get("attention_mask") is None):
            return None
        if legacy:
            return native(input_embeds=input_embeds, cache_position=cache_position, **kwargs)
        if kwargs.get("past_key_values") is not None:
            raise ValueError("K3 legacy mask compatibility supports cache-free training only")
        return native(inputs_embeds=input_embeds, **kwargs)

    training_mask.k3_training_protocol = True
    language_namespace["create_causal_mask"] = training_mask


def prepare_attention_residual_protocol(source_class: type[nn.Module]) -> None:
    """Route Kimi's source-owned residual state through the shared AttnRes function.

    The remote model owns block boundaries, parameter names, and history lifetime.
    This binding reuses the common eager or fused math without changing that contract.
    """
    language_namespace = _language_model_namespace(source_class)
    native = language_namespace.get("_apply_attn_res")
    if not callable(native):
        raise ValueError("Pinned K3 source must expose its Attention Residual function")
    if getattr(native, "hp_shared_attention_residual", False):
        return

    def shared_attention_residual(prefix: Any, history: Any, projection: nn.Module, norm: nn.Module) -> Any:
        """Keep source module parameters and pass their tensors to the shared kernel."""
        projection_weight = getattr(projection, "weight", None)
        norm_weight = getattr(norm, "weight", None)
        norm_eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        backend = getattr(projection, "_hp_attention_residual_backend", None)
        if backend is None:
            return native(prefix, history, projection, norm)
        if not isinstance(projection_weight, torch.Tensor) or not isinstance(norm_weight, torch.Tensor):
            raise TypeError("K3 Attention Residual requires tensor projection and norm weights")
        if norm_eps is None:
            raise TypeError("K3 Attention Residual norm must expose its epsilon")
        if backend not in ("eager", "ascendc"):
            raise ValueError("K3 attention_residual_backend must be eager or ascendc")
        return block_attention_residuals(
            prefix, history, projection_weight, norm_weight, norm_eps=norm_eps, backend=backend
        )

    shared_attention_residual.hp_shared_attention_residual = True
    language_namespace["_apply_attn_res"] = shared_attention_residual


def configure_attention_residual_backend(model: nn.Module, config: Any) -> None:
    """Configure each source residual projection without process-global backend state."""
    text_config = getattr(config, "text_config", config)
    backend = getattr(text_config, "attention_residual_backend", None)
    if backend is None:
        backend = getattr(text_config, "attn_res_backend", "eager")
    if backend not in ("eager", "ascendc"):
        raise ValueError("K3 attention_residual_backend must be eager or ascendc")
    projections = [
        module for name, module in model.named_modules()
        if name.endswith("_res_proj") and isinstance(module, nn.Linear)
    ]
    if getattr(text_config, "attn_res_block_size", None) is not None and not projections:
        raise ValueError("K3 config enables Attention Residual but exposes no source residual projections")
    for projection in projections:
        projection._hp_attention_residual_backend = backend


def _language_model_namespace(source_class: type[nn.Module]) -> dict[str, Any]:
    """Find the pinned text source namespace used by remote Kimi wrappers."""
    source_namespace = source_class.__init__.__globals__
    language_class = source_namespace.get("KimiLinearForCausalLM")
    if language_class is None:
        raise ValueError("Pinned K3 source must expose its language architecture")
    model_class = language_class.__init__.__globals__.get("KimiLinearModel")
    if model_class is None:
        raise ValueError("Pinned K3 source must expose KimiLinearModel")
    return model_class.__init__.__globals__


__all__ = [
    "prepare_attention_residual_protocol",
    "configure_attention_residual_backend",
    "kimi_fla_source_import_compat",
    "prepare_model_import",
    "prepare_training_mask_protocol",
]
