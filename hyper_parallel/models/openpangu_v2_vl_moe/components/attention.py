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
"""Pangu attention construction with shared forward, checkpoint and parallel algorithms.

Only parameter allocation and reset policy are model-owned. The public MLA/DSA
implementations retain all projection, rotary, attention and communication math.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import math
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import MultiLatentAttention, DeepseekSparseAttention, RMSNorm
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    DeepseekSparseAttentionModule,
)
from hyper_parallel.components.modules.module_family import build_family, get_module_family, register_module_family
from hyper_parallel.models.replacement import module_replacement


def _fused_norm(width: int, eps: float, factory_kwargs: dict) -> nn.Module:
    """Allocate the model's fused norm on the requested device during meta preparation."""
    device = factory_kwargs.get("device")
    with torch.device(device) if device is not None else nullcontext():
        return RMSNorm(hidden_size=width, eps=eps).to(dtype=factory_kwargs.get("dtype"))


def _finish_construction(module: nn.Module, source: nn.Module | None, layer_idx: int | None) -> None:
    """Keep per-layer identity outside the shared model configuration."""
    if layer_idx is not None and (isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0):
        raise ValueError("attention layer_idx must be a nonnegative integer")
    if source is None and layer_idx is not None:
        module.layer_idx = layer_idx
    module.init_method_std = getattr(module.config if source is None else source, "init_method_std", None)


class OpenPanguV2MultiLatentAttentionModule(MultiLatentAttentionModule):
    """Allocate Pangu projection biases and norms while inheriting shared MLA math."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None,
                 layer_idx: int | None = None) -> None:
        """Construct model-owned parameters and retain an independent layer index."""
        super().__init__(config=config, module=module, layer_idx=layer_idx)
        _finish_construction(self, module, layer_idx)

    def _initialize_config(self, config: Any) -> None:
        """Construct the same parameter tree directly, without an intermediate HF model."""
        self.config = config
        dimensions = {
            "num_heads": config.num_attention_heads,
            "q_lora_rank": config.q_lora_rank,
            "kv_lora_rank": config.kv_lora_rank,
            "qk_nope_head_dim": config.qk_nope_head_dim,
            "qk_rope_head_dim": config.qk_rope_head_dim,
            "v_head_dim": config.v_head_dim,
        }
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions.values()):
            raise ValueError("MLA dimensions must be positive integers, including q_lora_rank")
        if dimensions["qk_rope_head_dim"] % 2:
            raise ValueError("MLA rotary dimension must be even")
        for name, value in dimensions.items():
            setattr(self, name, value)
        self.num_key_value_heads = getattr(config, "num_key_value_heads", None) or self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim ** -0.5
        self.scaling = self._config_scaling(config, self.scaling)
        if (isinstance(self.scaling, bool) or not isinstance(self.scaling, (int, float))
                or not math.isfinite(self.scaling) or self.scaling <= 0):
            raise ValueError("MLA scaling must be finite and positive")
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.is_causal = getattr(config, "is_causal", True)
        self.sliding_window = getattr(config, "sliding_window", None)
        self.rotary_interleaved = getattr(config, "rotary_interleaved", getattr(config, "rope_interleave", False))
        if not isinstance(self.rotary_interleaved, bool):
            raise TypeError("MLA rotary_interleaved must be bool")
        if getattr(config, "use_mome", False) or getattr(config, "param_sink_number", 0) > 0:
            raise ValueError("MLA config construction does not support MOME or parameter-sink attention")
        self._source_is_fused = True
        self._q_latent_output_size = self.q_lora_rank
        self._kv_latent_output_size = self.kv_lora_rank + self.qk_rope_head_dim
        hidden_size = config.hidden_size
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size <= 0:
            raise ValueError("MLA hidden_size must be a positive integer")
        dtype = getattr(config, "parameter_init_dtype", getattr(config, "dtype", None))
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.removeprefix("torch."))
        factory_kwargs = {
            "dtype": dtype, "device": getattr(config, "parameter_init_device", getattr(config, "device", None)),
        }
        bias = getattr(config, "attention_bias", False)
        biases = {name: getattr(config, name, default) for name, default in (
            ("qkv_bias", bias), ("q_b_proj_bias", False), ("kv_b_proj_bias", False), ("o_proj_bias", bias),
        )}
        if any(not isinstance(value, bool) for value in biases.values()):
            raise TypeError("MLA projection bias options must be bool")
        self.linear_qkv = nn.Linear(
            hidden_size, self._q_latent_output_size + self._kv_latent_output_size,
            bias=biases["qkv_bias"], **factory_kwargs,
        )
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_a_layernorm = _fused_norm(self.q_lora_rank, eps, factory_kwargs)
        self.kv_a_layernorm = _fused_norm(self.kv_lora_rank, eps, factory_kwargs)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim,
                                 bias=biases["q_b_proj_bias"], **factory_kwargs)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=biases["kv_b_proj_bias"], **factory_kwargs,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, hidden_size,
                               bias=biases["o_proj_bias"], **factory_kwargs)
        std = getattr(config, "init_method_std", None)
        if std is not None and (isinstance(std, bool) or not isinstance(std, (int, float))
                                or not math.isfinite(std) or std <= 0):
            raise ValueError("MLA init_method_std must be finite and positive")

    def reset_parameters(self) -> None:
        """Initialize direct-config parameters without overriding a source model's initializer."""
        # HF initialization already visits converted Linear/Norm children. The replacement
        # framework also invokes this method after it, so source conversions must not reset them again.
        if not self._config_initialization:
            return
        for projection in (self.linear_qkv, self.q_b_proj, self.kv_b_proj, self.o_proj):
            std = getattr(self.config, "init_method_std", None)
            if std is None:
                projection.reset_parameters()
            else:
                nn.init.normal_(projection.weight, std=std)
                if projection.bias is not None:
                    nn.init.zeros_(projection.bias)
        nn.init.ones_(self.q_a_layernorm.weight)
        nn.init.ones_(self.kv_a_layernorm.weight)


class OpenPanguV2DeepseekSparseAttentionModule(DeepseekSparseAttentionModule):
    """Allocate Pangu indexer and latent parameters while inheriting shared DSA math."""

    def __init__(
        self, *, config: Any = None, module: nn.Module | None = None, layer_idx: int | None = None,
        module_fqn: str = "", context: Any = None, kv_cp_size: int = 1, kv_cp_strategy: str = "allgather",
        cp_comm_overlap: bool = False, dense_warmup: bool | None = None,
    ) -> None:
        """Compose shared sparse execution with model-owned config and layer identity."""
        super().__init__(config=config, module=module, layer_idx=layer_idx, module_fqn=module_fqn, context=context,
                         kv_cp_size=kv_cp_size, kv_cp_strategy=kv_cp_strategy,
                         cp_comm_overlap=cp_comm_overlap, dense_warmup=dense_warmup)
        _finish_construction(self, module, layer_idx)

    def _initialize_options(self, module: nn.Module | None) -> None:
        """Read model-specific sparse and rotary policies without changing shared defaults."""
        if module is not None:
            super()._initialize_options(module)
            return
        config = self.config
        self.scaling = self._config_scaling(config)
        if (isinstance(self.scaling, bool) or not isinstance(self.scaling, (int, float))
                or not math.isfinite(self.scaling) or self.scaling <= 0):
            raise ValueError("DSA scaling must be finite and positive")
        dropout = getattr(config, "sparse_attention_dropout", getattr(config, "attention_dropout", 0.0))
        if dropout != 0.0:
            raise ValueError("OpenPangu sparse attention requires attention_dropout=0")
        self.rotary_interleaved = getattr(config, "rotary_interleaved", getattr(config, "rope_interleaved", True))
        self.index_rotary_interleaved = getattr(
            config, "index_rotary_interleaved", getattr(config, "index_rope_interleaved", False),
        )
        if any(not isinstance(value, bool) for value in (self.rotary_interleaved, self.index_rotary_interleaved)):
            raise TypeError("DSA rotary layout fields must be bool")
        self.dsa_loss_coeff = getattr(config, "dsa_loss_coeff", 0.0)
        self.freeze_dsa = bool(getattr(config, "freeze_DSA", getattr(config, "freeze_dsa", False)))
        self.dsa_dense_warm_up = bool(getattr(config, "dsa_dense_warm_up", False))
        if getattr(config, "param_sink_number", 0) > 0 or getattr(config, "use_mome", False):
            raise ValueError("OpenPangu sparse attention requires the standard non-sink, non-MOME path")

    @staticmethod
    def _config_norm(config: Any, width: int, factory_kwargs: dict, *, indexer: bool = False) -> nn.Module:
        """Select explicit normalization semantics while retaining the native default layout."""
        kind = getattr(config, "index_norm_type", "layer_norm") if indexer else getattr(
            config, "latent_norm_type", "torch_rms_norm")
        eps = getattr(config, "rms_norm_eps", 1e-6)
        if indexer:
            index_eps = getattr(config, "index_norm_eps", None)
            eps = (1e-6 if kind == "layer_norm" else eps) if index_eps is None else index_eps
        if kind == "layer_norm":
            return nn.LayerNorm(width, eps=eps, **factory_kwargs)
        if kind == "torch_rms_norm":
            return nn.RMSNorm(width, eps=eps, **factory_kwargs)
        if kind == "rms_norm":
            return _fused_norm(width, eps, factory_kwargs)
        raise ValueError("normalization type must be layer_norm, torch_rms_norm or rms_norm")

    def _initialize_config_layers(self, config: Any) -> None:
        """Allocate the native parameter tree without constructing a Transformers model."""
        dtype = getattr(config, "parameter_init_dtype", getattr(config, "dtype", None))
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.removeprefix("torch."))
        factory_kwargs = {
            "device": getattr(config, "parameter_init_device", getattr(config, "device", None)), "dtype": dtype,
        }
        bias = getattr(config, "attention_bias", False)
        biases = {name: getattr(config, name, default) for name, default in (
            ("qkv_bias", bias), ("q_b_proj_bias", False), ("kv_b_proj_bias", False),
            ("o_proj_bias", bias), ("index_projection_bias", False),
        )}
        if any(not isinstance(value, bool) for value in biases.values()):
            raise TypeError("DSA projection bias options must be bool")
        self._q_latent_output_size = self.q_lora_rank
        self._kv_latent_output_size = self.kv_lora_rank + self.qk_rope_head_dim
        self.linear_qkv = nn.Linear(
            config.hidden_size, self._q_latent_output_size + self._kv_latent_output_size,
            bias=biases["qkv_bias"], **factory_kwargs,
        )
        self.q_a_layernorm = self._config_norm(config, self.q_lora_rank, factory_kwargs)
        self.kv_a_layernorm = self._config_norm(config, self.kv_lora_rank, factory_kwargs)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=biases["q_b_proj_bias"], **factory_kwargs,
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=biases["kv_b_proj_bias"], **factory_kwargs,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, config.hidden_size, bias=biases["o_proj_bias"], **factory_kwargs,
        )
        self.indexer = nn.Module()
        self.indexer.n_heads, self.indexer.head_dim = self.num_index_heads, self.index_head_dim
        self.indexer.index_topk = self.index_topk
        self.indexer.wq_b = nn.Linear(
            self.q_lora_rank, self.num_index_heads * self.index_head_dim,
            bias=biases["index_projection_bias"], **factory_kwargs,
        )
        self.indexer.wk = nn.Linear(config.hidden_size, self.index_head_dim,
                                    bias=biases["index_projection_bias"], **factory_kwargs)
        self.indexer.k_norm = self._config_norm(config, self.index_head_dim, factory_kwargs, indexer=True)
        self.indexer.weights_proj = nn.Linear(config.hidden_size, self.num_index_heads,
                                              bias=biases["index_projection_bias"], **factory_kwargs)
        freeze = getattr(config, "freeze_indexer", False)
        if not isinstance(freeze, bool):
            raise TypeError("freeze_indexer must be bool")
        self.indexer.requires_grad_(not freeze)
        if hasattr(config, "freeze_indexer"):
            self.freeze_dsa = freeze
        std = getattr(config, "init_method_std", None)
        if std is not None and (isinstance(std, bool) or not isinstance(std, (int, float))
                                or not math.isfinite(std) or std <= 0):
            raise ValueError("DSA init_method_std must be finite and positive")

    def reset_parameters(self) -> None:
        """Initialize native/meta parameters without resetting converted source weights."""
        if not self._config_initialization:
            return
        for child in (
            self.linear_qkv, self.q_a_layernorm, self.kv_a_layernorm, self.q_b_proj,
            self.kv_b_proj, self.o_proj, self.indexer.wq_b, self.indexer.wk,
            self.indexer.k_norm, self.indexer.weights_proj,
        ):
            std = getattr(self.config, "init_method_std", None)
            if isinstance(child, nn.Linear) and std is not None:
                nn.init.normal_(child.weight, std=std)
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
            else:
                child.reset_parameters()


@module_replacement
def OpenPanguV2MultiLatentAttention(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None, layer_idx: int | None = None,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
    strategy: str = "expanded_ulysses", overlap: bool = False,
    ulysses_degree: int | None = None, kv_exchange: str = "all_gather",
) -> nn.Module:
    """Build model-owned initialization through the existing MLA family contract."""
    return build_family(OpenPanguV2MultiLatentAttention, config=config, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh, layer_idx=layer_idx,
                        strategy=strategy, overlap=overlap, ulysses_degree=ulysses_degree, kv_exchange=kv_exchange)


@module_replacement
def OpenPanguV2DeepseekSparseAttention(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None, layer_idx: int | None = None,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
    kv_cp_size: int = 1, kv_cp_strategy: str = "allgather",
    cp_comm_overlap: bool = False, dense_warmup: bool | None = None,
) -> nn.Module:
    """Build model-owned initialization through the existing sparse-attention contract."""
    return build_family(OpenPanguV2DeepseekSparseAttention, config=config, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh, layer_idx=layer_idx, kv_cp_size=kv_cp_size,
                        kv_cp_strategy=kv_cp_strategy, cp_comm_overlap=cp_comm_overlap, dense_warmup=dense_warmup)


# Separate registrations retain shared selection/layout rules without changing public families.
register_module_family(replace(
    get_module_family(MultiLatentAttention), name="openpangu_v2_mla", baseline=OpenPanguV2MultiLatentAttention,
    variants={
        "local": __name__ + ".OpenPanguV2MultiLatentAttentionModule",
        "cp": __package__ + ".attention_cp.OpenPanguV2CPMultiLatentAttentionModule",
    },
))
register_module_family(replace(
    get_module_family(DeepseekSparseAttention), name="openpangu_v2_dsa", baseline=OpenPanguV2DeepseekSparseAttention,
    variants={
        "local": __name__ + ".OpenPanguV2DeepseekSparseAttentionModule",
        "cp": __package__ + ".attention_cp.OpenPanguV2CPDeepseekSparseAttentionModule",
    },
))
