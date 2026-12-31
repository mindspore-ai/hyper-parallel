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
"""Bind CSA2 low-precision policies before local, TP and CP execution.

The family variants inherit this layer, so packing occurs at producer hooks
before transport. Each build binds its own config; disabled policies leave
the base hooks unchanged. Main KV is packed once and shared by consumers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.quantization.config import (
    CSA2MainKVFormat,
    CSA2SWAKVFormat,
    LowPrecisionConfig,
)
from hyper_parallel.components.quantization.quantizers.csa2 import (
    CSA2CacheQuantizer,
    indexer_qk_quantize_dequantize,
)
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor
from .compressed_sparse_attention2 import CompressedSparseAttention2Module


class MainKVQATStrategy:
    """Pack a Full owner Main KV for sharing across consumer layers."""

    def __init__(self, format_config: CSA2MainKVFormat) -> None:
        """Bind a Main KV cache quantizer from the configured format."""
        if not isinstance(format_config, CSA2MainKVFormat):
            raise TypeError("MainKVQATStrategy requires a CSA2MainKVFormat.")
        self.format_config = format_config
        self.quantizer = CSA2CacheQuantizer("main_kv", format_config.scale_format)

    def quantize(self, compressed_kv: Tensor) -> Tensor:
        """Keep a physical FP4 cache while preserving STE gradients to the producer."""
        return self.quantizer.quantize(compressed_kv)


class SWAKVQATStrategy:
    """Pack local SWA KV before attention consumption."""

    def __init__(self, format_config: CSA2SWAKVFormat) -> None:
        """Bind a SWA KV cache quantizer from the configured format."""
        if not isinstance(format_config, CSA2SWAKVFormat):
            raise TypeError("SWAKVQATStrategy requires a CSA2SWAKVFormat.")
        self.format_config = format_config
        self.quantizer = CSA2CacheQuantizer("swa_kv", format_config.scale_format)

    def quantize(self, kv: Tensor) -> Tensor:
        """Hold local SWA KV in physical FP8 form until attention reads it."""
        return self.quantizer.quantize(kv)


class IndexerQATPolicy:
    """Apply MXFP4 query QDQ and pack each Full layer's shared key once.

    Selection and KL decode the same bytes that the shared state publishes.
    The query round trip and cache boundaries both preserve identity STE gradients.
    """

    def __init__(self) -> None:
        """Bind the fixed Indexer K cache quantizer."""
        self._quantizer = CSA2CacheQuantizer("indexer_k")

    def quantize_query(self, query: Tensor) -> Tensor:
        """Apply MXFP4 QDQ after RoPE, preserving an identity STE gradient."""
        return indexer_qk_quantize_dequantize(query)

    def pack_owned_key(self, key: Tensor) -> tuple[Tensor, Tensor]:
        """Pack once and decode the same bytes for scoring and KL.

        Returns:
            The differentiable decoded key and its packed shared cache.
        """
        cache = self._quantizer.quantize(key)
        return CSA2CacheQuantizer.dequantize(cache), cache


class QuantizedCompressedSparseAttention2Module(CompressedSparseAttention2Module):
    """Bind producer-side CSA2 policies for local and parallel variants."""

    def __init__(self, module: nn.Module | None = None, *, config: Any = None, layer_idx: int = 0,
                 replace_indexer: bool = True,
                 low_precision: LowPrecisionConfig | None = None,
                 context: Mapping[str, Any] | None = None, module_fqn: str = "") -> None:
        """Construct attention and bind explicit or enabled context cache policies.

        Args:
            module: Source module whose parameters and buffers are adopted.
            config: Architecture config used when no source module is supplied.
            layer_idx: Layer index used for construction from config.
            replace_indexer: Whether to adapt the source Indexer.
            low_precision: Explicit cache policy, taking precedence over context.
            context: Runtime context containing the enabled cache policy.
        """
        super().__init__(module, config=config, layer_idx=layer_idx,
                         replace_indexer=replace_indexer, module_fqn=module_fqn, context=context)
        if low_precision is None:
            policy = context.get("low_precision") if isinstance(context, Mapping) else None
            if isinstance(policy, LowPrecisionConfig) and policy.enabled:
                low_precision = policy
        if low_precision is not None and context and context.get("model_low_precision") is not None:
            for rule in low_precision.linear:
                name = rule.match.removeprefix(f"{module_fqn}.")
                if name == "indexer.q_b_proj" and not self.is_index_source:
                    continue
                try:
                    source = self.get_submodule(name)
                except AttributeError as error:
                    raise ValueError(f"CSA2 quantized Linear target {rule.match!r} does not exist") from error
                if module is not None:
                    self.set_submodule(name, Linear.from_linear(source, name=name))
        self._main_kv_qat_strategy = None
        self._swa_kv_qat_strategy = None
        if low_precision is not None:
            if low_precision.main_kv is not None:
                self._main_kv_qat_strategy = MainKVQATStrategy(low_precision.main_kv)
            if low_precision.swa_kv is not None:
                self._swa_kv_qat_strategy = SWAKVQATStrategy(low_precision.swa_kv)
            if low_precision.indexer_qk is not None and self.is_index_source:
                self.indexer.set_qk_policy(IndexerQATPolicy())

    def set_main_kv_qat_strategy(self, strategy: MainKVQATStrategy | None) -> None:
        """Bind or clear the Main KV strategy on an existing module."""
        self._main_kv_qat_strategy = strategy

    def set_swa_kv_qat_strategy(self, strategy: SWAKVQATStrategy | None) -> None:
        """Bind or clear the SWA KV strategy on an existing module."""
        self._swa_kv_qat_strategy = strategy

    def _apply_swa_kv_qat(self, key_value: Tensor) -> Tensor:
        """Pack local SWA KV when its policy is enabled."""
        return self._swa_kv_qat_strategy.quantize(key_value) if self._swa_kv_qat_strategy is not None else key_value

    def _apply_main_kv_qat(self, compressed: Tensor) -> Tensor:
        """Pack Main KV once, preserving already-packed CP or shared banks."""
        if self._main_kv_qat_strategy is None or isinstance(compressed, CSA2CacheTensor):
            return compressed
        return self._main_kv_qat_strategy.quantize(compressed)


__all__ = [
    "MainKVQATStrategy",
    "SWAKVQATStrategy",
    "IndexerQATPolicy",
    "QuantizedCompressedSparseAttention2Module",
]
