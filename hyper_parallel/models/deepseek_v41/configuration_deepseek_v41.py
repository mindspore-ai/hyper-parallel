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
"""Configuration and Engram assets for DeepSeek-V4.1 training."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config


def _is_prime(value: int) -> bool:
    """Return whether ``value`` is prime."""
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    limit = math.isqrt(value)
    return all(value % divisor for divisor in range(3, limit + 1, 2))


def _next_unused_prime(start: int, seen: set[int]) -> int:
    """Return the first unused prime strictly greater than ``start``."""
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def build_scaled_engram_buckets(
        layer_ids: Iterable[int],
        *,
        bucket_base: int,
        max_ngram_size: int,
        num_heads: int,
) -> tuple[list[list[list[int]]], list[int]]:
    """Build synchronized prime buckets and table sizes for scaled Engram.

    Args:
        layer_ids: Decoder layers that contain an Engram module.
        bucket_base: Approximate rows assigned to each n-gram/head bucket.
        max_ngram_size: Largest n-gram included in the hash.
        num_heads: Independent Engram hash heads.

    Returns:
        Nested prime moduli ``[layer][ngram][head]`` and the exact number of
        embedding rows required by every layer.

    Raises:
        ValueError: If a shape argument cannot describe a useful table.
    """
    layer_ids = list(layer_ids)
    if not layer_ids:
        raise ValueError("scaled Engram requires at least one layer")
    if bucket_base < 2:
        raise ValueError("engram bucket_base must be at least 2")
    if max_ngram_size < 2:
        raise ValueError("engram max_ngram_size must be at least 2")
    if num_heads <= 0:
        raise ValueError("engram num_heads must be positive")

    seen: set[int] = set()
    all_primes: list[list[list[int]]] = []
    table_sizes: list[int] = []
    for _ in layer_ids:
        layer_primes: list[list[int]] = []
        for _ in range(max_ngram_size - 1):
            head_primes: list[int] = []
            current = bucket_base - 1
            for _ in range(num_heads):
                current = _next_unused_prime(current, seen)
                seen.add(current)
                head_primes.append(current)
            layer_primes.append(head_primes)
        all_primes.append(layer_primes)
        table_sizes.append(sum(prime for row in layer_primes for prime in row))
    return all_primes, table_sizes


@dataclass(frozen=True)
class DeepseekV41BuildOptions:
    """Choose implementations for a directly assembled decoder."""

    use_mega_moe: bool = False
    use_mega_mhc: bool = False
    use_mega_gate: bool = False
    expert_dispatch_mode: str = "push"
    main_kv_comm: str = "all_gather"
    index_k_comm: str = "all_gather"
    indexer_load_balance: str = "none"
    indexer_balance_block_size: int | None = None
    indexer_zigzag_min_length: int | None = None
    replicate_indexer: bool = False


def build_config(
        config: dict[str, Any],
        engram_assets_path: str,
        config_path: str | None = None,
) -> DeepseekV4Config:
    """Build the Transformers config from final recipe dimensions and local Engram metadata.

    Args:
        config: Model fields under ``model.config``, including the per-layer attention layout.
        engram_assets_path: Token hash tables matching the recipe's Engram layers and head width.
        config_path: Optional source identity for code generation and HF weight loading.
    """
    depth = config["num_hidden_layers"]
    if depth < 1 or len(config["v41_compress_ratios"]) != depth:
        raise ValueError("v41_compress_ratios must contain one entry per decoder layer")
    for name in ("v41_kv_source_layer_ids", "v41_index_source_layer_ids", "v41_engram_layer_ids"):
        if any(not 0 <= layer < depth for layer in config[name]):
            raise ValueError(f"{name} must reference layers within num_hidden_layers")
    if config["num_attention_heads"] % config["o_groups"]:
        raise ValueError("num_attention_heads must be divisible by o_groups")
    if config["n_routed_experts"] < config["num_experts_per_tok"]:
        raise ValueError("n_routed_experts must be at least num_experts_per_tok")
    if config.get("engram_storage_backend", "device") not in ("device", "host"):
        raise ValueError("engram_storage_backend must be 'device' or 'host'")
    assets_path = Path(engram_assets_path).expanduser().resolve()
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    if assets.get("source_model_type") != "deepseek_v41" or assets["head_dim"] != config["v41_engram_head_dim"]:
        raise ValueError("Engram assets must match the recipe's model type and v41_engram_head_dim")
    rows = dict(zip(assets["layer_ids"], assets["num_embeddings"], strict=True))
    if not rows.keys() >= set(config["v41_engram_layer_ids"]):
        raise ValueError("Engram assets are missing a configured layer")

    # The V4 backbone uses homogeneous layer types. V4.1 selects its attention roles separately.
    fields = {
        "layer_types": ["sliding_attention"] * depth,
        "mlp_layer_types": ["moe"] * depth,
        "compress_rates": {"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        "v41_dspark_depth": 0,
        "v41_dspark_target_layer_ids": [],
        "v41_vision_enabled": False,
        "engram_storage_backend": "device",
        "engram_max_pending_entries": 1_000_000,
        "engram_max_sparse_rows_per_step": 1_000_000,
        "v41_indexer_loss_coeff": 1.0e-3,
        "moe_aux_loss_coeff": 0.0,
        "moe_router_bias_update_rate": 0.0,
        "moe_router_force_load_balancing": False,
        **config,
        "architectures": ["DeepseekV41ForCausalLM"],
        "use_cache": False,
        "v41_engram_assets_path": str(assets_path),
        "v41_engram_num_embeddings": [rows[layer] for layer in config["v41_engram_layer_ids"]],
        "v41_engram_table_pad_multiple": assets.get("table_pad_multiple", 16),
        "v41_engram_bucket_base": assets["bucket_base"],
        "v41_source_model_type": assets["source_model_type"],
        "engram_sparse_adam_config": config.get("engram_sparse_adam_config") or {"lr": 1.0e-3},
    }
    fields["router_aux_loss_coef"] = fields["moe_aux_loss_coeff"]
    fields["router_bias_update_rate"] = fields["moe_router_bias_update_rate"]
    result = cast(DeepseekV4Config, DeepseekV4Config.from_dict(fields))
    result._attn_implementation = "eager"  # pylint: disable=protected-access
    if config_path:
        result.name_or_path = str(Path(config_path).expanduser().resolve())
    return result


__all__ = ["DeepseekV41BuildOptions", "build_config", "build_scaled_engram_buckets"]
