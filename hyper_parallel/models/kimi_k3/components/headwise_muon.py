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

"""Kimi K3 logical matrix views for the shared Muon optimizer."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.optim import Muon


class _HeadViews:
    """Keep only model dimensions in the optimizer, including on pipeline stages."""

    def __init__(self, config: Any) -> None:
        """Read the same head widths as KDA, MLA and MoonViT."""
        text = config.text_config
        vision = config.vision_config
        self.kda = text.linear_attn_config["head_dim"]
        self.key = text.qk_nope_head_dim
        self.value = text.v_head_dim
        self.query = self.key + text.qk_rope_head_dim
        self.latents = (text.q_lora_rank, text.kv_lora_rank + text.qk_rope_head_dim)
        width = getattr(vision, "qkv_hidden_size", None)
        if width is None:
            width = vision.vt_hidden_size
        heads = vision.vt_num_attention_heads
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError(f"K3 Muon cannot split vision QKV width {width} across {heads} heads")
        self.vision = width // heads

    @staticmethod
    def _heads(name: str, matrix: Tensor, width: int) -> Tensor:
        if matrix.ndim != 2 or width <= 0 or matrix.size(0) % width:
            raise ValueError(f"K3 Muon expected whole {width}-row blocks for {name}, got {tuple(matrix.shape)}")
        return matrix.view(-1, width, matrix.size(1))

    def __call__(self, name: str, matrix: Tensor) -> list[Tensor]:
        """Return storage-sharing views so Muon writes updates back in the original order."""
        if name.endswith(("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            return [self._heads(name, matrix, self.kda)]
        if name.endswith("self_attn.q_b_proj.weight"):
            return [self._heads(name, matrix, self.query)]
        if name.endswith("self_attn.kv_b_proj.weight"):
            # MLA stores K0,V0,K1,V1,... in head-major order.
            pairs = self._heads(name, matrix, self.key + self.value)
            if self.key == self.value:
                return [pairs.view(-1, self.key, matrix.size(1))]
            return list(pairs.split((self.key, self.value), dim=1))
        if name.endswith("self_attn.linear_qkv.weight"):
            if matrix.ndim != 2 or matrix.size(0) != sum(self.latents):
                raise ValueError(f"K3 Muon expected Q/KV bottleneck widths {self.latents} for {name}")
            return list(matrix.split(self.latents))
        if name.endswith("wqkv.weight"):
            return [self._heads(name, matrix, self.vision)]
        if name.endswith("experts.gate_up_proj"):
            if matrix.ndim != 3 or matrix.size(1) % 2:
                raise ValueError(f"K3 Muon expected fused expert gate/up matrices for {name}")
            return [matrix.view(2 * matrix.size(0), matrix.size(1) // 2, matrix.size(2))]
        return [matrix]


def build_per_head_muon(
    model: nn.Module,
    adamw_config: dict,
    muon_config: dict | None = None,
    extra_adamw_name_keywords: list[str] | None = None,
    no_decay_params: list[str] | None = None,
    excluded_param_ids: list[int] | None = None,
) -> Muon:
    """Build K3 Per-Head Muon from the same optimizer section as AdamW.

    Args:
        model: K3 model with resolved text and vision dimensions.
        adamw_config: Fallback optimizer settings and default learning rate and weight decay.
        muon_config: Optional Muon overrides, excluding the model-owned matrix layout.
        extra_adamw_name_keywords: Additional parameters assigned to AdamW by name.
        no_decay_params: Names excluded from AdamW weight decay.
        excluded_param_ids: Parameters optimized outside the dense optimizer.

    Returns:
        The shared Muon builder with K3 head views and AdamW parameter routing.
    """
    options = {key.removeprefix("muon_"): value for key, value in (muon_config or {}).items()}
    if "reshape_fn" in options or "ns_transform_fn" in options:
        raise ValueError("K3 Per-Head Muon owns reshape_fn and ns_transform_fn")
    options.setdefault("lr", adamw_config.get("adamw_lr", adamw_config.get("lr", 1e-5)))
    options.setdefault("weight_decay", adamw_config.get("adamw_weight_decay", adamw_config.get("weight_decay", 0.0)))
    options.setdefault("ns_variant", "legacy")
    options["reshape_fn"] = _HeadViews(model.config)
    return Muon(
        model=model,
        muon_config=options,
        adamw_config=adamw_config,
        extra_adamw_name_keywords=["_conv1d.", "_res.projection", *(extra_adamw_name_keywords or ())],
        no_decay_params=no_decay_params,
        excluded_param_ids=excluded_param_ids,
    )
