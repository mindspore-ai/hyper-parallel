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
"""DeepSeek-V3-style MTP layers and teacher-forced training orchestration.

Fusion uses the released-weight convention [normalized embedding, normalized
hidden], as in Transformers MtpLayer. The training loop uses ground-truth future
tokens, not the candidate-token generation loop in Transformers MtpModel.
The fusion projection family owns its parameter and token layouts. Model adapters
own decoder construction, attention/position metadata and checkpoint key mapping.
No model-specific routing policy lives here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


__all__ = ["MTPLayer", "MTPProjection", "MultiTokenPrediction", "MTPOutput", "build_mtp"]


def mtp_projection_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                            context: Any) -> ModuleShardingSpec:
    """Keep the complete fusion matrix and preserve local BSH token ownership."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes.get("tp", 1) > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    params = {}
    for name, _ in module.named_parameters():
        if name not in ("weight", "bias"):
            raise ValueError(f"MTP projection parameter {name!r} has no declared sharding role")
        params[name] = dict(replicated)
    return ModuleShardingSpec(
        params=params, in_src={"input": dict(tokens)}, in_dst={"input": dict(tokens)},
        out_src={"output": dict(tokens)}, out_dst={"output": dict(tokens)},
        out_names=("output",), is_boundary=True,
    )


def validate_mtp_projection_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Reject fusion feature sharding while supporting external TP token redistribution."""
    expected = mtp_projection_sharding(module=module, module_fqn="", member=None, context=context)
    normalized = []
    for layout in (sharding, expected):
        inputs = {}
        for field in ("in_src", "in_dst"):
            ports = getattr(layout, field)
            if ports is None or set(ports) != {"input"}:
                raise ValueError(f"MTP projection requires the declared {field} token port")
            inputs[field] = {"hidden_states": ports["input"]}
        normalized.append(replace(layout, **inputs))
    if sharding.out_names != expected.out_names:
        raise ValueError("MTP projection requires its declared output name")
    validate_tp_boundary(normalized[0], normalized[1], name="MTP projection")


def _projection_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Keep layout validation outside the ordinary Linear implementation."""
    del module, member
    return ParallelModuleSpec("mtp.projection.local", validate=validate_mtp_projection_layout)


def _build_mtp_projection(*, hidden_size: int | None = None, module: nn.Module | None = None) -> nn.Linear:
    """Keep MTP layout ownership while delegating direct precision selection to Linear."""
    if (hidden_size is None) == (module is None):
        raise ValueError("MTPProjection requires exactly one of hidden_size or module")
    if module is not None:
        return Linear(module=module)
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("hidden_size must be a positive integer")
    # The family boundary already names eh_proj, so no child suffix is needed.
    return Linear.from_shape(2 * hidden_size, hidden_size, bias=False)


@module_replacement
def MTPProjection(  # pylint: disable=invalid-name
    *, hidden_size: int | None = None, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Build a bias-free MTP fusion projection or adopt an existing Linear.

    Args:
        hidden_size: Decoder width for a new projection. Mutually exclusive with module.
        module: Existing projection whose parameters and training mode are retained.
        module_fqn: Full path including the projection name.
        context: Family construction context carrying topology and precision rules.
        mesh: Optional mesh for immediate layout application.
    """
    return build_family(MTPProjection, hidden_size=hidden_size, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mtp_projection", baseline=MTPProjection,
    variants={"local": "hyper_parallel.components.modules.common.mtp._build_mtp_projection"}, default_variant="local",
    sharding=mtp_projection_sharding, parallel_spec=_projection_parallel_spec,
))


class _MTPRMSNorm(nn.Module):
    """Match the HF DeepSeek normalization cast order, including FP32 weights."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        """Create a direct scale with the requested normalization epsilon."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32 and preserve the reference multiplication order."""
        input_dtype = hidden_states.dtype
        states = hidden_states.float()
        states = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * states.to(input_dtype)


class MTPLayer(nn.Module):
    """Fuse a future embedding with the previous depth's hidden state.

    Args:
        hidden_size: Width of both inputs and the decoder output.
        decoder: Model-owned causal Transformer block returning a Tensor.
        rms_norm_eps: Epsilon for the default DeepSeek-style RMSNorms.
        norm_factory: Optional factory accepting hidden_size. It must return a
            fresh module for each of enorm, hnorm and post_norm.
        module_fqn: Registered path of this prediction layer, excluding eh_proj.
        context: Family construction context for the fusion projection.

    Note:
        All three norms have independent parameters. The returned post-normalized
        state is used by both the shared head and the next MTP depth. A model with
        different fusion/normalization semantics should supply its own layer to
        MultiTokenPrediction, rather than changing this released-weight convention.
    """

    def __init__(self, hidden_size: int, decoder: nn.Module, *, rms_norm_eps: float = 1e-6,
                 norm_factory: Callable[[int], nn.Module] | None = None,
                 module_fqn: str = "", context: Mapping[str, Any] | None = None) -> None:
        """Build independent fusion and output norms around the supplied decoder."""
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive and finite")
        factory = norm_factory or partial(_MTPRMSNorm, eps=rms_norm_eps)
        self.enorm = factory(hidden_size)
        self.hnorm = factory(hidden_size)
        projection_fqn = f"{module_fqn}.eh_proj" if module_fqn else "eh_proj"
        self.eh_proj = MTPProjection(hidden_size=hidden_size, module_fqn=projection_fqn, context=context)
        self.mtp_block = decoder
        self.post_norm = factory(hidden_size)

    def forward(self, hidden_states: torch.Tensor, inputs_embeds: torch.Tensor,
                **decoder_kwargs: Any) -> torch.Tensor:
        """Return [B, S, H] states; kwargs must describe this depth's sequence."""
        if hidden_states.shape != inputs_embeds.shape:
            raise ValueError("MTP hidden_states and inputs_embeds must have identical shapes")
        projection_input = torch.cat((self.enorm(inputs_embeds), self.hnorm(hidden_states)), dim=-1)
        return self.post_norm(self.mtp_block(self.eh_proj(projection_input), **decoder_kwargs))


@dataclass
class MTPOutput:
    """Depth k (one-based) has S-k positions; logits are empty if head is None."""

    hidden_states: tuple[torch.Tensor, ...]
    logits: tuple[torch.Tensor, ...]


class MultiTokenPrediction(nn.Module):
    """Run independent MTP depths sequentially with ground-truth future tokens.

    Args:
        layers: Independent layers with forward(hidden_states, inputs_embeds,
            **decoder_kwargs) -> Tensor. Normally MTPLayer instances;
            adapters may supply another layer with the same contract.

    Note:
        This loop consumes complete, unsharded rows. It does not implement CP halo
        exchange, packed-document boundaries, generation/KV caching or automatic
        Trainer integration. Those belong to the model adapter. A distributed
        adapter may also call individual layers with already-aligned inputs.
    """

    def __init__(self, layers: Sequence[nn.Module]) -> None:
        """Register the prediction layers without copying external shared weights."""
        super().__init__()
        if not layers:
            raise ValueError("MTP requires at least one prediction layer")
        self.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, *,
                embedding: nn.Module, head: nn.Module | None = None,
                decoder_kwargs: Sequence[Mapping[str, Any]] | None = None) -> MTPOutput:
        """Predict future tokens without detaching the main-model computation.

        Args:
            hidden_states: Main trunk output BEFORE its final norm, [B, S, H].
            input_ids: Ground-truth tokens [B, S], not next-token labels.
            embedding: Main model's embedding, reused without registering a copy.
            head: Main model's output projection, or None for external chunk loss.
            decoder_kwargs: One mapping per depth. For depth k the caller must
                provide attention masks/positions for S-k query positions. None
                is suitable only for decoders that construct causal metadata.

        Returns:
            Per-depth states and optional logits. At depth k, position i fuses
            the prior state at i with token i+k, and predicts token i+k+1.
        """
        if hidden_states.ndim != 3 or input_ids.ndim != 2 or hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("MTP expects aligned hidden_states [B, S, H] and input_ids [B, S]")
        if input_ids.shape[0] == 0 or input_ids.shape[1] <= len(self.layers):
            raise ValueError("MTP needs a nonempty batch and sequence length greater than its depth")
        if decoder_kwargs is not None and len(decoder_kwargs) != len(self.layers):
            raise ValueError("decoder_kwargs must contain one mapping per MTP depth")
        states, logits = [], []
        for index, layer in enumerate(self.layers):
            kwargs = {} if decoder_kwargs is None else decoder_kwargs[index]
            future_embeddings = embedding(input_ids[:, index + 1:])
            hidden_states = layer(hidden_states[:, :-1], future_embeddings, **kwargs)
            states.append(hidden_states)
            if head is not None:
                logits.append(head(hidden_states))
        return MTPOutput(tuple(states), tuple(logits))


def build_mtp(
    mtp_num_layers: int | None = None, *, layer_factory: Callable[[int], nn.Module],
) -> MultiTokenPrediction | None:
    """Build the configured MTP depths, or return None when disabled.

    Args:
        mtp_num_layers: Megatron-style depth count. None or zero disables MTP;
            a positive integer creates that many independent prediction layers.
        layer_factory: Model-owned factory called with each zero-based depth.
            It must return a fresh MTP layer, including its causal decoder.

    Returns:
        Registered MTP stack, or None without invoking the factory when disabled.

    Note:
        Model builders pass their YAML mtp_num_layers value here, attach the
        returned module, and include its output in forward/loss when enabled.
        This factory does not attach MTP to arbitrary models automatically.
    """
    if mtp_num_layers is None:
        return None
    if isinstance(mtp_num_layers, bool) or not isinstance(mtp_num_layers, int) or mtp_num_layers < 0:
        raise ValueError("mtp_num_layers must be None or a nonnegative integer")
    if mtp_num_layers == 0:
        return None
    return MultiTokenPrediction([layer_factory(depth) for depth in range(mtp_num_layers)])
