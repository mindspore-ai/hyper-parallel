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
from typing import Any, NamedTuple

import torch
from torch import nn

from hyper_parallel.components.modules.common.mtp_sequence import MTPSequence
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


__all__ = [
    "MTPLayer", "MTPLayerOutput", "MTPProjection", "MultiTokenPrediction", "MTPOutput", "build_mtp",
]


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


@module_replacement
def MTPProjection(  # pylint: disable=invalid-name
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Build an MTP projection family using the shared Linear replacement."""
    return build_family(MTPProjection, module=module, module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mtp_projection", baseline=MTPProjection,
    variants={"local": "hyper_parallel.components.modules.linear.linear.Linear"}, default_variant="local",
    sharding=mtp_projection_sharding, parallel_spec=_projection_parallel_spec,
))


class _MTPRMSNorm(nn.Module):
    """Match the HF DeepSeek normalization cast order, including FP32 weights."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        """Create a direct scale with the requested normalization epsilon."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def reset_parameters(self) -> None:
        """Restore the unit scale when HP materializes a meta-device model."""
        nn.init.ones_(self.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32 and preserve the reference multiplication order."""
        input_dtype = hidden_states.dtype
        states = hidden_states.float()
        states = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * states.to(input_dtype)


class MTPLayerOutput(NamedTuple):
    """Explicit output for a decoder that passes state to the next logical prediction."""

    hidden_states: torch.Tensor
    state: Any


def _unpack_prediction(
    output: torch.Tensor | MTPLayerOutput, *, shrinking: bool = False,
) -> tuple[torch.Tensor, Any]:
    """Normalize the two decoder contracts without treating arbitrary tuples as state."""
    if isinstance(output, MTPLayerOutput):
        if shrinking:
            raise ValueError("Stateful MTP requires fixed-length per-depth inputs")
        return output.hidden_states, output.state
    if isinstance(output, torch.Tensor):
        return output, None
    raise TypeError("MTP decoders must return a Tensor or MTPLayerOutput")


class MTPLayer(nn.Module):
    """Fuse a future embedding with the previous depth's hidden state.

    Args:
        hidden_size: Width of both inputs and the decoder output.
        decoder: Model-owned causal Transformer block returning a Tensor or MTPLayerOutput.
        rms_norm_eps: Epsilon for the default DeepSeek-style RMSNorms.
        norm_factory: Optional factory accepting hidden_size. It must return a
            fresh module for each of enorm, hnorm and post_norm.

    Note:
        All three norms have independent parameters. The returned post-normalized
        state is used by both the shared head and the next MTP depth. A model with
        different fusion/normalization semantics should supply its own layer to
        MultiTokenPrediction, rather than changing this released-weight convention.
    """

    def __init__(self, hidden_size: int, decoder: nn.Module, *, rms_norm_eps: float = 1e-6,
                 norm_factory: Callable[[int], nn.Module] | None = None) -> None:
        """Build independent fusion and output norms around the supplied decoder."""
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive and finite")
        factory = norm_factory or partial(_MTPRMSNorm, eps=rms_norm_eps)
        self.enorm = factory(hidden_size)
        self.hnorm = factory(hidden_size)
        self.eh_proj = MTPProjection(module=nn.Linear(2 * hidden_size, hidden_size, bias=False))
        self.mtp_block = decoder
        self.post_norm = factory(hidden_size)

    def forward(self, hidden_states: torch.Tensor, inputs_embeds: torch.Tensor,
                **decoder_kwargs: Any) -> torch.Tensor | MTPLayerOutput:
        """Normalize the decoder output and pass through explicit decoder state.

        Args:
            hidden_states: Hidden states from the backbone or previous prediction step.
            inputs_embeds: Embeddings of the aligned future tokens.
            **decoder_kwargs: Per-step metadata and optional state for the decoder.
        """
        if hidden_states.shape != inputs_embeds.shape:
            raise ValueError("MTP hidden_states and inputs_embeds must have identical shapes")
        projection_input = torch.cat((self.enorm(inputs_embeds), self.hnorm(hidden_states)), dim=-1)
        output = self.mtp_block(self.eh_proj(projection_input), **decoder_kwargs)
        hidden_states, state = _unpack_prediction(output)
        normalized = self.post_norm(hidden_states)
        return MTPLayerOutput(normalized, state) if isinstance(output, MTPLayerOutput) else normalized


@dataclass
class MTPOutput:
    """Per-depth features and optional logits."""

    hidden_states: tuple[torch.Tensor, ...]
    logits: tuple[torch.Tensor, ...]


def _physical_layers(depth: int, tied: bool) -> int:
    """Validate the layer count before invoking a model factory."""
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
        raise ValueError("mtp_num_layers must be a nonnegative integer")
    if not isinstance(tied, bool):
        raise ValueError("mtp_share_parameters must be a boolean")
    return 1 if tied and depth else depth


class MultiTokenPrediction(nn.Module):
    """Run logical MTP depths sequentially with ground-truth future tokens.

    Args:
        layers: Layers taking hidden states, future embeddings and decoder kwargs.
            Stateful decoders return MTPLayerOutput and accept mtp_state and mtp_step.
        mtp_num_layers: Logical depth, defaulting to the number of registered layers.
        mtp_share_parameters: Execute a single registered layer at every depth.
        state_starts: Logical steps starting independent state groups. An empty
            tuple keeps the tensor-only calling convention. Use (0,) for one group.
    """

    def __init__(self, layers: Sequence[nn.Module], *, mtp_num_layers: int | None = None,
                 mtp_share_parameters: bool = False, state_starts: tuple[int, ...] = ()) -> None:
        """Register the prediction layers without copying external shared weights."""
        super().__init__()
        if not layers:
            raise ValueError("MTP requires at least one prediction layer")
        self.mtp_num_layers = len(layers) if mtp_num_layers is None else mtp_num_layers
        self.mtp_share_parameters = mtp_share_parameters
        if len(layers) != _physical_layers(self.mtp_num_layers, mtp_share_parameters):
            raise ValueError("MTP layer count does not match mtp_num_layers and mtp_share_parameters")
        self.layer_indices = (0,) * self.mtp_num_layers if mtp_share_parameters else tuple(range(self.mtp_num_layers))
        self.state_starts = tuple(state_starts)
        if self.state_starts and (
            self.state_starts[0] != 0
            or any(not isinstance(i, int) or isinstance(i, bool) or i >= self.mtp_num_layers for i in self.state_starts)
            or any(a >= b for a, b in zip(self.state_starts, self.state_starts[1:]))
        ):
            raise ValueError("state_starts must be increasing logical steps beginning at zero")
        self.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | Sequence[torch.Tensor] | MTPSequence, *,
                embedding: nn.Module, head: nn.Module | None = None,
                decoder_kwargs: Sequence[Mapping[str, Any]] | None = None) -> MTPOutput:
        """Predict future tokens without detaching the main-model computation.

        Args:
            hidden_states: Main trunk output before its final norm, [B, S, H].
            input_ids: Prepared MTPSequence, aligned token IDs per depth, or one
                [B, S] tensor for the original shrinking loop.
            embedding: Shared token embedding.
            head: Shared output projection. Omit for external chunk loss.
            decoder_kwargs: Per-depth decoder metadata matching each query layout.

        Returns:
            Per-depth hidden states and optional logits. Fixed-length decoders may
            replace the current group state at any prediction step.
        """
        if isinstance(input_ids, MTPSequence):
            if decoder_kwargs is not None:
                raise ValueError("MTPSequence already supplies decoder_kwargs")
            input_ids, decoder_kwargs = input_ids.input_ids, input_ids.decoder_kwargs
        self._validate_inputs(hidden_states, input_ids, decoder_kwargs)
        shrinking = isinstance(input_ids, torch.Tensor)
        if shrinking and self.state_starts:
            raise ValueError("Stateful MTP requires fixed-length per-depth inputs")

        states, logits = [], []
        state = None
        for step, layer_id in enumerate(self.layer_indices):
            layer = self.layers[layer_id]
            future_ids = input_ids[:, step + 1:] if shrinking else input_ids[step]
            if shrinking:
                hidden_states = hidden_states[:, :-1]

            # Drop the previous group before entering the next checkpoint boundary.
            if step in self.state_starts:
                state = None
            kwargs = {} if decoder_kwargs is None else dict(decoder_kwargs[step])
            if self.state_starts:
                kwargs.update(mtp_step=step, mtp_state=state)
            hidden_states, state = _unpack_prediction(
                layer(hidden_states, embedding(future_ids), **kwargs), shrinking=shrinking,
            )
            if state is not None and not self.state_starts:
                raise ValueError("Set state_starts when building a stateful MTP decoder")
            states.append(hidden_states)
            if head is not None:
                logits.append(head(hidden_states))
        return MTPOutput(tuple(states), tuple(logits))

    def _validate_inputs(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | Sequence[torch.Tensor],
        decoder_kwargs: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        """Validate token layouts before running any decoder."""
        if isinstance(input_ids, torch.Tensor):
            tokens = (input_ids,)
        elif isinstance(input_ids, Sequence) and len(input_ids) == self.mtp_num_layers:
            tokens = input_ids
        else:
            raise ValueError("MTP requires one input tensor per depth")
        if hidden_states.ndim != 3 or any(
            not isinstance(ids, torch.Tensor) or ids.shape != hidden_states.shape[:2] for ids in tokens
        ):
            raise ValueError("MTP expects aligned hidden_states [B, S, H] and input_ids [B, S]")
        if hidden_states.numel() == 0:
            raise ValueError("MTP needs nonempty hidden states")
        if isinstance(input_ids, torch.Tensor) and input_ids.shape[1] <= self.mtp_num_layers:
            raise ValueError("MTP needs a sequence length greater than its depth for shrinking inputs")
        if decoder_kwargs is not None:
            self._validate_decoder_kwargs(decoder_kwargs)

    def _validate_decoder_kwargs(self, decoder_kwargs: Sequence[Mapping[str, Any]]) -> None:
        if len(decoder_kwargs) != self.mtp_num_layers or any(not isinstance(k, Mapping) for k in decoder_kwargs):
            raise ValueError("decoder_kwargs must contain one mapping per MTP depth")
        if any("mtp_state" in kwargs or "mtp_step" in kwargs for kwargs in decoder_kwargs):
            raise ValueError("MultiTokenPrediction owns mtp_state and mtp_step")


def build_mtp(
    mtp_num_layers: int | None = None, *, layer_factory: Callable[[int], nn.Module],
    mtp_share_parameters: bool = False, state_starts: tuple[int, ...] = (),
) -> MultiTokenPrediction | None:
    """Build the configured prediction layers without registering the embedding or head.

    Args:
        mtp_num_layers: Logical prediction count. None or zero disables MTP.
        layer_factory: Model factory called once for each physical layer index.
        mtp_share_parameters: Register one layer for all logical predictions.
        state_starts: First logical step of each state group, or empty for stateless decoders.
    """
    count = _physical_layers(0 if mtp_num_layers is None else mtp_num_layers, mtp_share_parameters)
    if not count:
        return None
    return MultiTokenPrediction(
        [layer_factory(i) for i in range(count)], mtp_num_layers=mtp_num_layers,
        mtp_share_parameters=mtp_share_parameters, state_starts=state_starts,
    )
