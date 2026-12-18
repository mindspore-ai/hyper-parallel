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
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


__all__ = [
    "MTPLayer", "MTPProjection", "MultiTokenPrediction", "MTPOutput", "MTPSequence", "build_mtp", "prepare_mtp_inputs",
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
        decoder: Model-owned causal Transformer block returning a Tensor, or
            (Tensor, index_state) for a decoder using IndexShare.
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
                **decoder_kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """Normalize the decoder output and pass through any explicit index state.

        Args:
            hidden_states: Hidden states from the backbone or previous prediction step.
            inputs_embeds: Embeddings of the aligned future tokens.
            **decoder_kwargs: Per-step metadata and optional index state for the decoder.
        """
        if hidden_states.shape != inputs_embeds.shape:
            raise ValueError("MTP hidden_states and inputs_embeds must have identical shapes")
        projection_input = torch.cat((self.enorm(inputs_embeds), self.hnorm(hidden_states)), dim=-1)
        output = self.mtp_block(self.eh_proj(projection_input), **decoder_kwargs)
        if isinstance(output, tuple):
            hidden_states, index_state = output
            return self.post_norm(hidden_states), index_state
        return self.post_norm(output)


@dataclass(frozen=True)
class MTPSequence:
    """CP-local, fixed-length inputs, decoder metadata and optional targets in prediction order."""

    input_ids: tuple[torch.Tensor, ...]
    decoder_kwargs: tuple[dict[str, Any], ...]
    targets: tuple[torch.Tensor, ...]


def _extend_mtp_fields(
    fields: dict[str, torch.Tensor], width: int, group: dist.ProcessGroup | None,
) -> dict[str, torch.Tensor]:
    """Append future token metadata, batching all depths and peers into one exchange."""
    batch, length = fields["input_ids"].shape
    rank, size = (dist.get_rank(group), dist.get_world_size(group)) if group is not None else (0, 1)
    if size == 1:
        return {name: nn.functional.pad(value, (0, width)) for name, value in fields.items()}

    # Pack only the boundary. A very short shard may require pieces from several right peers.
    prefix = torch.stack([value[:, :width] for value in fields.values()], dim=-1)
    operations = []
    received = []
    for offset in range(1, min(size - 1, (width + length - 1) // length) + 1):
        count = min(length, width - (offset - 1) * length)
        if rank >= offset:
            peer = dist.get_global_rank(group, rank - offset)
            operations.append(dist.P2POp(dist.isend, prefix[:, :count].contiguous(), peer, group))
        if rank + offset < size:
            peer = dist.get_global_rank(group, rank + offset)
            received.append(prefix.new_empty((batch, count, len(fields))))
            operations.append(dist.P2POp(dist.irecv, received[-1], peer, group))
    for request in dist.batch_isend_irecv(operations):
        request.wait()

    missing = width - min(width, (size - 1 - rank) * length)
    if missing:
        received.append(prefix.new_zeros((batch, missing, len(fields))))
    halo = received[0] if len(received) == 1 else torch.cat(received, dim=1)
    return {name: torch.cat((value, halo[..., i]), dim=1) for i, (name, value) in enumerate(fields.items())}


def _mtp_layout(
    input_ids: torch.Tensor, document_ends: Sequence[int] | None, group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Map local rows to their global packed document and exclusive end."""
    rank, size = (dist.get_rank(group), dist.get_world_size(group)) if group is not None else (0, 1)
    batch, length = input_ids.shape
    width = length * size
    row_ends = tuple(range(width, batch * width + 1, width))
    ends = row_ends if document_ends is None else tuple(document_ends)
    if (not ends or ends[-1] != row_ends[-1] or not set(row_ends).issubset(ends)
            or any(not isinstance(end, int) or isinstance(end, bool) or end <= start
                   for start, end in zip((0, *ends), ends))):
        raise ValueError("MTP document_ends must increase and cover every global batch row")
    row_start = torch.arange(batch, device=input_ids.device)[:, None] * width
    slots = row_start + rank * length + torch.arange(length, device=input_ids.device)
    boundaries = slots.new_tensor(ends)
    sequence_ids = torch.searchsorted(boundaries, slots, right=True)
    return sequence_ids, boundaries[sequence_ids] - slots, ends


def _mtp_fields(
    input_ids: torch.Tensor, position_ids: torch.Tensor,
    next_token_labels: torch.Tensor | None, token_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Validate each local field before packing it into a CP message."""
    if input_ids.ndim != 2 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
        raise ValueError("MTP input_ids must be a nonempty int64 [B, S] tensor")
    fields = {"input_ids": input_ids, "position_ids": position_ids}
    if next_token_labels is not None:
        fields["labels"] = next_token_labels
    if token_mask is not None:
        fields["token_mask"] = token_mask
    for name, value in fields.items():
        dtype = torch.bool if name == "token_mask" else torch.long
        if value is None or value.shape != input_ids.shape or value.dtype != dtype or value.device != input_ids.device:
            raise ValueError(f"MTP {name} must have dtype {dtype} and match the local input IDs")
    return fields


def prepare_mtp_inputs(
    input_ids: torch.Tensor, *, num_depths: int, position_ids: torch.Tensor,
    next_token_labels: torch.Tensor | None = None, document_ends: Sequence[int] | None = None,
    token_mask: torch.Tensor | None = None, cp_group: dist.ProcessGroup | None = None,
    ignore_index: int = -100,
) -> MTPSequence:
    """Prepare all fixed-length prediction inputs before running the MTP layers.

    Args:
        input_ids: Local int64 token IDs [B, S].
        num_depths: Number of future-token prediction steps.
        position_ids: Local int64 rotary positions [B, S].
        next_token_labels: Optional aligned main-LM targets, already shifted once globally.
        document_ends: Global cumulative physical document ends without a leading zero.
            Each batch row ends a document. Defaults to one document per row.
        token_mask: Optional local boolean validity mask with padding at document tails.
        cp_group: CP group of contiguous equal-length shards in rank order. All ranks
            supply the same fields and depth count. None selects a local sequence.
        ignore_index: Value for unsupervised targets.

    Returns:
        Per-depth local IDs, decoder metadata and targets. Targets are empty without labels.
    """
    if isinstance(num_depths, bool) or not isinstance(num_depths, int) or num_depths < 1:
        raise ValueError("MTP num_depths must be a positive integer")
    fields = _mtp_fields(input_ids, position_ids, next_token_labels, token_mask)
    sequence_ids, remaining, ends = _mtp_layout(input_ids, document_ends, cp_group)
    # The last target is labels[i + depth], but its physical token is at i + depth + 1.
    width = num_depths + int(token_mask is not None and next_token_labels is not None)
    extended = _extend_mtp_fields(fields, width, cp_group)
    real = extended["token_mask"].bool() if token_mask is not None else None
    ids, metadata, targets = [], [], []
    for depth in range(1, num_depths + 1):
        window = slice(depth, depth + input_ids.shape[1])
        valid = remaining > depth
        if real is not None:
            valid = valid & token_mask & real[:, window]
        ids.append(extended["input_ids"][:, window].masked_fill(~valid, 0))
        metadata.append({
            "position_ids": extended["position_ids"][:, window].masked_fill(~valid, 0),
            "token_mask": valid, "sequence_ids": sequence_ids, "num_sequences": len(ends), "actual_seq_len": ends,
        })
        if next_token_labels is not None:
            supervised = valid & (remaining > depth + 1)
            if real is not None:
                supervised = supervised & real[:, depth + 1:depth + 1 + input_ids.shape[1]]
            targets.append(extended["labels"][:, window].masked_fill(~supervised, ignore_index))
    return MTPSequence(tuple(ids), tuple(metadata), tuple(targets))


@dataclass
class MTPOutput:
    """Per-depth features and optional logits."""

    hidden_states: tuple[torch.Tensor, ...]
    logits: tuple[torch.Tensor, ...]


class MultiTokenPrediction(nn.Module):
    """Run logical MTP depths sequentially with ground-truth future tokens.

    Args:
        layers: Layers taking hidden states, future embeddings and decoder kwargs.
            A decoder using IndexShare also returns its explicit index state.
        mtp_num_layers: Logical depth, defaulting to the number of registered layers.
        mtp_share_parameters: Execute a single registered layer at every depth.
    """

    def __init__(self, layers: Sequence[nn.Module], *, mtp_num_layers: int | None = None,
                 mtp_share_parameters: bool = False) -> None:
        """Register the prediction layers without copying external shared weights."""
        super().__init__()
        if not layers:
            raise ValueError("MTP requires at least one prediction layer")
        self.mtp_num_layers = len(layers) if mtp_num_layers is None else mtp_num_layers
        self.mtp_share_parameters = mtp_share_parameters
        if len(layers) != _physical_depth(self.mtp_num_layers, mtp_share_parameters):
            raise ValueError("MTP layer count does not match mtp_num_layers and mtp_share_parameters")
        self.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | Sequence[torch.Tensor], *,
                embedding: nn.Module, head: nn.Module | None = None,
                decoder_kwargs: Sequence[Mapping[str, Any]] | None = None) -> MTPOutput:
        """Predict future tokens without detaching the main-model computation.

        Args:
            hidden_states: Main trunk output before its final norm, [B, S, H].
            input_ids: One complete [B, S] tensor for the original shrinking loop,
                or one aligned [B, S] tensor per depth from prepare_mtp_inputs.
            embedding: Shared token embedding.
            head: Shared output projection. Omit for external chunk loss.
            decoder_kwargs: Per-depth decoder metadata matching each query layout.

        Returns:
            Per-depth hidden states and optional logits. Fixed-length decoders may
            replace the current group state at any prediction step.
        """
        self._validate_inputs(hidden_states, input_ids, decoder_kwargs)
        states, logits = [], []
        index_state = None
        for index in range(self.mtp_num_layers):
            layer = self.layers[0 if self.mtp_share_parameters else index]
            kwargs = {} if decoder_kwargs is None else dict(decoder_kwargs[index])
            if isinstance(input_ids, torch.Tensor):
                hidden_states, future_ids = hidden_states[:, :-1], input_ids[:, index + 1:]
            else:
                future_ids = input_ids[index]
            if index_state is not None:
                kwargs["index_state"] = index_state
                # A recurrent decoder cannot infer the logical step from its physical layer number.
                if self.mtp_share_parameters:
                    kwargs["mtp_step"] = index
            output = layer(hidden_states, embedding(future_ids), **kwargs)
            if isinstance(output, tuple):
                if isinstance(input_ids, torch.Tensor):
                    raise ValueError("MTP IndexShare requires fixed-length per-depth inputs")
                hidden_states, index_state = output
            else:
                hidden_states = output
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
        if any("index_state" in kwargs or "mtp_step" in kwargs for kwargs in decoder_kwargs):
            raise ValueError("MultiTokenPrediction owns index_state and mtp_step")


def _physical_depth(depth: int, share: bool) -> int:
    """Validate construction options before invoking a model-owned layer factory."""
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("mtp_num_layers must be None or a nonnegative integer")
    if not isinstance(share, bool):
        raise ValueError("mtp_share_parameters must be a boolean")
    return 1 if depth and share else depth


def build_mtp(
    mtp_num_layers: int | None = None, *, layer_factory: Callable[[int], nn.Module],
    mtp_share_parameters: bool = False,
) -> MultiTokenPrediction | None:
    """Build the configured MTP depths, or return None when disabled.

    Args:
        mtp_num_layers: Megatron-style depth count. None or zero disables MTP;
            a positive integer sets the number of sequential predictions.
        mtp_share_parameters: Reuse one complete layer including norms, projection and decoder.
        layer_factory: Model-owned factory called with each zero-based physical layer index.
            It must return a fresh MTP layer, including its causal decoder.

    Returns:
        Registered MTP stack, or None without invoking the factory when disabled.

    Note:
        Model builders pass their YAML mtp_num_layers value here, attach the
        returned module, and include its output in forward/loss when enabled.
        This factory does not attach MTP to arbitrary models automatically.
    """
    count = _physical_depth(0 if mtp_num_layers is None else mtp_num_layers, mtp_share_parameters)
    if not count:
        return None
    return MultiTokenPrediction(
        [layer_factory(depth) for depth in range(count)],
        mtp_num_layers=mtp_num_layers, mtp_share_parameters=mtp_share_parameters,
    )
