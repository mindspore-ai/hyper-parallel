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
"""Optional K3 training objective for the second future token."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.losses._vocab_parallel_cross_entropy import vocab_parallel_cross_entropy_local
from hyper_parallel.components.modules import MTPLayer, RMSNorm
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    async_sequence_dispatch, interval_route, launch_differentiable_sequence_dispatch,
)
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


@dataclass
class MTPInputs:
    """Per-forward references to fused input features and the final pre-norm state."""

    embeddings: Tensor | None = None
    hidden: Tensor | None = None


def build_k3_mtp(config: Any, decoder_type: type[nn.Module], context: Any) -> KimiMTP | None:
    """Build one independent full-attention MoE block outside the trunk's AttnRes history."""
    depth = getattr(config, "num_nextn_predict_layers", 0)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth not in (0, 1):
        raise ValueError("K3 num_nextn_predict_layers must be the integer 0 or 1")
    if not depth:
        return None
    weight = getattr(config, "mtp_loss_scaling_factor", 0.3)
    if (isinstance(weight, bool) or not isinstance(weight, (float, int))
            or not math.isfinite(weight) or weight <= 0):
        raise ValueError("K3 mtp_loss_scaling_factor must be finite and positive")
    draft = copy(config)
    draft.linear_attn_config = None
    draft.attn_res_block_size = None
    draft.first_k_dense_replace = 0
    draft.moe_layer_freq = 1
    block = decoder_type(draft, config.num_hidden_layers, context=context)
    if block.is_linear_attn or not block.is_moe:
        raise ValueError("K3 MTP requires a Gated MLA and Latent MoE block")
    return KimiMTP(config, block, float(weight), context)


class KimiMTP(MTPLayer):
    """Use the shared MTP fusion and main vocabulary head with document-local targets."""

    def __init__(self, config: Any, block: nn.Module, weight: float, context: Any) -> None:
        super().__init__(config.hidden_size, block, norm_factory=lambda width: RMSNorm(
            hidden_size=width, eps=config.rms_norm_eps, context=context,
        ))
        self.loss_weight = weight
        self.vocab_size = config.vocab_size
        self.chunk_size = getattr(config, "mtp_loss_chunk_size", 512)
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int) or self.chunk_size < 1:
            raise ValueError("K3 mtp_loss_chunk_size must be a positive integer")
        self.sequence = mtp_sequence(context=context)

    def _loss_sum(self, head: nn.Module, hidden: Tensor, targets: Tensor) -> Tensor:
        """Recompute CE chunks so the upstream loss scale precedes the projection backward."""
        tp_mesh = self.sequence.tp_mesh

        def chunk_loss(states: Tensor, labels: Tensor) -> Tensor:
            logits = head(states)
            if isinstance(logits, DTensor):
                logits = logits.to_local()
            if tp_mesh is not None and logits.size(-1) != self.vocab_size:
                return vocab_parallel_cross_entropy_local(
                    logits.float(), labels, vocab_size=self.vocab_size, mesh=tp_mesh, reduction="sum",
                )
            return F.cross_entropy(logits.flatten(0, 1).float(), labels.reshape(-1), reduction="sum")

        # Each SP projection gathers the current chunk in rank order, not the full sequence.
        chunk = max(1, self.chunk_size // (hidden.size(0) * self.sequence.sp_size))
        if hidden.size(1) <= chunk:
            return chunk_loss(hidden, targets)
        rows = targets.unflatten(1, (self.sequence.sp_size, hidden.size(1)))
        return sum(checkpoint(chunk_loss, states, labels.flatten(1), use_reentrant=False)
                   for states, labels in zip(hidden.split(chunk, dim=1), rows.split(chunk, dim=2), strict=True))

    def auxiliary_loss(
        self, inputs: MTPInputs, head: nn.Module, targets: Tensor, attention: dict[str, Any],
    ) -> Tensor:
        """Return the weighted auxiliary contribution per supervised main token."""
        future, labels, padding = self.sequence(
            inputs.embeddings, targets, attention["router_padding_mask"], attention["packed_sequence_info"],
        )
        predicted = self(
            inputs.hidden, future, router_padding_mask=padding, attention_mask=attention["attention_mask"],
            cu_seq_lens_q=attention["cu_seq_lens_q"], cu_seq_lens_k=attention["cu_seq_lens_k"],
        )
        loss_sum = self._loss_sum(head, predicted, labels)
        return self.loss_weight * self.sequence.auxiliary_mean(loss_sum, targets.ne(-100).sum())


def _lookahead(rows: Tensor, mesh: Any, offsets: tuple[int, ...], *, differentiable: bool) -> Tensor:
    """Append at most one remote row before shifting. All owners agree on the exchange."""
    width = rows.shape[1]
    if mesh is not None:
        ends = set(offsets)
        size = mesh.size()
        intervals = tuple((end - width, end + int(end < size * width and end not in ends))
                          for end in range(width, size * width + 1, width))
        route = interval_route(width, mesh.get_local_rank(), intervals)
        exchange = launch_differentiable_sequence_dispatch if differentiable else async_sequence_dispatch
        rows = exchange(rows, 1, route, mesh.get_group()).wait()
    return F.pad(rows[:, 1:], (0, 0, 0, width + 1 - rows.shape[1]))


def _sequence_layout(**_kwargs: Any) -> ModuleShardingSpec:
    """The sequence helper has no parameters or implicit boundary redistributions."""
    return ModuleShardingSpec(params={}, in_src={}, in_dst={}, is_boundary=False)


def _validate_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    del module, context
    if sharding.is_boundary or sharding.params:
        raise ValueError("K3 MTP sequence exchange owns no parameters or automatic redistributions")


class KimiMTPSequence(nn.Module):
    """Align real input features and already-shifted supervision on their respective meshes."""

    def __init__(self) -> None:
        super().__init__()
        self.cp_mesh = None
        self.tp_mesh = None
        self.sequence_mesh = None
        self.sp_size = 1
        self.sp_rank = 0

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Borrow the job mesh after both eager and generated layouts have been resolved."""
        return ParallelModuleSpec("kimi_k3.mtp_sequence", "mesh",
                                  {"forward": ("embeddings", "targets", "padding", "packed")},
                                  validate=_validate_layout)

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Follow CP-major, SP-minor token order. Replicated TP ranks are not sequence owners."""
        mesh = binding.mesh_binding.mesh_context
        if mesh.cp_size > 1:
            self.cp_mesh = binding.mesh_binding.axis_mesh("cp")
        self.sequence_mesh = self.cp_mesh
        if mesh.tp_size > 1:
            self.tp_mesh = binding.mesh_binding.axis_mesh("tp")
            if mesh.sequence_parallel:
                self.sp_size = self.tp_mesh.size()
                self.sp_rank = self.tp_mesh.get_local_rank()
                self.sequence_mesh = (self.tp_mesh if self.cp_mesh is None
                                      else mesh.device_mesh[("cp", "tp")].flatten("k3_mtp_sequence"))

    def forward(self, embeddings: Tensor, targets: Tensor, padding: Tensor | None,
                packed: Any) -> tuple[Tensor, Tensor, Tensor]:
        """Return E[t+1], Y[t+1] and a router exclusion mask at the original sequence length."""
        batch, width = targets.shape
        if embeddings.shape[0] != batch or embeddings.size(1) * self.sp_size != width:
            raise ValueError("K3 MTP expects one CP interval of targets and its local embedding shard")
        offsets = ()
        if packed is not None:
            size = self.cp_mesh.size() if self.cp_mesh is not None else 1
            rank = self.cp_mesh.get_local_rank() if self.cp_mesh is not None else 0
            offsets = packed.global_offsets
            if (packed.start, packed.end, offsets[-1]) != (rank * batch * width, (rank + 1) * batch * width,
                                                            size * batch * width):
                raise ValueError("K3 MTP requires contiguous packed CP intervals")
            if batch != 1 and self.sequence_mesh is not None:
                raise ValueError("Flatten packed K3 inputs before CP or SP sharding")

        valid = torch.ones_like(targets, dtype=torch.bool) if padding is None else ~padding.reshape_as(targets).bool()
        # Targets and padding span the whole CP interval even when the activations use SP.
        fields = torch.stack((targets, valid.to(targets.dtype)), dim=-1)
        shifted = _lookahead(fields, self.cp_mesh, offsets, differentiable=False)
        excluded = ~(valid & shifted[..., 1].bool())
        if offsets:
            ends = [end - packed.start - 1 for end in offsets[1:] if packed.start < end <= packed.end]
            if ends:
                excluded.view(-1)[ends] = True
        future = _lookahead(embeddings, self.sequence_mesh, offsets, differentiable=True)
        local = excluded.narrow(1, self.sp_rank * future.size(1), future.size(1))
        return (future.masked_fill(local.unsqueeze(-1), 0),
                shifted[..., 0].masked_fill(excluded, IGNORE_INDEX), excluded)

    def auxiliary_mean(self, loss_sum: Tensor, count: Tensor) -> Tensor:
        """Keep auxiliary gradients even when this CP rank has zero main targets."""
        if self.cp_mesh is None:
            return loss_sum / count.clamp_min(1)
        totals = torch.stack((loss_sum.float(), count.detach().float()))
        total, tokens = differentiable_all_reduce(totals, "sum", self.cp_mesh.get_group()).unbind()
        return total / tokens.clamp_min(1)


def mtp_sequence(*, context: Any = None) -> KimiMTPSequence:
    """Resolve token exchange separately from the decoder and the vocabulary projection."""
    return build_family(mtp_sequence, context=context)


register_module_family(ModuleFamily(
    name="kimi_k3_mtp_sequence", baseline=mtp_sequence, default_variant="local",
    variants={"local": f"{__name__}.KimiMTPSequence"}, sharding=_sequence_layout,
))
